import bench.tilelang.deepep_v1_combine.Parametric
import VeriTile.Dist.Judgment
import VeriTile.Dist.Protocol.Basic
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

/-! # DeepEP v1 K28 (`combine_main`, `DC:119–352`): Parametric N-Agent S4 Proof & `#2607` Link

UNSIGNED. This module proves the parametric memory-model (S4) theorem for DeepEP v1 intranode K28
(`combine_main`, `DC:119–352`, G2(a) + G3 `#636` repaired head/tail protocol) for arbitrary rank
count `n`, token count `T`, ring capacity `cap ≥ 1`, MoE routing `R : MoERouting n T`, sender row
offsets `off`, and exact real payloads `back`, and proves a direct forward simulation from the
N-agent S4 launch to `#2607`'s merged protocol model (`Parametric.lean`).

## Main Results

1. **Parametric N-Agent S4 Launch (`parametricCombineS4Launch`):**
   - `2 * n^2 + n` concurrent agents across `n` ranks:
     - `senderAgent s d := .group (sendCta d) s` for `(s, d) : Fin n × Fin n` (`DC:175, 190, 218`),
     - `coordAgent s d := .thread (recvCta s) 0 d` for `(s, d) : Fin n × Fin n` (lane `d` of
       receiver warp 0, `DC:253–265`),
     - `redAgent s := .group (recvCta s) 1` for `s : Fin n` (receiver reduction warp,
       `DC:281–345`).
   - Singleton event groups (`t = []`) on `Protocol.idleSegment`, `reach := .global`,
     `gridRank _ := 1`, zero asynchronous `Transfer`s, zero `CountingEdge`s.
   - `parametricCombineS4_soundLaunch`: `SoundLaunch` for all `n, T, cap ≥ 1, R, off`.
2. **Proved Forward Simulation to `#2607` (`Parametric.lean`):**
   - `toProtocolState : Config S4PC → Parametric.State n T cap Unit` projects S4 memory cells
     (`channel_x_buffers`, `channel_tail_idx`, `channel_head_idx`, `shared_channel_tail_idx`,
     `warp_channel_head_idx`, `recv_x`, `send_head`, `x`) and agent cursors into `Parametric.State`.
   - `s4_step_simulates_parametric`: every reachable S4 `step` maps either to a stutter
     (`toProtocolState s' = toProtocolState s`) or a single `Parametric.Step`.
   - `s4_run_simulates_parametric`: every S4 `Run` yields `Parametric.Reachable` in
     `Parametric.lean`, and `s4_complete_toProtocolState` yields `Parametric.Complete`, routing
     `parametricCombineS4_implementsAll` directly through `Parametric.parametricCombine_correct`.
3. **N-Agent S4 Safety, Race-Freedom, Liveness, and Functional Correctness:**
   - `parametricCombineS4_drf`: `DRF` (every plain load/store on every ring slot
     `channel_x_buffers` across all `n^2` channels and all `cap`-wrapped reuses is ordered by
     S4 `HB` through the `sys` release/acquire tail/head handoffs and `cta` release/acquire
     shared-tail/warp-head handoffs).
   - `parametricCombineS4_noFault` and `parametricCombineS4_safe`: `¬ Fault` and `Safe`.
   - `parametricCombineS4_canCompleteFromEveryPrefix` and `parametricCombineS4_completes`:
     every reachable prefix completes without deadlock.
   - `parametricCombineS4_implementsAll`: every completing S4 run produces
     `moeCombine order back s (t, ())` for every `order` covering `R.dest s t`.
4. **Parametric Negative Controls (Single-Change & Option (B) Two-Flag) & Concrete Witnesses:**
   - `parametricCombineS4_relaxedHead_not_drf`: single-change G2(a) memory-mode control
     (`headStoreRelaxed := true`, changing only `DC:265` `channel_head_idx` store from
     `.atomic .sys .release` to `.atomic .sys .relaxed`) proves `¬ DRF` for any `n, T, cap ≥ 1, R`
     having a channel `(s, d)` with ring reuse (`cap < count R s d`).
   - `parametricCombineS4_ctaSharedPlain_not_drf`: single-change G3 memory-mode control on the
     companion launch `parametricCombineS4TwoFlagLaunchWith` (`ctaSharedPlain := true`, changing
     only `DC:262` `warp_channel_head_idx` wait and `DC:343–345` `warp_channel_head_idx` store
     from `.atomic .cta .acquire`/`.release` to `.plain`, keeping `headStoreRelaxed := false` and
     `symmOn := true`) proves `¬ DRF` for any `n, T, cap ≥ 1, R` having a channel `(s, d)` with
     ring reuse (`cap < count R s d`).
   - `parametricCombineS4_twoFlag_not_drf`: Option (B) K28 two-flag race theorem on
     `parametricCombineS4TwoFlagLaunchWith` (`headStoreRelaxed := true`, `ctaSharedPlain := true`,
     `symmOn := true`) proving `¬ DRF` for any `n, T, cap ≥ 1, R` having a channel `(s, d)` with
     ring reuse (`cap < count R s d`). Note: this proof needs only `ctaSharedPlain := true` (no
     CTA-release edge leaves `redAgent s₀`); `headStoreRelaxed := true` is carried as a free flag
     and adds nothing to this race (its own standalone race is
     `parametricCombineS4_relaxedHead_not_drf`). Per waiting item 31, K28's two memory-mode
     findings count as 1 candidate of class `"undocumented reliance (E-CU2, E-CU3)"`.
   - `parametricCombineS4_nonSymm_fault`: single-change heap control (`symmOn := false`) proves
     `Fault` and `¬ Safe` for any `n, T, cap ≥ 1, R` having a cross-rank routed channel (`s ≠ d`,
     `0 < count R s d`).
   - `s4_premises_satisfiable`: parametric non-vacuity for every `n, T, cap, R, back`.
   - `witness_2rank_cap1` (2 ranks, 2 tokens, `cap = 1`), `witness_3rank_cap1` (3 ranks,
     2 tokens, `cap = 1`), and their companion G3 / Option (B) two-flag instantiations
     `witness_2rank_cap1_twoFlag_not_drf`, `witness_3rank_cap1_twoFlag_not_drf`, and
     `witness_2rank_cap1_ctaSharedPlain_not_drf`.

## Fixed in This Model / Scope Disclosure

- **Hand-written transcription (`#1606` deferred):** No proved translation link connects pinned
  `combine.py@9ba8a605` to `parametricCombineS4Launch`. Faithfulness to `DC:119–352` rests on
  reading the cited source lines (with A6/A10/A11 as prose readings, not Lean hypotheses).
- **Fixed source parameters (matching `#2607`):** One channel (`num_sms = 2`), one sender warp per
  peer `(s, d)`, chunk size `num_max_send_tokens = 1`, one reduction warp `redAgent s` per receiver
  CTA (`DC:266–350`), scalar hidden dimension `hidden = 1` (`ι = Unit`), singleton S4 event groups
  (`t = []`), blocking S4 `.wait` events instead of source spin loops, exact real payloads
  (`MemCell.real`) without BF16/FP32 rounding, `Nat` counters instead of `int32`, and routing
  agreement (`count R s d` rows sent per channel).
- **Coordinator schedule restriction (inherited from the two-rank model in `Proofs.lean`):**
  In `coordNext`, lane `d` performs `pubShared newTail` and then, when `newTail < count`, a
  blocking `.wait` on `warp_channel_head_idx ≥ newTail` (`.cta .acquire`) before publishing
  `newTail` to `channel_head_idx` and re-reading `channel_tail_idx`; when `newTail = count`, it
  exits without publishing a final head. By contrast, `DC:239–265` (with `#636`) polls the warp
  head non-blockingly with a CTA acquire load, publishes the running minimum whenever it grows,
  and re-reads `channel_tail_idx` without waiting for the reduction warp (`#2607`'s `relayHead`
  is likewise always enabled with `max head warpHead`). The S4 judgments (`DRF`, `¬ Fault`,
  completion) therefore cover a narrower set of coordinator schedules than the source; the
  forward simulation still holds because S4 head values are a subset of the protocol model's.
- **Coordinator exit without `warp_retired`:** Each coordinator lane `coordAgent s d` terminates
  once `shared_channel_tail_idx` reaches `count R s d`, matching `#2607`'s omission of
  `warp_retired`.
- **Out of scope for this module:** K25/K26 parametric S4 (landed separately in
  `bench/tilelang/deepep_v1_dispatch/NotifyCombineContract.lean`). To preserve every sign-package
  definition above byte-identically, the G3 `ctaSharedPlain` control knob is added on the
  companion launch `parametricCombineS4TwoFlagLaunchWith` (proved equal to
  `parametricCombineS4LaunchWith` at `ctaSharedPlain := false` by
  `parametricCombineS4TwoFlagLaunchWith_false`). -/
namespace VeriTile.Bench.TileScaleDeepEPV1Combine.ParametricS4

open VeriTile.Dist
open VeriTile.Dist.Protocol (idleSegment)
open VeriTile.Triton (MemCell)
open VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric
open scoped BigOperators

/-! ## Section 1: Agents, Addresses, and Cell Helpers -/

/-- Sender CTA on rank `d` (`pid = [0]`). -/
def sendCta (d : Nat) : Cta := ⟨d, [0]⟩

/-- Receiver CTA on rank `s` (`pid = [1]`). -/
def recvCta (s : Nat) : Cta := ⟨s, [1]⟩

/-- Sender warp for channel `d → s`, running on sender CTA `sendCta d`. -/
def senderAgent {n : Nat} (s d : Fin n) : Agent := .group (sendCta d.val) s.val

/-- Lane `d` of receiver warp 0 coordinator on rank `s`, running in `recvCta s`. -/
def coordAgent {n : Nat} (s d : Fin n) : Agent := .thread (recvCta s.val) 0 d.val

/-- Reduction warp of receiver rank `s`, running in `recvCta s`. -/
def redAgent {n : Nat} (s : Fin n) : Agent := .group (recvCta s.val) 1

/-- Sender input row cell `x[idx]` on rank `d`. -/
def xAddr (d idx : Nat) : Addr := ⟨.global d, "x", idx⟩

/-- Post-K27 `send_head[t, d]` cell on receiver rank `s`. -/
def sendHeadAddr (n s t d : Nat) : Addr := ⟨.global s, "send_head", t * n + d⟩

/-- Symmetric ring buffer slot `m` of channel `d → s` (`channel_x_buffers`) on rank `s`. -/
def channelSlot (cap s d m : Nat) : Addr := ⟨.global s, "channel_x_buffers", d * cap + m⟩

/-- Cross-rank tail index `channel_tail_idx` of channel `d → s` on rank `s`. -/
def channelTail (s d : Nat) : Addr := ⟨.global s, "channel_tail_idx", d⟩

/-- Cross-rank head index `channel_head_idx` of channel `d → s` on rank `s`. -/
def channelHead (s d : Nat) : Addr := ⟨.global s, "channel_head_idx", d⟩

/-- CTA-shared `shared_channel_tail_idx` of channel `d → s` inside `recvCta s`. -/
def sharedTail (s d : Nat) : Addr := ⟨.shared (recvCta s), "shared_channel_tail_idx", d⟩

/-- CTA-shared `warp_channel_head_idx` of channel `d → s` inside `recvCta s`. -/
def warpHead (s d : Nat) : Addr := ⟨.shared (recvCta s), "warp_channel_head_idx", d⟩

/-- Rank-local combined output cell `recv_x[t]` on rank `s`. -/
def recvOut (s t : Nat) : Addr := ⟨.global s, "recv_x", t⟩

/-- Decode an exact real payload from a `MemCell`. -/
noncomputable def readRealCell (c : MemCell) : ℝ :=
  match c.readAs .real with
  | some (some v) => v
  | _ => 0

/-- Decode a `Nat` counter value from a `MemCell`. -/
def readNatCell (c : MemCell) : Nat := (c.readAs .nat).getD 0

/-- Decode an `Int` value from a `MemCell`. -/
def readIntCell (c : MemCell) : Int := (c.readAs .int).getD 0

/-- Decode an optional loaded `MemCell` as `Nat`. -/
def readNatCellOpt : Option MemCell → Nat
  | some c => readNatCell c
  | none => 0

/-- Decode an optional loaded `MemCell` as `Int`. -/
def readIntCellOpt : Option MemCell → Int
  | some c => readIntCell c
  | none => 0

/-- Decode an optional loaded `MemCell` as `ℝ`. -/
noncomputable def readRealCellOpt : Option MemCell → ℝ
  | some c => readRealCell c
  | none => 0

@[simp] theorem readRealCell_real (v : ℝ) : readRealCell (MemCell.real v) = v := rfl
@[simp] theorem readNatCell_nat (k : Nat) : readNatCell (.of .nat k) = k := rfl
@[simp] theorem readIntCell_int (e : Int) : readIntCell (.of .int e) = e := rfl
@[simp] theorem readNatCellOpt_some_nat (k : Nat) : readNatCellOpt (some (.of .nat k)) = k := rfl
@[simp] theorem readIntCellOpt_some_int (e : Int) : readIntCellOpt (some (.of .int e)) = e := rfl
@[simp] theorem readRealCellOpt_some_real (v : ℝ) : readRealCellOpt (some (MemCell.real v)) = v := rfl

private theorem decodeMul {B a b p q : Nat} (hp : p < B) (hq : q < B)
    (h : a * B + p = b * B + q) : a = b ∧ p = q := by
  have hab : a = b := by
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with lt | lt
    · have := Nat.mul_le_mul_right B (show a + 1 ≤ b from lt)
      rw [Nat.succ_mul] at this
      generalize a * B = A at *; generalize b * B = C at *; omega
    · have := Nat.mul_le_mul_right B (show b + 1 ≤ a from lt)
      rw [Nat.succ_mul] at this
      generalize a * B = A at *; generalize b * B = C at *; omega
  subst hab; exact ⟨rfl, by omega⟩

private theorem channelSlot_inj {cap s₁ d₁ m₁ s₂ d₂ m₂ : Nat}
    (hm₁ : m₁ < cap) (hm₂ : m₂ < cap)
    (h : channelSlot cap s₁ d₁ m₁ = channelSlot cap s₂ d₂ m₂) :
    s₁ = s₂ ∧ d₁ = d₂ ∧ m₁ = m₂ := by
  simp only [channelSlot, Addr.mk.injEq, Space.global.injEq] at h
  obtain ⟨rfl, _, hoff⟩ := h
  obtain ⟨rfl, rfl⟩ := decodeMul hm₁ hm₂ hoff
  exact ⟨rfl, rfl, rfl⟩

private theorem senderAgent_inj {n : Nat} {s₁ d₁ s₂ d₂ : Fin n}
    (h : senderAgent s₁ d₁ = senderAgent s₂ d₂) : s₁ = s₂ ∧ d₁ = d₂ := by
  simp only [senderAgent, sendCta, Agent.group.injEq, Cta.mk.injEq] at h
  exact ⟨Fin.ext h.2, Fin.ext h.1.1⟩

private theorem coordAgent_inj {n : Nat} {s₁ d₁ s₂ d₂ : Fin n}
    (h : coordAgent s₁ d₁ = coordAgent s₂ d₂) : s₁ = s₂ ∧ d₁ = d₂ := by
  simp only [coordAgent, recvCta, Agent.thread.injEq, Cta.mk.injEq] at h
  exact ⟨Fin.ext h.1.1, Fin.ext h.2.2⟩

private theorem redAgent_inj {n : Nat} {s₁ s₂ : Fin n}
    (h : redAgent s₁ = redAgent s₂) : s₁ = s₂ := by
  simp only [redAgent, recvCta, Agent.group.injEq, Cta.mk.injEq] at h
  exact Fin.ext h.1.1

private theorem sender_ne_coord {n : Nat} (s₁ d₁ s₂ d₂ : Fin n) :
    senderAgent s₁ d₁ ≠ coordAgent s₂ d₂ := by
  intro h; cases h

private theorem sender_ne_red {n : Nat} (s₁ d₁ s₂ : Fin n) :
    senderAgent s₁ d₁ ≠ redAgent s₂ := by
  intro h; simp [senderAgent, redAgent, sendCta, recvCta] at h

private theorem coord_ne_red {n : Nat} (s₁ d₁ s₂ : Fin n) :
    coordAgent s₁ d₁ ≠ redAgent s₂ := by
  intro h; cases h

private theorem agent_within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

/-! ## Section 2: Parametric N-Agent S4 Program and Launch -/

/-- Phase of a sender agent `senderAgent s d` within token index `k`. -/
inductive SenderPhase where
  | waitRoom
  | loadX
  | storeSlot (val : MemCell)
  | pubTail

/-- Phase of a receiver coordinator lane `coordAgent s d`. -/
inductive CoordPhase where
  | waitTail (cur : Nat)
  | pubShared (cur newTail : Nat)
  | waitWarpHead (newTail : Nat)
  | pubHead (newTail : Nat)

/-- Phase of a receiver reduction warp `redAgent s`. -/
inductive RedPhase where
  | loadSH (t d : Nat) (acc : ℝ) (sh : Nat → Int)
  | waitST (t d : Nat) (acc : ℝ) (sh : Nat → Int) (e : Int)
  | loadSlot (t d : Nat) (acc : ℝ) (sh : Nat → Int) (e : Int)
  | storeOut (t : Nat) (acc : ℝ) (sh : Nat → Int)
  | storeWH (t d : Nat) (sh : Nat → Int)

/-- Unified program counter type for all `2 * n^2 + n` agents of the parametric S4 launch. -/
inductive S4PC where
  | sender (k : Nat) (ph : SenderPhase)
  | coord (ph : CoordPhase)
  | red (ph : RedPhase)

/-- Next step of `senderAgent s d`: room wait (`DC:175`), load `x`, plain store to ring slot
(`DC:190`), and `sys` release store to `channel_tail_idx` (`DC:218`). -/
def senderNext {n T : Nat} (cap : Nat) (R : MoERouting n T) (off : Fin n → Fin n → Nat)
    (s d : Fin n) (k : Nat) (ph : SenderPhase) : Next S4PC :=
  let a := senderAgent s d
  if k < count R s d then
    match ph with
    | .waitRoom =>
      .emitGroup ⟨a, .wait (.word (channelHead s.val d.val)) .ge (k + 1 - cap)
        (.atomic .sys .acquire), .noValue⟩ [] (fun _ => .sender k .loadX)
    | .loadX =>
      .emitGroup ⟨a, .access .load (xAddr d.val (off d s + k)) .plain, .noValue⟩ []
        (fun vs => .sender k (.storeSlot (vs.head?.join.getD (MemCell.real 0))))
    | .storeSlot val =>
      .emitGroup ⟨a, .access .store (channelSlot cap s.val d.val (k % cap)) .plain, .store val⟩ []
        (fun _ => .sender k .pubTail)
    | .pubTail =>
      .emitGroup ⟨a, .access .store (channelTail s.val d.val) (.atomic .sys .release),
        .store (.of .nat (k + 1))⟩ [] (fun _ => .sender (k + 1) .waitRoom)
  else .finish

/-- Next step of coordinator lane `coordAgent s d`: `sys` acquire on `channel_tail_idx` (`DC:253`),
`cta` release on `shared_channel_tail_idx` (`DC:255`), `cta` acquire on `warp_channel_head_idx`
(`DC:262`, G3), and `sys` release (or `relaxed` in the G2(a) negative control) on
`channel_head_idx` (`DC:265`). -/
def coordNext {n T : Nat} (R : MoERouting n T) (headStoreRelaxed : Bool)
    (s d : Fin n) (ph : CoordPhase) : Next S4PC :=
  let a := coordAgent s d
  let headMode : Mode := if headStoreRelaxed then .atomic .sys .relaxed else .atomic .sys .release
  match ph with
  | .waitTail cur =>
    if cur < count R s d then
      .emitGroup ⟨a, .wait (.word (channelTail s.val d.val)) .ge (cur + 1)
        (.atomic .sys .acquire), .noValue⟩ []
        (fun vs => .coord (.pubShared cur (readNatCellOpt vs.head?.join)))
    else .finish
  | .pubShared _ newTail =>
    .emitGroup ⟨a, .access .store (sharedTail s.val d.val) (.atomic .cta .release),
      .store (.of .nat newTail)⟩ []
      (fun _ => if newTail < count R s d then .coord (.waitWarpHead newTail)
                else .coord (.waitTail newTail))
  | .waitWarpHead newTail =>
    .emitGroup ⟨a, .wait (.word (warpHead s.val d.val)) .ge newTail
      (.atomic .cta .acquire), .noValue⟩ []
      (fun _ => .coord (.pubHead newTail))
  | .pubHead newTail =>
    .emitGroup ⟨a, .access .store (channelHead s.val d.val) headMode,
      .store (.of .nat newTail)⟩ []
      (fun _ => .coord (.waitTail newTail))

/-- Advance peer loop inside `redAgent s` for token `t`. -/
def redAdvancePeer (n t d : Nat) (acc : ℝ) (sh : Nat → Int) : RedPhase :=
  if d + 1 < n then .loadSH t (d + 1) acc sh else .storeOut t acc sh

/-- Next step of reduction warp `redAgent s`: loads `send_head` (`DC:281`), waits on
`shared_channel_tail_idx` (`DC:284`), plain-loads `channel_x_buffers` (`DC:312`), stores combined
sum into `recv_x` (`DC:325`), and `cta`-releases `warp_channel_head_idx` (`DC:343–345`, G3). -/
noncomputable def redNext (n T cap : Nat) (s : Fin n) (ph : RedPhase) : Next S4PC :=
  let a := redAgent s
  match ph with
  | .loadSH t d acc sh =>
    if t < T then
      .emitGroup ⟨a, .access .load (sendHeadAddr n s.val t d) .plain, .noValue⟩ []
        (fun vs =>
          let e := readIntCellOpt vs.head?.join
          let sh' := Function.update sh d e
          if 0 ≤ e then .red (.waitST t d acc sh' e)
          else .red (redAdvancePeer n t d acc sh'))
    else .finish
  | .waitST t d acc sh e =>
    .emitGroup ⟨a, .wait (.word (sharedTail s.val d)) .ge (e.toNat + 1)
      (.atomic .cta .acquire), .noValue⟩ []
      (fun _ => .red (.loadSlot t d acc sh e))
  | .loadSlot t d acc sh e =>
    .emitGroup ⟨a, .access .load (channelSlot cap s.val d (e.toNat % cap)) .plain, .noValue⟩ []
      (fun vs => .red (redAdvancePeer n t d (acc + readRealCellOpt vs.head?.join) sh))
  | .storeOut t acc sh =>
    .emitGroup ⟨a, .access .store (recvOut s.val t) .plain, .store (MemCell.real acc)⟩ []
      (fun _ => .red (.storeWH t 0 sh))
  | .storeWH t d sh =>
    .emitGroup ⟨a, .access .store (warpHead s.val d) (.atomic .cta .release),
      .store (.of .nat (nextHead (sh d)))⟩ []
      (fun _ => if d + 1 < n then .red (.storeWH t (d + 1) sh)
                else .red (.loadSH (t + 1) 0 0 (fun _ => 0)))

/-- Agent program for the parametric N-agent K28 S4 launch. -/
noncomputable def parametricCombineProgram (n T cap : Nat) (R : MoERouting n T)
    (off : Fin n → Fin n → Nat) (headStoreRelaxed : Bool) (a : Agent) : AgentProgram S4PC where
  segment _ := idleSegment a
  next pc _ :=
    match a, pc with
    | .group ⟨d, [0]⟩ s, .sender k ph =>
      if hs : s < n then if hd : d < n then
        senderNext cap R off ⟨s, hs⟩ ⟨d, hd⟩ k ph
      else .finish else .finish
    | .thread ⟨s, [1]⟩ 0 d, .coord ph =>
      if hs : s < n then if hd : d < n then
        coordNext R headStoreRelaxed ⟨s, hs⟩ ⟨d, hd⟩ ph
      else .finish else .finish
    | .group ⟨s, [1]⟩ 1, .red ph =>
      if hs : s < n then
        redNext n T cap ⟨s, hs⟩ ph
      else .finish
    | _, _ => .finish

/-- Starting cursor map for all `2 * n^2 + n` agents. -/
def parametricCombineStart (n : Nat) : Agent → Option S4PC
  | .group ⟨d, [0]⟩ s => if s < n ∧ d < n then some (.sender 0 .waitRoom) else none
  | .thread ⟨s, [1]⟩ 0 d => if s < n ∧ d < n then some (.coord (.waitTail 0)) else none
  | .group ⟨s, [1]⟩ 1 => if s < n then some (.red (.loadSH 0 0 0 (fun _ => 0))) else none
  | _ => none

/-- Parametric N-agent K28 S4 launch with single-change control knobs (`headStoreRelaxed` for
G2(a) `DC:265` and `symmOn` for symmetric heap visibility). -/
noncomputable def parametricCombineS4LaunchWith (n T cap : Nat) (_hcap : 0 < cap)
    (R : MoERouting n T) (off : Fin n → Fin n → Nat)
    (headStoreRelaxed : Bool := false) (symmOn : Bool := true) : Launch S4PC where
  program := parametricCombineProgram n T cap R off headStoreRelaxed
  start := parametricCombineStart n
  symm _ := symmOn
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := Protocol.Examples.writes

/-- Repaired G2(a) + G3 parametric N-agent K28 S4 launch (`headStoreRelaxed := false`,
`symmOn := true`). -/
noncomputable abbrev parametricCombineS4Launch (n T cap : Nat) (hcap : 0 < cap)
    (R : MoERouting n T) (off : Fin n → Fin n → Nat) : Launch S4PC :=
  parametricCombineS4LaunchWith n T cap hcap R off false true

@[simp] theorem start_sender {n : Nat} (s d : Fin n) :
    parametricCombineStart n (senderAgent s d) = some (.sender 0 .waitRoom) := by
  simp [parametricCombineStart, senderAgent, sendCta, s.isLt, d.isLt]

@[simp] theorem start_coord {n : Nat} (s d : Fin n) :
    parametricCombineStart n (coordAgent s d) = some (.coord (.waitTail 0)) := by
  simp [parametricCombineStart, coordAgent, recvCta, s.isLt, d.isLt]

@[simp] theorem start_red {n : Nat} (s : Fin n) :
    parametricCombineStart n (redAgent s) = some (.red (.loadSH 0 0 0 (fun _ => 0))) := by
  simp [parametricCombineStart, redAgent, recvCta, s.isLt]

private theorem start_isSome_cases {n : Nat} {a : Agent} (h : (parametricCombineStart n a).isSome) :
    (∃ s d : Fin n, a = senderAgent s d) ∨
    (∃ s d : Fin n, a = coordAgent s d) ∨
    (∃ s : Fin n, a = redAgent s) := by
  cases a with
  | rank _ => simp [parametricCombineStart] at h
  | cta _ => simp [parametricCombineStart] at h
  | group c g =>
    rcases c with ⟨r, pid⟩
    cases pid with
    | nil => simp [parametricCombineStart] at h
    | cons p rest =>
      cases rest with
      | cons _ _ => simp [parametricCombineStart] at h
      | nil =>
        match p with
        | 0 =>
          simp only [parametricCombineStart, Option.isSome_ite, Bool.false_eq_true, decide_eq_true_eq] at h
          exact Or.inl ⟨⟨g, h.1⟩, ⟨r, h.2⟩, rfl⟩
        | 1 =>
          match g with
          | 1 =>
            simp only [parametricCombineStart, Option.isSome_ite, Bool.false_eq_true, decide_eq_true_eq] at h
            exact Or.inr (Or.inr ⟨⟨r, h⟩, rfl⟩)
          | 0 | _ + 2 => simp [parametricCombineStart] at h
        | _ + 2 => simp [parametricCombineStart] at h
  | thread c g t =>
    rcases c with ⟨r, pid⟩
    cases pid with
    | nil => simp [parametricCombineStart] at h
    | cons p rest =>
      cases rest with
      | cons _ _ => simp [parametricCombineStart] at h
      | nil =>
        match p, g with
        | 1, 0 =>
          simp only [parametricCombineStart, Option.isSome_ite, Bool.false_eq_true, decide_eq_true_eq] at h
          exact Or.inr (Or.inl ⟨⟨r, h.1⟩, ⟨t, h.2⟩, rfl⟩)
        | 0, _ | _ + 2, _ | 1, _ + 1 => simp [parametricCombineStart] at h

@[simp] theorem program_next_sender {n T : Nat} (cap : Nat) (R : MoERouting n T)
    (off : Fin n → Fin n → Nat) (hr : Bool) (s d : Fin n) (k : Nat) (ph : SenderPhase)
    (σ : DistState) :
    (parametricCombineProgram n T cap R off hr (senderAgent s d)).next (.sender k ph) σ =
      senderNext cap R off s d k ph := by
  simp [parametricCombineProgram, senderAgent, sendCta, s.isLt, d.isLt]

@[simp] theorem program_next_coord {n T : Nat} (cap : Nat) (R : MoERouting n T)
    (off : Fin n → Fin n → Nat) (hr : Bool) (s d : Fin n) (ph : CoordPhase) (σ : DistState) :
    (parametricCombineProgram n T cap R off hr (coordAgent s d)).next (.coord ph) σ =
      coordNext R hr s d ph := by
  simp [parametricCombineProgram, coordAgent, recvCta, s.isLt, d.isLt]

@[simp] theorem program_next_red {n T : Nat} (cap : Nat) (R : MoERouting n T)
    (off : Fin n → Fin n → Nat) (hr : Bool) (s : Fin n) (ph : RedPhase) (σ : DistState) :
    (parametricCombineProgram n T cap R off hr (redAgent s)).next (.red ph) σ =
      redNext n T cap s ph := by
  simp [parametricCombineProgram, redAgent, recvCta, s.isLt]

/-! ## Section 3: `SoundLaunch` -/

private theorem next_emit_props {n T cap : Nat} {R : MoERouting n T} {off : Fin n → Fin n → Nat}
    {hr : Bool} {a : Agent} {pc : S4PC} {σ : DistState} {h : Emission} {t : List Emission}
    {k : List (Option MemCell) → S4PC}
    (hnext : (parametricCombineProgram n T cap R off hr a).next pc σ = .emitGroup h t k) :
    t = [] ∧ h.actor = a ∧ h.event.bump? = none ∧ ∀ tr, h.event ≠ .initiate tr := by
  unfold parametricCombineProgram at hnext
  dsimp only at hnext
  split at hnext
  · rename_i d s k' ph
    by_cases hs : s < n
    · by_cases hd : d < n
      · simp only [hs, hd, ↓reduceDIte, senderNext] at hnext
        by_cases hlt : k' < count R ⟨s, hs⟩ ⟨d, hd⟩
        · simp only [hlt, ↓reduceIte] at hnext
          cases ph <;> simp only [Next.emitGroup.injEq] at hnext <;>
            obtain ⟨rfl, rfl, _⟩ := hnext <;>
            exact ⟨rfl, rfl, rfl, fun _ hc => by cases hc⟩
        · simp [hlt] at hnext
      · simp [hs, hd] at hnext
    · simp [hs] at hnext
  · rename_i s d ph
    by_cases hs : s < n
    · by_cases hd : d < n
      · simp only [hs, hd, ↓reduceDIte, coordNext] at hnext
        cases ph with
        | waitTail cur =>
          by_cases hlt : cur < count R ⟨s, hs⟩ ⟨d, hd⟩
          · simp only [hlt, ↓reduceIte, Next.emitGroup.injEq] at hnext
            obtain ⟨rfl, rfl, _⟩ := hnext
            exact ⟨rfl, rfl, rfl, fun _ hc => by cases hc⟩
          · simp [hlt] at hnext
        | pubShared _ _ | waitWarpHead _ | pubHead _ =>
          simp only [Next.emitGroup.injEq] at hnext
          obtain ⟨rfl, rfl, _⟩ := hnext
          exact ⟨rfl, rfl, rfl, fun _ hc => by cases hc⟩
      · simp [hs, hd] at hnext
    · simp [hs] at hnext
  · rename_i s ph
    by_cases hs : s < n
    · simp only [hs, ↓reduceDIte, redNext] at hnext
      cases ph with
      | loadSH t' d' acc' sh' =>
        by_cases hlt : t' < T
        · simp only [hlt, ↓reduceIte, Next.emitGroup.injEq] at hnext
          obtain ⟨rfl, rfl, _⟩ := hnext
          exact ⟨rfl, rfl, rfl, fun _ hc => by cases hc⟩
        · simp [hlt] at hnext
      | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ | storeOut _ _ _ | storeWH _ _ _ =>
        simp only [Next.emitGroup.injEq] at hnext
        obtain ⟨rfl, rfl, _⟩ := hnext
        exact ⟨rfl, rfl, rfl, fun _ hc => by cases hc⟩
    · simp [hs] at hnext
  · cases hnext

private def SoundConfigInv (s : Config S4PC) : Prop :=
  (∀ a h t k, s.pc a = some (.waiting h t k) →
    t = [] ∧ h.actor = a ∧ h.event.bump? = none ∧ ∀ tr, h.event ≠ .initiate tr) ∧
  s.pending = [] ∧
  (∀ x ∈ s.history,
    (∀ a, x.program? = some a → x.owner = a) ∧
    (∀ actor ev, x.event? = some (actor, ev) → ev.bump? = none ∧ ∀ tr, ev ≠ .initiate tr))

private theorem soundConfigInv_initial {n T cap : Nat} {hcap : 0 < cap} {R : MoERouting n T}
    {off : Fin n → Fin n → Nat} {hr sym : Bool} (σ : DistState) :
    SoundConfigInv ((parametricCombineS4LaunchWith n T cap hcap R off hr sym).initial σ) := by
  refine ⟨fun a h t k hpc => ?_, rfl, fun x hx => by simp [Launch.initial] at hx⟩
  simp only [Launch.initial, parametricCombineS4LaunchWith] at hpc
  cases hs : parametricCombineStart n a <;> simp [hs] at hpc

private theorem soundConfigInv_step {n T cap : Nat} {hcap : 0 < cap} {R : MoERouting n T}
    {off : Fin n → Fin n → Nat} {hr sym : Bool} {s s' : Config S4PC} {c : Choice}
    (hinv : SoundConfigInv s)
    (hstep : step (parametricCombineS4LaunchWith n T cap hcap R off hr sym) s c s') :
    SoundConfigInv s' := by
  obtain ⟨hwait, hpend, hhist⟩ := hinv
  cases hstep with
  | @segment a pc seg mem atPC _ _ _ _ =>
    refine ⟨fun b h t k hpc => ?_, hpend, fun x hx => ?_⟩
    · by_cases e : b = a
      · subst e
        simp only [Function.update_self, parametricCombineS4LaunchWith] at hpc
        cases hn : (parametricCombineProgram n T cap R off hr b).next pc s.mem with
        | finish => simp [hn, Next.cursor] at hpc
        | emitGroup h0 t0 k0 =>
          simp only [hn, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
          obtain ⟨rfl, rfl, _⟩ := hpc
          exact next_emit_props hn
      · exact hwait b h t k (by simpa [Function.update_of_ne e] using hpc)
    · rcases List.mem_append.mp hx with hx | hx
      · exact hhist x hx
      · simp only [List.mem_singleton] at hx; subst hx
        exact ⟨fun b hb => by simp [Occurrence.program?] at hb; subst hb; rfl,
               fun _ _ he => by simp [Occurrence.event?] at he⟩
  | @fire a h t k _ _ atPC _ hgroup =>
    obtain ⟨rfl, hact, hnobump, hnoinit⟩ := hwait a h t k atPC
    cases hgroup with
    | cons _ _ _ hfire htail =>
      cases htail
      refine ⟨fun b h' t' k' hpc => ?_, ?_, fun x hx => ?_⟩
      · by_cases e : b = a
        · subst e; simp at hpc
        · exact hwait b h' t' k' (by simpa [Function.update_of_ne e] using hpc)
      · cases hfire <;> first | exact hpend | exact absurd rfl (hnoinit _)
      · rcases List.mem_append.mp hx with hx | hx
        · exact hhist x hx
        · simp only [List.mem_singleton] at hx; subst hx
          refine ⟨fun b hb => ?_, fun actor ev he => ?_⟩
          · simp only [Occurrence.program?, Option.some.injEq] at hb; subst hb; exact hact
          · simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at he
            obtain ⟨_, rfl⟩ := he
            exact ⟨hnobump, hnoinit⟩
  | deliver outstanding =>
    simp [hpend] at outstanding

private theorem soundConfigInv_run {n T cap : Nat} {hcap : 0 < cap} {R : MoERouting n T}
    {off : Fin n → Fin n → Nat} {hr sym : Bool} (σ : DistState) {sched : Schedule}
    {f : Config S4PC}
    (hrun : Run (parametricCombineS4LaunchWith n T cap hcap R off hr sym)
      ((parametricCombineS4LaunchWith n T cap hcap R off hr sym).initial σ) sched f) :
    SoundConfigInv f := by
  have go : ∀ {c₁ c₂ : Config S4PC} {sc : Schedule},
      SoundConfigInv c₁ →
      Run (parametricCombineS4LaunchWith n T cap hcap R off hr sym) c₁ sc c₂ →
      SoundConfigInv c₂ := by
    intro c₁ c₂ sc hc hr'
    induction hr' with
    | nil => exact hc
    | cons st _ ih => exact ih (soundConfigInv_step hc st)
  exact go (soundConfigInv_initial σ) hrun

private theorem setView_view_self (s : DistState) (a : Agent) :
    s.setView a (s.view a) = s := by
  cases a with
  | rank _ => rfl
  | cta c => exact s.setBlock_block c.rank c.pid
  | group _ _ => dsimp [DistState.setView, DistState.view]; exact s.setSubView_subView _
  | thread _ _ _ => dsimp [DistState.setView, DistState.view]; exact s.setSubView_subView _

/-- Kernel-proved `SoundLaunch` for `parametricCombineS4LaunchWith` for all `n, T, cap ≥ 1`,
`R`, `off`, and control flags `headStoreRelaxed`, `symmOn`. -/
theorem parametricCombineS4_soundLaunchWith (n T cap : Nat) (hcap : 0 < cap)
    (R : MoERouting n T) (off : Fin n → Fin n → Nat)
    (headStoreRelaxed : Bool := false) (symmOn : Bool := true) :
    SoundLaunch (parametricCombineS4LaunchWith n T cap hcap R off headStoreRelaxed symmOn) where
  localNext _ _ _ _ _ _ := rfl
  footprints a _ := by
    change Segment.FootprintSound (idleSegment a)
    constructor
    · intro s t run; cases run; intro _ _; rfl
    · intro s t run; cases run
      exact ⟨⟨s.view a, (setView_view_self s a).symm⟩, fun _ _ _ => rfl⟩
    · intro s t _ same
      refine ⟨rfl, rfl, ?_⟩; intro z run; cases run
      exact ⟨t, rfl, fun _ h => h.elim, same⟩
  pidLength a c hstart hcta := by
    rcases start_isSome_cases hstart with ⟨s, d, rfl⟩ | ⟨s, d, rfl⟩ | ⟨s, rfl⟩ <;>
      simp [senderAgent, coordAgent, redAgent, sendCta, recvCta, Agent.cta?] at hcta <;>
      subst hcta <;> rfl
  groups a pc σ h t k hnext := by
    obtain ⟨rfl, hact, -, -⟩ := next_emit_props hnext
    refine ⟨Or.inl rfl, fun x hx => ?_⟩
    simp only [List.mem_singleton] at hx; subst hx
    rw [hact]; exact agent_within_self a
  nestedPath σ sched f hrun x hx y hy a hxa hya := by
    have hhist := (soundConfigInv_run σ hrun).2.2
    rw [(hhist x hx).1 a hxa, (hhist y hy).1 a hya]
    exact Or.inl (agent_within_self a)
  uniqueThreadPath σ sched f hrun x hx y hy c g t hox hoy a b hxa hyb := by
    have hhist := (soundConfigInv_run σ hrun).2.2
    have e1 := (hhist x hx).1 a hxa
    have e2 := (hhist y hy).1 b hyb
    rw [hox] at e1; rw [hoy] at e2
    exact e1.symm.trans e2
  rosters σ sched f hrun pre x post htr c _ := by
    have hhist := (soundConfigInv_run σ hrun).2.2
    refine ⟨fun b hbump _ => ?_, fun _ _ _ _ _ hros => by simp [parametricCombineS4LaunchWith] at hros⟩
    have hxtr : x ∈ f.trace := by rw [htr]; simp
    obtain ⟨occ, hocc, hev⟩ := List.mem_filterMap.mp hxtr
    have hnone := ((hhist occ hocc).2 x.1 x.2 hev).1
    simp [hnone] at hbump

/-- Kernel-proved `SoundLaunch` for the repaired parametric N-agent K28 S4 launch. -/
theorem parametricCombineS4_soundLaunch (n T cap : Nat) (hcap : 0 < cap)
    (R : MoERouting n T) (off : Fin n → Fin n → Nat) :
    SoundLaunch (parametricCombineS4Launch n T cap hcap R off) :=
  parametricCombineS4_soundLaunchWith n T cap hcap R off false true

/-! ## Section 4: S4 Premises and Abstraction Function `toProtocolState` -/

/-- S4 after-notify premise (item 2.5): K27 cleared `channel_head_idx` and `channel_tail_idx` to `0`
and left `k27SendHead R` in `send_head`. -/
structure AfterNotifyS4 (n T : Nat) (R : MoERouting n T) (σ₀ : DistState) : Prop where
  head : ∀ s d : Fin n, σ₀.cell (channelHead s.val d.val) = .of .nat 0
  tail : ∀ s d : Fin n, σ₀.cell (channelTail s.val d.val) = .of .nat 0
  sendHead : ∀ (s : Fin n) (t : Fin T) (d : Fin n),
    σ₀.cell (sendHeadAddr n s.val t.val d.val) = .of .int (k27SendHead R s t d)

/-- S4 dispatch-plus-expert row layout premise (item 2.7): row `off d s + pos R s d t` of rank `d`
holds `MemCell.real (back s d (t, ()))`. -/
def RowLayoutS4 (n T : Nat) (R : MoERouting n T) (off : Fin n → Fin n → Nat)
    (back : Fin n → RankTensor n (Fin T × Unit)) (σ₀ : DistState) : Prop :=
  ∀ (s : Fin n) (t : Fin T) (d : Fin n), d ∈ R.dest s t →
    σ₀.cell (xAddr d.val (off d s + pos R s d t)) = MemCell.real (back s d (t, ()))

/-- S4 K28 own start premise: CTA-shared `shared_channel_tail_idx` and `warp_channel_head_idx`
initialized to `0` before `T.sync_threads` (`DC:230–237`). -/
structure StartS4 (n : Nat) (σ₀ : DistState) : Prop where
  sharedTail : ∀ s d : Fin n, σ₀.cell (sharedTail s.val d.val) = .of .nat 0
  warpHead : ∀ s d : Fin n, σ₀.cell (warpHead s.val d.val) = .of .nat 0

/-- Project sender `written` counter from its S4 cursor. -/
def senderWrittenOfCursor (C : Nat) : Option (Cursor S4PC) → Nat
  | none => C
  | some (.ready (.sender k .pubTail)) => k + 1
  | some (.ready (.sender k _)) => k
  | some (.waiting _ _ kcont) =>
    match kcont [none] with
    | .sender k _ => k
    | _ => 0
  | _ => 0

/-- Project `sharedTail` of channel `(s, d)` from S4 memory and coordinator cursor. -/
def coordSharedTailOfCursor (mem : DistState) (s d : Nat) : Option (Cursor S4PC) → Nat
  | some (.ready (.coord (.pubShared _ newTail))) => newTail
  | some (.waiting ⟨_, .access .store p _, .store v⟩ _ _) =>
    if p = sharedTail s d then readNatCell v else readNatCell (mem.cell (sharedTail s d))
  | _ => readNatCell (mem.cell (sharedTail s d))

/-- Project `head` of channel `(s, d)` from S4 memory and coordinator cursor. -/
def coordHeadOfCursor (mem : DistState) (s d : Nat) : Option (Cursor S4PC) → Nat
  | some (.ready (.coord (.pubHead newTail))) => newTail
  | some (.waiting ⟨_, .access .store p _, .store v⟩ _ _) =>
    if p = channelHead s d then readNatCell v else readNatCell (mem.cell (channelHead s d))
  | _ => readNatCell (mem.cell (channelHead s d))

/-- Project `tok s` from `redAgent s`'s S4 cursor. -/
def redTokOfCursor (n T : Nat) : Option (Cursor S4PC) → Nat
  | none => T
  | some (.ready (.red (.loadSH t _ _ _))) => t
  | some (.ready (.red (.waitST t _ _ _ _))) => t
  | some (.ready (.red (.loadSlot t _ _ _ _))) => t
  | some (.ready (.red (.storeOut t _ _))) => t
  | some (.ready (.red (.storeWH t _ _))) => t + 1
  | some (.waiting ⟨_, .access .load p _, _⟩ _ kcont) =>
    if p.region.name = "send_head" then p.offset / n
    else match kcont [none] with
         | .red (.loadSH t _ _ _) => t
         | .red (.storeOut t _ _) => t
         | _ => 0
  | some (.waiting ⟨_, .wait _ _ _ _, _⟩ _ kcont) =>
    match kcont [none] with
    | .red (.loadSlot t _ _ _ _) => t
    | _ => 0
  | some (.waiting ⟨_, .access .store p _, _⟩ _ kcont) =>
    if p.region.name = "recv_x" then p.offset
    else match kcont [none] with
         | .red (.storeWH t _ _) => t + 1
         | .red (.loadSH t' _ _ _) => t'
         | _ => 0
  | _ => 0

/-- Project `acc s` from `redAgent s`'s S4 cursor. -/
noncomputable def redAccOfCursor : Option (Cursor S4PC) → Option (Unit → ℝ)
  | some (.ready (.red (.storeOut _ a _))) => some (fun _ => a)
  | some (.waiting ⟨_, .access .store p _, .store v⟩ _ _) =>
    if p.region.name = "recv_x" then some (fun _ => readRealCell v) else none
  | _ => none

/-- Project `warpHead (s, d)` from S4 memory and `redAgent s`'s S4 cursor. -/
def redWarpHeadOfCursor (mem : DistState) (s d : Nat) : Option (Cursor S4PC) → Nat
  | some (.ready (.red (.storeWH _ _ sh))) => nextHead (sh d)
  | some (.waiting ⟨_, .access .store p _, .store v⟩ _ kcont) =>
    if p.region.name = "warp_channel_head_idx" then
      match kcont [none] with
      | .red (.storeWH _ _ sh) => nextHead (sh d)
      | _ => if p = warpHead s d then readNatCell v else readNatCell (mem.cell (warpHead s d))
    else readNatCell (mem.cell (warpHead s d))
  | _ => readNatCell (mem.cell (warpHead s d))

/-- Explicit forward-simulation abstraction mapping an S4 configuration `cfg : Config S4PC` to
`#2607`'s protocol state `Parametric.State n T cap Unit`. -/
noncomputable def toProtocolState {n T : Nat} (cap : Nat) (R : MoERouting n T)
    (cfg : Config S4PC) : Parametric.State n T cap Unit where
  sendHead s t d := readIntCell (cfg.mem.cell (sendHeadAddr n s.val t.val d.val))
  x d i _ := readRealCell (cfg.mem.cell (xAddr d.val i))
  ring c m _ := readRealCell (cfg.mem.cell (channelSlot cap c.1.val c.2.val m.val))
  written c := senderWrittenOfCursor (count R c.1 c.2) (cfg.pc (senderAgent c.1 c.2))
  tail c := readNatCell (cfg.mem.cell (channelTail c.1.val c.2.val))
  sharedTail c := coordSharedTailOfCursor cfg.mem c.1.val c.2.val (cfg.pc (coordAgent c.1 c.2))
  warpHead c := redWarpHeadOfCursor cfg.mem c.1.val c.2.val (cfg.pc (redAgent c.1))
  head c := coordHeadOfCursor cfg.mem c.1.val c.2.val (cfg.pc (coordAgent c.1 c.2))
  tok s := redTokOfCursor n T (cfg.pc (redAgent s))
  acc s := redAccOfCursor (cfg.pc (redAgent s))
  out s t _ := readRealCell (cfg.mem.cell (recvOut s.val t.val))

/-- Reading the real-valued combined output tensor `recv_x` out of an S4 `DistState`. -/
noncomputable def combineOfS4State (n T : Nat) (mem : DistState) : RankTensor n (Fin T × Unit) :=
  fun s idx => readRealCell (mem.cell (recvOut s.val idx.1.val))

theorem toProtocolState_afterNotify {n T cap : Nat} {hcap : 0 < cap} {R : MoERouting n T}
    {off : Fin n → Fin n → Nat} {hr sym : Bool} {σ₀ : DistState}
    (hAN : AfterNotifyS4 n T R σ₀) :
    AfterNotify R (toProtocolState cap R
      ((parametricCombineS4LaunchWith n T cap hcap R off hr sym).initial σ₀)) where
  head c := by
    simp [toProtocolState, Launch.initial, parametricCombineS4LaunchWith, coordHeadOfCursor,
      hAN.head c.1 c.2]
  tail c := by
    simp [toProtocolState, Launch.initial, parametricCombineS4LaunchWith, hAN.tail c.1 c.2]
  sendHead := by
    funext s t d
    simp [toProtocolState, Launch.initial, hAN.sendHead s t d]

theorem toProtocolState_rowLayout {n T cap : Nat} {hcap : 0 < cap} {R : MoERouting n T}
    {off : Fin n → Fin n → Nat} {back : Fin n → RankTensor n (Fin T × Unit)}
    {hr sym : Bool} {σ₀ : DistState} (hRL : RowLayoutS4 n T R off back σ₀) :
    RowLayout R off back (toProtocolState cap R
      ((parametricCombineS4LaunchWith n T cap hcap R off hr sym).initial σ₀)) := by
  intro s t d hd ⟨⟩
  simp [toProtocolState, Launch.initial, hRL s t d hd]

theorem toProtocolState_start {n T cap : Nat} {hcap : 0 < cap} {R : MoERouting n T}
    {off : Fin n → Fin n → Nat} {hr sym : Bool} {σ₀ : DistState}
    (hST : StartS4 n σ₀) :
    Start (toProtocolState cap R
      ((parametricCombineS4LaunchWith n T cap hcap R off hr sym).initial σ₀)) where
  written c := by
    simp [toProtocolState, Launch.initial, parametricCombineS4LaunchWith, senderWrittenOfCursor]
  sharedTail c := by
    simp [toProtocolState, Launch.initial, parametricCombineS4LaunchWith, coordSharedTailOfCursor,
      hST.sharedTail c.1 c.2]
  warpHead c := by
    simp [toProtocolState, Launch.initial, parametricCombineS4LaunchWith, redWarpHeadOfCursor,
      hST.warpHead c.1 c.2]
  tok s := by
    simp [toProtocolState, Launch.initial, parametricCombineS4LaunchWith, redTokOfCursor]
  acc s := by
    simp [toProtocolState, Launch.initial, parametricCombineS4LaunchWith, redAccOfCursor]

/-! ### Companion Two-Flag Control Launch (`ctaSharedPlain`, Preserving Sign-Package Definitions) -/

/-- Coordinator step with an explicit G3 control flag `ctaSharedPlain` (`.plain` wait on
`warp_channel_head_idx` at `DC:262` when `true`, identical to `coordNext` when `false`). -/
def coordNextWithCta {n T : Nat} (R : MoERouting n T) (headStoreRelaxed : Bool)
    (s d : Fin n) (ph : CoordPhase) (ctaSharedPlain : Bool := false) : Next S4PC :=
  let a := coordAgent s d
  let headMode : Mode := if headStoreRelaxed then .atomic .sys .relaxed else .atomic .sys .release
  let warpHeadWaitMode : Mode := if ctaSharedPlain then .plain else .atomic .cta .acquire
  match ph with
  | .waitTail cur =>
    if cur < count R s d then
      .emitGroup ⟨a, .wait (.word (channelTail s.val d.val)) .ge (cur + 1)
        (.atomic .sys .acquire), .noValue⟩ []
        (fun vs => .coord (.pubShared cur (readNatCellOpt vs.head?.join)))
    else .finish
  | .pubShared _ newTail =>
    .emitGroup ⟨a, .access .store (sharedTail s.val d.val) (.atomic .cta .release),
      .store (.of .nat newTail)⟩ []
      (fun _ => if newTail < count R s d then .coord (.waitWarpHead newTail)
                else .coord (.waitTail newTail))
  | .waitWarpHead newTail =>
    .emitGroup ⟨a, .wait (.word (warpHead s.val d.val)) .ge newTail
      warpHeadWaitMode, .noValue⟩ []
      (fun _ => .coord (.pubHead newTail))
  | .pubHead newTail =>
    .emitGroup ⟨a, .access .store (channelHead s.val d.val) headMode,
      .store (.of .nat newTail)⟩ []
      (fun _ => .coord (.waitTail newTail))

private theorem coordNextWithCta_false {n T : Nat} (R : MoERouting n T) (hr : Bool)
    (s d : Fin n) (ph : CoordPhase) :
    coordNextWithCta R hr s d ph false = coordNext R hr s d ph := by
  cases ph <;> rfl

/-- Reduction-warp step with an explicit G3 control flag `ctaSharedPlain` (`.plain` store to
`warp_channel_head_idx` at `DC:343–345` when `true`, identical to `redNext` when `false`). -/
noncomputable def redNextWithCta (n T cap : Nat) (s : Fin n) (ph : RedPhase)
    (ctaSharedPlain : Bool := false) : Next S4PC :=
  let a := redAgent s
  let warpHeadStoreMode : Mode := if ctaSharedPlain then .plain else .atomic .cta .release
  match ph with
  | .loadSH t d acc sh =>
    if t < T then
      .emitGroup ⟨a, .access .load (sendHeadAddr n s.val t d) .plain, .noValue⟩ []
        (fun vs =>
          let e := readIntCellOpt vs.head?.join
          let sh' := Function.update sh d e
          if 0 ≤ e then .red (.waitST t d acc sh' e)
          else .red (redAdvancePeer n t d acc sh'))
    else .finish
  | .waitST t d acc sh e =>
    .emitGroup ⟨a, .wait (.word (sharedTail s.val d)) .ge (e.toNat + 1)
      (.atomic .cta .acquire), .noValue⟩ []
      (fun _ => .red (.loadSlot t d acc sh e))
  | .loadSlot t d acc sh e =>
    .emitGroup ⟨a, .access .load (channelSlot cap s.val d (e.toNat % cap)) .plain, .noValue⟩ []
      (fun vs => .red (redAdvancePeer n t d (acc + readRealCellOpt vs.head?.join) sh))
  | .storeOut t acc sh =>
    .emitGroup ⟨a, .access .store (recvOut s.val t) .plain, .store (MemCell.real acc)⟩ []
      (fun _ => .red (.storeWH t 0 sh))
  | .storeWH t d sh =>
    .emitGroup ⟨a, .access .store (warpHead s.val d) warpHeadStoreMode,
      .store (.of .nat (nextHead (sh d)))⟩ []
      (fun _ => if d + 1 < n then .red (.storeWH t (d + 1) sh)
                else .red (.loadSH (t + 1) 0 0 (fun _ => 0)))

private theorem redNextWithCta_false (n T cap : Nat) (s : Fin n) (ph : RedPhase) :
    redNextWithCta n T cap s ph false = redNext n T cap s ph := by
  cases ph <;> rfl

/-- Companion agent program adding the `ctaSharedPlain` control knob without modifying
`parametricCombineProgram`. -/
noncomputable def parametricCombineProgramWithCta (n T cap : Nat) (R : MoERouting n T)
    (off : Fin n → Fin n → Nat) (headStoreRelaxed : Bool)
    (ctaSharedPlain : Bool := false) (a : Agent) : AgentProgram S4PC where
  segment _ := idleSegment a
  next pc _ :=
    match a, pc with
    | .group ⟨d, [0]⟩ s, .sender k ph =>
      if hs : s < n then if hd : d < n then
        senderNext cap R off ⟨s, hs⟩ ⟨d, hd⟩ k ph
      else .finish else .finish
    | .thread ⟨s, [1]⟩ 0 d, .coord ph =>
      if hs : s < n then if hd : d < n then
        coordNextWithCta R headStoreRelaxed ⟨s, hs⟩ ⟨d, hd⟩ ph ctaSharedPlain
      else .finish else .finish
    | .group ⟨s, [1]⟩ 1, .red ph =>
      if hs : s < n then
        redNextWithCta n T cap ⟨s, hs⟩ ph ctaSharedPlain
      else .finish
    | _, _ => .finish

private theorem parametricCombineProgramWithCta_false (n T cap : Nat) (R : MoERouting n T)
    (off : Fin n → Fin n → Nat) (hr : Bool) (a : Agent) :
    parametricCombineProgramWithCta n T cap R off hr false a =
      parametricCombineProgram n T cap R off hr a := rfl

/-- Companion N-agent K28 S4 launch adding the `ctaSharedPlain` control knob (`G3`
`DC:262`/`DC:343–345`). Leaves every sign-package definition byte-identical and equals
`parametricCombineS4LaunchWith` when `ctaSharedPlain = false`
(`parametricCombineS4TwoFlagLaunchWith_false`). -/
noncomputable def parametricCombineS4TwoFlagLaunchWith (n T cap : Nat) (_hcap : 0 < cap)
    (R : MoERouting n T) (off : Fin n → Fin n → Nat)
    (headStoreRelaxed : Bool := false) (symmOn : Bool := true)
    (ctaSharedPlain : Bool := false) : Launch S4PC where
  program := parametricCombineProgramWithCta n T cap R off headStoreRelaxed ctaSharedPlain
  start := parametricCombineStart n
  symm _ := symmOn
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := Protocol.Examples.writes

/-- At `ctaSharedPlain = false`, the companion two-flag launch equals the sign-package launch
`parametricCombineS4LaunchWith`. -/
theorem parametricCombineS4TwoFlagLaunchWith_false (n T cap : Nat) (hcap : 0 < cap)
    (R : MoERouting n T) (off : Fin n → Fin n → Nat) (hr sym : Bool) :
    parametricCombineS4TwoFlagLaunchWith n T cap hcap R off hr sym false =
      parametricCombineS4LaunchWith n T cap hcap R off hr sym := rfl

@[simp] private theorem program_next_sender_withCta {n T : Nat} (cap : Nat) (R : MoERouting n T)
    (off : Fin n → Fin n → Nat) (hr cp : Bool) (s d : Fin n) (k : Nat) (ph : SenderPhase)
    (σ : DistState) :
    (parametricCombineProgramWithCta n T cap R off hr cp (senderAgent s d)).next (.sender k ph) σ =
      senderNext cap R off s d k ph := by
  simp [parametricCombineProgramWithCta, senderAgent, sendCta, s.isLt, d.isLt]

@[simp] private theorem program_next_coord_withCta {n T : Nat} (cap : Nat) (R : MoERouting n T)
    (off : Fin n → Fin n → Nat) (hr cp : Bool) (s d : Fin n) (ph : CoordPhase) (σ : DistState) :
    (parametricCombineProgramWithCta n T cap R off hr cp (coordAgent s d)).next (.coord ph) σ =
      coordNextWithCta R hr s d ph cp := by
  simp [parametricCombineProgramWithCta, coordAgent, recvCta, s.isLt, d.isLt]

@[simp] private theorem program_next_red_withCta {n T : Nat} (cap : Nat) (R : MoERouting n T)
    (off : Fin n → Fin n → Nat) (hr cp : Bool) (s : Fin n) (ph : RedPhase) (σ : DistState) :
    (parametricCombineProgramWithCta n T cap R off hr cp (redAgent s)).next (.red ph) σ =
      redNextWithCta n T cap s ph cp := by
  simp [parametricCombineProgramWithCta, redAgent, recvCta, s.isLt]

private theorem next_emit_props_withCta {n T cap : Nat} {R : MoERouting n T}
    {off : Fin n → Fin n → Nat} {hr cp : Bool} {a : Agent} {pc : S4PC} {σ : DistState}
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → S4PC}
    (hnext : (parametricCombineProgramWithCta n T cap R off hr cp a).next pc σ = .emitGroup h t k) :
    t = [] ∧ h.actor = a ∧ h.event.bump? = none ∧ (∀ tr, h.event ≠ .initiate tr) := by
  unfold parametricCombineProgramWithCta at hnext
  dsimp only at hnext
  split at hnext
  · rename_i d s k' ph
    by_cases hs : s < n
    · by_cases hd : d < n
      · simp only [hs, hd, ↓reduceDIte, senderNext] at hnext
        by_cases hlt : k' < count R ⟨s, hs⟩ ⟨d, hd⟩
        · simp only [hlt, ↓reduceIte] at hnext
          cases ph <;> simp only [Next.emitGroup.injEq] at hnext <;>
            obtain ⟨rfl, rfl, _⟩ := hnext <;>
            exact ⟨rfl, rfl, rfl, fun _ hc => by cases hc⟩
        · simp [hlt] at hnext
      · simp [hs, hd] at hnext
    · simp [hs] at hnext
  · rename_i s d ph
    by_cases hs : s < n
    · by_cases hd : d < n
      · simp only [hs, hd, ↓reduceDIte, coordNextWithCta] at hnext
        cases ph with
        | waitTail cur =>
          by_cases hlt : cur < count R ⟨s, hs⟩ ⟨d, hd⟩
          · simp only [hlt, ↓reduceIte, Next.emitGroup.injEq] at hnext
            obtain ⟨rfl, rfl, _⟩ := hnext
            exact ⟨rfl, rfl, rfl, fun _ hc => by cases hc⟩
          · simp [hlt] at hnext
        | pubShared _ _ | waitWarpHead _ | pubHead _ =>
          simp only [Next.emitGroup.injEq] at hnext
          obtain ⟨rfl, rfl, _⟩ := hnext
          exact ⟨rfl, rfl, rfl, fun _ hc => by cases hc⟩
      · simp [hs, hd] at hnext
    · simp [hs] at hnext
  · rename_i s ph
    by_cases hs : s < n
    · simp only [hs, ↓reduceDIte, redNextWithCta] at hnext
      cases ph with
      | loadSH t' d' acc' sh' =>
        by_cases hlt : t' < T
        · simp only [hlt, ↓reduceIte, Next.emitGroup.injEq] at hnext
          obtain ⟨rfl, rfl, _⟩ := hnext
          exact ⟨rfl, rfl, rfl, fun _ hc => by cases hc⟩
        · simp [hlt] at hnext
      | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ | storeOut _ _ _ | storeWH _ _ _ =>
        simp only [Next.emitGroup.injEq] at hnext
        obtain ⟨rfl, rfl, _⟩ := hnext
        exact ⟨rfl, rfl, rfl, fun _ hc => by cases hc⟩
    · simp [hs] at hnext
  · cases hnext

private theorem toProtocolState_afterNotify_withCta {n T cap : Nat} {hcap : 0 < cap}
    {R : MoERouting n T} {off : Fin n → Fin n → Nat} {hr sym cp : Bool} {σ₀ : DistState}
    (hAN : AfterNotifyS4 n T R σ₀) :
    AfterNotify R (toProtocolState cap R
      ((parametricCombineS4TwoFlagLaunchWith n T cap hcap R off hr sym cp).initial σ₀)) := by
  refine ⟨fun c => ?_, fun c => ?_, ?_⟩
  · simp [toProtocolState, Launch.initial, parametricCombineS4TwoFlagLaunchWith,
      coordHeadOfCursor, hAN.head c.1 c.2]
  · simp [toProtocolState, Launch.initial, parametricCombineS4TwoFlagLaunchWith, hAN.tail c.1 c.2]
  · funext s t d; simp [toProtocolState, Launch.initial, hAN.sendHead s t d]

private theorem toProtocolState_rowLayout_withCta {n T cap : Nat} {hcap : 0 < cap}
    {R : MoERouting n T} {off : Fin n → Fin n → Nat}
    {back : Fin n → RankTensor n (Fin T × Unit)} {hr sym cp : Bool} {σ₀ : DistState}
    (hRL : RowLayoutS4 n T R off back σ₀) :
    RowLayout R off back (toProtocolState cap R
      ((parametricCombineS4TwoFlagLaunchWith n T cap hcap R off hr sym cp).initial σ₀)) := by
  intro s t d hd ⟨⟩
  simp [toProtocolState, Launch.initial, hRL s t d hd]

private theorem toProtocolState_start_withCta {n T cap : Nat} {hcap : 0 < cap}
    {R : MoERouting n T} {off : Fin n → Fin n → Nat} {hr sym cp : Bool} {σ₀ : DistState}
    (hST : StartS4 n σ₀) :
    Start (toProtocolState cap R
      ((parametricCombineS4TwoFlagLaunchWith n T cap hcap R off hr sym cp).initial σ₀)) := by
  refine ⟨fun c => ?_, fun c => ?_, fun c => ?_, fun s => ?_, fun s => ?_⟩
  · simp [toProtocolState, Launch.initial, parametricCombineS4TwoFlagLaunchWith, senderWrittenOfCursor]
  · simp [toProtocolState, Launch.initial, parametricCombineS4TwoFlagLaunchWith,
      coordSharedTailOfCursor, hST.sharedTail c.1 c.2]
  · simp [toProtocolState, Launch.initial, parametricCombineS4TwoFlagLaunchWith,
      redWarpHeadOfCursor, hST.warpHead c.1 c.2]
  · simp [toProtocolState, Launch.initial, parametricCombineS4TwoFlagLaunchWith, redTokOfCursor]
  · simp [toProtocolState, Launch.initial, parametricCombineS4TwoFlagLaunchWith, redAccOfCursor]

/-! ## Section 5: Execution Invariant, Simulation to `Parametric.lean`, `¬ Fault`, and Liveness -/

section ExecutionProof

variable {n T cap : Nat} {hcap : 0 < cap} {R : MoERouting n T}
  {off : Fin n → Fin n → Nat} {back : Fin n → RankTensor n (Fin T × Unit)}
  {hr cp : Bool} {σ₀ : DistState}

private noncomputable abbrev LW (n T cap : Nat) (hcap : 0 < cap) (R : MoERouting n T)
    (off : Fin n → Fin n → Nat) (hr cp : Bool) :=
  parametricCombineS4TwoFlagLaunchWith n T cap hcap R off hr true cp

private theorem coordSharedTailOfCursor_mem_eq {m₁ m₂ : DistState} {s d : Nat}
    {cur : Option (Cursor S4PC)} (h : m₁.cell (sharedTail s d) = m₂.cell (sharedTail s d)) :
    coordSharedTailOfCursor m₁ s d cur = coordSharedTailOfCursor m₂ s d cur := by
  cases cur with
  | none => simp [coordSharedTailOfCursor, h]
  | some c =>
    cases c with
    | ready pc => cases pc <;> (try cases ‹CoordPhase›) <;> simp [coordSharedTailOfCursor, h]
    | waiting em _ _ =>
      rcases em with ⟨_, ev, dat⟩
      cases ev <;> (try cases ‹AccessKind›) <;> (try cases dat) <;> simp [coordSharedTailOfCursor, h]

private theorem coordHeadOfCursor_mem_eq {m₁ m₂ : DistState} {s d : Nat}
    {cur : Option (Cursor S4PC)} (h : m₁.cell (channelHead s d) = m₂.cell (channelHead s d)) :
    coordHeadOfCursor m₁ s d cur = coordHeadOfCursor m₂ s d cur := by
  cases cur with
  | none => simp [coordHeadOfCursor, h]
  | some c =>
    cases c with
    | ready pc => cases pc <;> (try cases ‹CoordPhase›) <;> simp [coordHeadOfCursor, h]
    | waiting em _ _ =>
      rcases em with ⟨_, ev, dat⟩
      cases ev <;> (try cases ‹AccessKind›) <;> (try cases dat) <;> simp [coordHeadOfCursor, h]

private theorem redWarpHeadOfCursor_mem_eq {m₁ m₂ : DistState} {s d : Nat}
    {cur : Option (Cursor S4PC)} (h : m₁.cell (warpHead s d) = m₂.cell (warpHead s d)) :
    redWarpHeadOfCursor m₁ s d cur = redWarpHeadOfCursor m₂ s d cur := by
  cases cur with
  | none => simp [redWarpHeadOfCursor, h]
  | some c =>
    cases c with
    | ready pc => cases pc <;> (try cases ‹RedPhase›) <;> simp [redWarpHeadOfCursor, h]
    | waiting em _ kc =>
      rcases em with ⟨_, ev, dat⟩
      cases ev <;> (try cases ‹AccessKind›) <;> (try cases dat) <;> simp [redWarpHeadOfCursor, h]

private theorem putCell_ne_region (mem : DistState) {p q : Addr} (v : MemCell)
    (hne : q.region ≠ p.region) : (mem.putCell p v).cell q = mem.cell q :=
  DistState.cell_putCell_ne mem (fun h => hne (congrArg Addr.region h)) v

/-- Sender PC invariant for channel `(s, d)`. -/
private def SenderPCInv (cap : Nat) (R : MoERouting n T) (off : Fin n → Fin n → Nat)
    (σ₀ : DistState) (s d : Fin n) (cfg : Config S4PC) : Prop :=
  let st := toProtocolState cap R cfg
  let C := count R s d
  (cfg.pc (senderAgent s d) = none ∧ st.written (s, d) = C ∧ st.tail (s, d) = C) ∨
  ∃ k ph,
    (cfg.pc (senderAgent s d) = some (.ready (.sender k ph)) ∨
      cfg.pc (senderAgent s d) = (senderNext cap R off s d k ph).cursor ∧ k < C) ∧
    k ≤ C ∧
    match ph with
    | .waitRoom => st.written (s, d) = k ∧ st.tail (s, d) = k
    | .loadX => k < C ∧ st.written (s, d) = k ∧ st.tail (s, d) = k ∧
        k + 1 ≤ readNatCell (cfg.mem.cell (channelHead s.val d.val)) + cap
    | .storeSlot val => k < C ∧ st.written (s, d) = k ∧ st.tail (s, d) = k ∧
        k + 1 ≤ readNatCell (cfg.mem.cell (channelHead s.val d.val)) + cap ∧
        val = σ₀.cell (xAddr d.val (off d s + k))
    | .pubTail => k < C ∧ st.written (s, d) = k + 1 ∧ st.tail (s, d) = k

/-- Coordinator PC invariant for channel `(s, d)`. -/
private def CoordPCInv (R : MoERouting n T) (hr cp : Bool)
    (s d : Fin n) (cfg : Config S4PC) : Prop :=
  let C := count R s d
  let mST := readNatCell (cfg.mem.cell (sharedTail s.val d.val))
  let mH := readNatCell (cfg.mem.cell (channelHead s.val d.val))
  (cfg.pc (coordAgent s d) = none ∧ mST = C ∧ mH ≤ C) ∨
  ∃ ph,
    (cfg.pc (coordAgent s d) = some (.ready (.coord ph)) ∨
      cfg.pc (coordAgent s d) = (coordNextWithCta R hr s d ph cp).cursor ∧
        match ph with | .waitTail cur => cur < C | _ => True) ∧
    match ph with
    | .waitTail cur => cur ≤ C ∧ mST = cur ∧ (cur < C → mH = cur) ∧ mH ≤ cur
    | .pubShared cur newTail => cur < newTail ∧ newTail ≤ C ∧ mST = cur ∧ mH = cur
    | .waitWarpHead newTail => 0 < newTail ∧ newTail < C ∧ mST = newTail ∧ mH < newTail
    | .pubHead newTail => 0 < newTail ∧ newTail < C ∧ mST = newTail ∧ mH < newTail

/-- Reduction warp PC invariant for receiver rank `s`. -/
private def RedPCInv (cap : Nat) (R : MoERouting n T)
    (back : Fin n → RankTensor n (Fin T × Unit)) (cp : Bool) (s : Fin n) (cfg : Config S4PC) : Prop :=
  let st := toProtocolState cap R cfg
  (cfg.pc (redAgent s) = none ∧
    ∀ d : Fin n, readNatCell (cfg.mem.cell (warpHead s.val d.val)) = st.warpHead (s, d)) ∨
  ∃ ph,
    (cfg.pc (redAgent s) = some (.ready (.red ph)) ∨
      cfg.pc (redAgent s) = (redNextWithCta n T cap s ph cp).cursor ∧
        match ph with | .loadSH t _ _ _ => t < T | _ => True) ∧
    match ph with
    | .loadSH t d acc sh =>
      t ≤ T ∧ (t = T → d = 0) ∧
      (∀ d' : Fin n, readNatCell (cfg.mem.cell (warpHead s.val d'.val)) = st.warpHead (s, d')) ∧
      ∀ ht : t < T, d < n ∧
        (∀ d' : Fin n, d'.val < d → sh d'.val = k27SendHead R s ⟨t, ht⟩ d') ∧
        (∀ d' : Fin n, d'.val < d → d' ∈ R.dest s ⟨t, ht⟩ →
          pos R s d' t < readNatCell (cfg.mem.cell (sharedTail s.val d'.val))) ∧
        acc = ∑ d' ∈ Finset.univ.filter (fun d' : Fin n => d'.val < d ∧ d' ∈ R.dest s ⟨t, ht⟩),
          back s d' (⟨t, ht⟩, ())
    | .waitST t d acc sh e =>
      (∀ d' : Fin n, readNatCell (cfg.mem.cell (warpHead s.val d'.val)) = st.warpHead (s, d')) ∧
      ∃ ht : t < T, ∃ hd : d < n,
        e = k27SendHead R s ⟨t, ht⟩ ⟨d, hd⟩ ∧ 0 ≤ e ∧
        (∀ d' : Fin n, d'.val ≤ d → sh d'.val = k27SendHead R s ⟨t, ht⟩ d') ∧
        (∀ d' : Fin n, d'.val < d → d' ∈ R.dest s ⟨t, ht⟩ →
          pos R s d' t < readNatCell (cfg.mem.cell (sharedTail s.val d'.val))) ∧
        acc = ∑ d' ∈ Finset.univ.filter (fun d' : Fin n => d'.val < d ∧ d' ∈ R.dest s ⟨t, ht⟩),
          back s d' (⟨t, ht⟩, ())
    | .loadSlot t d acc sh e =>
      (∀ d' : Fin n, readNatCell (cfg.mem.cell (warpHead s.val d'.val)) = st.warpHead (s, d')) ∧
      ∃ ht : t < T, ∃ hd : d < n,
        e = k27SendHead R s ⟨t, ht⟩ ⟨d, hd⟩ ∧ 0 ≤ e ∧
        (∀ d' : Fin n, d'.val ≤ d → sh d'.val = k27SendHead R s ⟨t, ht⟩ d') ∧
        (∀ d' : Fin n, d'.val ≤ d → d' ∈ R.dest s ⟨t, ht⟩ →
          pos R s d' t < readNatCell (cfg.mem.cell (sharedTail s.val d'.val))) ∧
        acc = ∑ d' ∈ Finset.univ.filter (fun d' : Fin n => d'.val < d ∧ d' ∈ R.dest s ⟨t, ht⟩),
          back s d' (⟨t, ht⟩, ())
    | .storeOut t acc sh =>
      (∀ d' : Fin n, readNatCell (cfg.mem.cell (warpHead s.val d'.val)) = st.warpHead (s, d')) ∧
      ∃ ht : t < T,
        (∀ d' : Fin n, sh d'.val = k27SendHead R s ⟨t, ht⟩ d') ∧
        acc = ∑ d' ∈ R.dest s ⟨t, ht⟩, back s d' (⟨t, ht⟩, ())
    | .storeWH t d sh =>
      ∃ ht : t < T, d < n ∧
        (∀ d' : Fin n, sh d'.val = k27SendHead R s ⟨t, ht⟩ d') ∧
        (∀ d' : Fin n, d'.val < d →
          readNatCell (cfg.mem.cell (warpHead s.val d'.val)) = nextHead (sh d'.val)) ∧
        (∀ d' : Fin n, d ≤ d'.val →
          readNatCell (cfg.mem.cell (warpHead s.val d'.val)) = pos R s d' t ∨
          (readNatCell (cfg.mem.cell (warpHead s.val d'.val)) = k27Sentinel ∧
            pos R s d' t = count R s d'))

/-- Combined execution invariant (independent of `headStoreRelaxed` and `ctaSharedPlain`). -/
private structure ExecInv (n T cap : Nat) (hcap : 0 < cap) (R : MoERouting n T)
    (off : Fin n → Fin n → Nat) (back : Fin n → RankTensor n (Fin T × Unit))
    (hr cp : Bool) (σ₀ : DistState) (cfg : Config S4PC) : Prop where
  protoReach : Reachable R cap hcap off
    (toProtocolState cap R ((LW n T cap hcap R off hr cp).initial σ₀))
    (toProtocolState cap R cfg)
  pending_nil : cfg.pending = []
  other_none : ∀ a, parametricCombineStart n a = none → cfg.pc a = none
  no_init : ∀ x ∈ cfg.history, ∀ a tr, x.event? ≠ some (a, .initiate tr)
  mem_x : ∀ d i, cfg.mem.cell (xAddr d i) = σ₀.cell (xAddr d i)
  mem_sh : ∀ (s : Fin n) (t : Fin T) (d : Fin n),
    cfg.mem.cell (sendHeadAddr n s.val t.val d.val) = .of .int (k27SendHead R s t d)
  mem_tail : ∀ s d : Fin n, ∃ v : Nat, cfg.mem.cell (channelTail s.val d.val) = .of .nat v
  mem_head : ∀ s d : Fin n, ∃ v : Nat, cfg.mem.cell (channelHead s.val d.val) = .of .nat v
  mem_st : ∀ s d : Fin n, ∃ v : Nat, cfg.mem.cell (sharedTail s.val d.val) = .of .nat v
  mem_wh : ∀ s d : Fin n, ∃ v : Nat, cfg.mem.cell (warpHead s.val d.val) = .of .nat v
  sender : ∀ s d : Fin n, SenderPCInv cap R off σ₀ s d cfg
  coord : ∀ s d : Fin n, CoordPCInv R hr cp s d cfg
  red : ∀ s : Fin n, RedPCInv cap R back cp s cfg

private theorem no_inFlight_of_no_init {h : History}
    (hni : ∀ x ∈ h, ∀ a tr, x.event? ≠ some (a, .initiate tr)) (p : Addr) :
    ¬ InFlight (h.filterMap Occurrence.event?) p := by
  intro hinf
  unfold InFlight at hinf
  obtain ⟨t, ht, _⟩ := hinf
  unfold Transfer.pending at ht
  have hpos : 0 < (h.filterMap Occurrence.event?).countP (fun e => decide (e.2 = .initiate t)) := by
    omega
  rw [List.countP_pos_iff] at hpos
  obtain ⟨⟨a, ev⟩, hmem, hdec⟩ := hpos
  simp only [decide_eq_true_eq] at hdec
  subst hdec
  obtain ⟨occ, hocc, hev⟩ := List.mem_filterMap.mp hmem
  exact hni occ hocc a t hev

private theorem filter_lt_succ {n : Nat} (P : Fin n → Prop) [DecidablePred P]
    {d : Nat} (hd : d < n) :
    Finset.univ.filter (fun d' : Fin n => d'.val < d + 1 ∧ P d') =
    if P ⟨d, hd⟩ then
      insert ⟨d, hd⟩ (Finset.univ.filter (fun d' : Fin n => d'.val < d ∧ P d'))
    else
      Finset.univ.filter (fun d' : Fin n => d'.val < d ∧ P d') := by
  ext x
  split_ifs with hP
  · simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert]
    constructor
    · intro ⟨hlt, hx⟩
      by_cases he : x.val = d
      · exact Or.inl (Fin.ext he)
      · exact Or.inr ⟨by omega, hx⟩
    · rintro (rfl | ⟨hlt, hx⟩)
      · exact ⟨Nat.lt_succ_self d, hP⟩
      · exact ⟨Nat.lt_trans hlt (Nat.lt_succ_self d), hx⟩
  · simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    constructor
    · intro ⟨hlt, hx⟩
      refine ⟨?_, hx⟩
      by_contra hge
      have hxval : x.val = d := by omega
      have he : x = ⟨d, hd⟩ := Fin.ext hxval
      subst he; exact hP hx
    · intro ⟨hlt, hx⟩; exact ⟨by omega, hx⟩

private theorem execInv_paramInv (hAN : AfterNotifyS4 n T R σ₀)
    (hRL : RowLayoutS4 n T R off back σ₀) (hST : StartS4 n σ₀)
    {cfg : Config S4PC} (inv : ExecInv n T cap hcap R off back hr cp σ₀ cfg) :
    Inv R cap hcap off back
      (toProtocolState cap R ((LW n T cap hcap R off hr cp).initial σ₀))
      (toProtocolState cap R cfg) :=
  inv_reachable (toProtocolState_afterNotify_withCta hAN) (toProtocolState_rowLayout_withCta hRL)
    (toProtocolState_start_withCta hST) inv.protoReach

private theorem coord_memH_le_stH {cfg : Config S4PC} {s d : Fin n}
    (hc : CoordPCInv R hr cp s d cfg) :
    readNatCell (cfg.mem.cell (channelHead s.val d.val)) ≤
      (toProtocolState cap R cfg).head (s, d) := by
  rcases hc with ⟨hnone, _, _⟩ | ⟨ph, hpc, hph⟩
  · simp [toProtocolState, hnone, coordHeadOfCursor]
  · rcases hpc with hpc | ⟨hpc, _⟩
    · cases ph with
      | pubHead newTail => simp only [toProtocolState, hpc, coordHeadOfCursor]; omega
      | waitTail _ | pubShared _ _ | waitWarpHead _ => simp [toProtocolState, hpc, coordHeadOfCursor]
    · cases ph with
      | waitTail cur =>
        simp only [coordNextWithCta] at hpc
        split_ifs at hpc
        · simp [toProtocolState, hpc, Next.cursor, coordHeadOfCursor, channelHead, channelTail]
        · simp [toProtocolState, hpc, Next.cursor, coordHeadOfCursor]
      | pubShared _ _ =>
        simp [toProtocolState, hpc, coordNextWithCta, Next.cursor, coordHeadOfCursor, channelHead, sharedTail]
      | waitWarpHead _ =>
        simp [toProtocolState, hpc, coordNextWithCta, Next.cursor, coordHeadOfCursor, channelHead, warpHead]
      | pubHead newTail =>
        simp only [toProtocolState, hpc, coordNextWithCta, Next.cursor, coordHeadOfCursor, ↓reduceIte,
          readNatCell_nat]
        omega

private theorem coord_memST_le_stST {cfg : Config S4PC} {s d : Fin n}
    (hc : CoordPCInv R hr cp s d cfg) :
    readNatCell (cfg.mem.cell (sharedTail s.val d.val)) ≤
      (toProtocolState cap R cfg).sharedTail (s, d) := by
  rcases hc with ⟨hnone, _, _⟩ | ⟨ph, hpc, hph⟩
  · simp [toProtocolState, hnone, coordSharedTailOfCursor]
  · rcases hpc with hpc | ⟨hpc, _⟩
    · cases ph with
      | pubShared _ newTail => simp only [toProtocolState, hpc, coordSharedTailOfCursor]; omega
      | waitTail _ | waitWarpHead _ | pubHead _ =>
        simp [toProtocolState, hpc, coordSharedTailOfCursor]
    · cases ph with
      | waitTail cur =>
        simp only [coordNextWithCta] at hpc
        split_ifs at hpc
        · simp [toProtocolState, hpc, Next.cursor, coordSharedTailOfCursor, sharedTail, channelTail]
        · simp [toProtocolState, hpc, Next.cursor, coordSharedTailOfCursor]
      | pubShared _ newTail =>
        simp only [toProtocolState, hpc, coordNextWithCta, Next.cursor, coordSharedTailOfCursor, ↓reduceIte,
          readNatCell_nat]
        omega
      | waitWarpHead _ =>
        simp [toProtocolState, hpc, coordNextWithCta, Next.cursor, coordSharedTailOfCursor, sharedTail, warpHead]
      | pubHead _ =>
        simp [toProtocolState, hpc, coordNextWithCta, Next.cursor, coordSharedTailOfCursor, sharedTail, channelHead]

private theorem red_storeWH_tok_wh {cfg : Config S4PC} {s : Fin n} {t d : Nat} {sh : Nat → Int}
    (hpc : cfg.pc (redAgent s) = some (.ready (.red (.storeWH t d sh))) ∨
      cfg.pc (redAgent s) = (redNextWithCta n T cap s (.storeWH t d sh) cp).cursor)
    (hlt : ∀ d' : Fin n, d'.val < d →
      readNatCell (cfg.mem.cell (warpHead s.val d'.val)) = nextHead (sh d'.val)) :
    (toProtocolState cap R cfg).tok s = t + 1 ∧
    ∀ d' : Fin n, (toProtocolState cap R cfg).warpHead (s, d') = nextHead (sh d'.val) := by
  rcases hpc with hpc | hpc
  · exact ⟨by simp [toProtocolState, hpc, redTokOfCursor],
           fun d' => by simp [toProtocolState, hpc, redWarpHeadOfCursor]⟩
  · simp only [redNextWithCta, Next.cursor] at hpc
    refine ⟨?_, fun d' => ?_⟩
    · simp only [toProtocolState, hpc, redTokOfCursor, warpHead, String.reduceEq, ↓reduceIte]
      split_ifs <;> rfl
    · simp only [toProtocolState, hpc, redWarpHeadOfCursor, warpHead]
      by_cases hn : d + 1 < n
      · simp [hn]
      · simp only [hn, ↓reduceIte]
        by_cases he : d'.val = d
        · simp [he]
        · have hne : (⟨.shared (recvCta s.val), "warp_channel_head_idx", d⟩ : Addr) ≠
              ⟨.shared (recvCta s.val), "warp_channel_head_idx", d'.val⟩ := by
            intro h; simp at h; exact he h.symm
          simp only [hne, ↓reduceIte]
          exact hlt d' (by have := d'.isLt; omega)

private theorem red_memWH_le_pos (hAN : AfterNotifyS4 n T R σ₀)
    (hRL : RowLayoutS4 n T R off back σ₀) (hST : StartS4 n σ₀)
    {cfg : Config S4PC} (inv : ExecInv n T cap hcap R off back hr cp σ₀ cfg)
    {s d : Fin n} (hlt : pos R s d ((toProtocolState cap R cfg).tok s) < count R s d) :
    readNatCell (cfg.mem.cell (warpHead s.val d.val)) ≤
      pos R s d ((toProtocolState cap R cfg).tok s) := by
  have hpi := execInv_paramInv hAN hRL hST inv
  have hwhPos : (toProtocolState cap R cfg).warpHead (s, d) =
      pos R s d ((toProtocolState cap R cfg).tok s) := by
    rcases hpi.warp s d with h1 | h2
    · exact h1
    · omega
  rcases inv.red s with ⟨_, hw⟩ | ⟨ph, hpc, hph⟩
  · rw [hw d, hwhPos]
  · cases ph with
    | loadSH _ _ _ _ => rw [hph.2.2.1 d, hwhPos]
    | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ | storeOut _ _ _ => rw [hph.1 d, hwhPos]
    | storeWH t' d' sh' =>
      obtain ⟨ht', hd', hsh', hlt', hge'⟩ := hph
      have hpc' : cfg.pc (redAgent s) = some (.ready (.red (.storeWH t' d' sh'))) ∨
          cfg.pc (redAgent s) = (redNextWithCta n T cap s (.storeWH t' d' sh') cp).cursor :=
        hpc.imp id And.left
      obtain ⟨htok, hwh⟩ := red_storeWH_tok_wh (R := R) hpc' hlt'
      by_cases hdd : d.val < d'
      · rw [hlt' d hdd, ← hwh d, hwhPos]
      · have hle : d' ≤ d.val := by omega
        rcases hge' d hle with h1 | h2
        · rw [h1, htok]; exact pos_mono R s d (Nat.le_succ t')
        · have hm : pos R s d t' ≤ pos R s d (t' + 1) := pos_mono R s d (Nat.le_succ t')
          rw [htok] at hlt; omega

private theorem execInv_initial (hAN : AfterNotifyS4 n T R σ₀)
    (hST : StartS4 n σ₀) :
    ExecInv n T cap hcap R off back hr cp σ₀ ((LW n T cap hcap R off hr cp).initial σ₀) where
  protoReach := .refl
  pending_nil := rfl
  other_none a h := by simp [Launch.initial, LW, parametricCombineS4TwoFlagLaunchWith, h]
  no_init x hx := by simp [Launch.initial] at hx
  mem_x _ _ := rfl
  mem_sh s t d := hAN.sendHead s t d
  mem_tail s d := ⟨0, hAN.tail s d⟩
  mem_head s d := ⟨0, hAN.head s d⟩
  mem_st s d := ⟨0, hST.sharedTail s d⟩
  mem_wh s d := ⟨0, hST.warpHead s d⟩
  sender s d := Or.inr ⟨0, .waitRoom,
    Or.inl (by simp [Launch.initial, LW, parametricCombineS4TwoFlagLaunchWith]),
    Nat.zero_le _,
    ⟨by simp [toProtocolState, Launch.initial, LW, parametricCombineS4TwoFlagLaunchWith, senderWrittenOfCursor],
     by simp [toProtocolState, Launch.initial, hAN.tail s d]⟩⟩
  coord s d := Or.inr ⟨.waitTail 0,
    Or.inl (by simp [Launch.initial, LW, parametricCombineS4TwoFlagLaunchWith]),
    ⟨Nat.zero_le _, by simp [Launch.initial, hST.sharedTail s d],
     fun _ => by simp [Launch.initial, hAN.head s d],
     by simp [Launch.initial, hAN.head s d]⟩⟩
  red s := Or.inr ⟨.loadSH 0 0 0 (fun _ => 0),
    Or.inl (by simp [Launch.initial, LW, parametricCombineS4TwoFlagLaunchWith]),
    ⟨Nat.zero_le _, fun _ => rfl,
     fun d' => by simp [toProtocolState, Launch.initial, LW, parametricCombineS4TwoFlagLaunchWith, redWarpHeadOfCursor],
     fun _ => ⟨Nat.lt_of_le_of_lt (Nat.zero_le s.val) s.isLt,
       fun _ h => by omega, fun _ h => by omega, by simp⟩⟩⟩

private theorem toProtocolState_update_pc_eq {cfg : Config S4PC} {a : Agent}
    {cur : Option (Cursor S4PC)} {hist : History}
    (hSender : ∀ s d : Fin n, a = senderAgent s d →
      senderWrittenOfCursor (count R s d) cur =
      senderWrittenOfCursor (count R s d) (cfg.pc (senderAgent s d)))
    (hCoordST : ∀ s d : Fin n, a = coordAgent s d →
      coordSharedTailOfCursor cfg.mem s.val d.val cur =
      coordSharedTailOfCursor cfg.mem s.val d.val (cfg.pc (coordAgent s d)))
    (hCoordH : ∀ s d : Fin n, a = coordAgent s d →
      coordHeadOfCursor cfg.mem s.val d.val cur =
      coordHeadOfCursor cfg.mem s.val d.val (cfg.pc (coordAgent s d)))
    (hRedTok : ∀ s : Fin n, a = redAgent s →
      redTokOfCursor n T cur = redTokOfCursor n T (cfg.pc (redAgent s)))
    (hRedAcc : ∀ s : Fin n, a = redAgent s →
      redAccOfCursor cur = redAccOfCursor (cfg.pc (redAgent s)))
    (hRedWH : ∀ s d : Fin n, a = redAgent s →
      redWarpHeadOfCursor cfg.mem s.val d.val cur =
      redWarpHeadOfCursor cfg.mem s.val d.val (cfg.pc (redAgent s))) :
    toProtocolState cap R { cfg with history := hist, pc := Function.update cfg.pc a cur } =
    toProtocolState cap R cfg := by
  cases cfg with | mk m pc =>
  simp only [toProtocolState]
  congr 1
  · funext ⟨s, d⟩
    by_cases h : senderAgent s d = a
    · subst h; simp only [Function.update_self]; exact hSender s d rfl
    · simp [Function.update_of_ne h]
  · funext ⟨s, d⟩
    by_cases h : coordAgent s d = a
    · subst h; simp only [Function.update_self]; exact hCoordST s d rfl
    · simp [Function.update_of_ne h]
  · funext ⟨s, d⟩
    by_cases h : redAgent s = a
    · subst h; simp only [Function.update_self]; exact hRedWH s d rfl
    · simp [Function.update_of_ne h]
  · funext ⟨s, d⟩
    by_cases h : coordAgent s d = a
    · subst h; simp only [Function.update_self]; exact hCoordH s d rfl
    · simp [Function.update_of_ne h]
  · funext s
    by_cases h : redAgent s = a
    · subst h; simp only [Function.update_self]; exact hRedTok s rfl
    · simp [Function.update_of_ne h]
  · funext s
    by_cases h : redAgent s = a
    · subst h; simp only [Function.update_self]; exact hRedAcc s rfl
    · simp [Function.update_of_ne h]

private theorem paramState_eq {s₁ s₂ : Parametric.State n T cap Unit}
    (h1 : s₁.sendHead = s₂.sendHead) (h2 : s₁.x = s₂.x) (h3 : s₁.ring = s₂.ring)
    (h4 : s₁.written = s₂.written) (h5 : s₁.tail = s₂.tail) (h6 : s₁.sharedTail = s₂.sharedTail)
    (h7 : s₁.warpHead = s₂.warpHead) (h8 : s₁.head = s₂.head) (h9 : s₁.tok = s₂.tok)
    (h10 : s₁.acc = s₂.acc) (h11 : s₁.out = s₂.out) : s₁ = s₂ := by
  cases s₁; cases s₂; cases h1; cases h2; cases h3; cases h4; cases h5
  cases h6; cases h7; cases h8; cases h9; cases h10; cases h11; rfl

private theorem next_cursor_ne_ready (nx : Next S4PC) (pc : S4PC) :
    nx.cursor ≠ some (.ready pc) := by cases nx <;> simp [Next.cursor]

/-- `step.segment` always stutters `toProtocolState` and preserves `ExecInv`. -/
private theorem execInv_segment {cfg : Config S4PC} {a : Agent} {pc : S4PC} {seg : Segment}
    {mem : DistState} (inv : ExecInv n T cap hcap R off back hr cp σ₀ cfg)
    (atPC : cfg.pc a = some (.ready pc))
    (code : seg = ((LW n T cap hcap R off hr cp).program a).segment pc)
    (success : seg.run cfg.mem = some mem) :
    let cfg' : Config S4PC := { cfg with
      mem := mem
      history := cfg.history ++ [.segment a (seg.reads cfg.mem) (seg.writes cfg.mem)]
      pc := Function.update cfg.pc a ((((LW n T cap hcap R off hr cp).program a).next pc cfg.mem).cursor) }
    toProtocolState cap R cfg' = toProtocolState cap R cfg ∧
    ExecInv n T cap hcap R off back hr cp σ₀ cfg' := by
  have hmemEq : mem = cfg.mem := by
    rw [code] at success
    simp [LW, parametricCombineS4TwoFlagLaunchWith, parametricCombineProgramWithCta, idleSegment] at success
    exact success.symm
  subst hmemEq
  have hstartSome : (parametricCombineStart n a).isSome := by
    by_contra hn
    have hnone : parametricCombineStart n a = none := by
      cases hs : parametricCombineStart n a <;> simp_all
    rw [inv.other_none a hnone] at atPC; cases atPC
  let cur' := (((LW n T cap hcap R off hr cp).program a).next pc cfg.mem).cursor
  let cfg' : Config S4PC := { cfg with
    history := cfg.history ++ [.segment a (seg.reads cfg.mem) (seg.writes cfg.mem)]
    pc := Function.update cfg.pc a cur' }
  have hstEq : toProtocolState cap R cfg' = toProtocolState cap R cfg := by
    apply toProtocolState_update_pc_eq
    · intro s d ha; subst ha
      rcases inv.sender s d with ⟨hnone, _⟩ | ⟨k, ph, hpc, hk, hph⟩
      · rw [atPC] at hnone; cases hnone
      · rcases hpc with hpc | ⟨hpc, _⟩
        · rw [atPC] at hpc; cases hpc
          simp only [cur', LW, parametricCombineS4TwoFlagLaunchWith, program_next_sender_withCta, atPC]
          unfold senderNext
          by_cases hlt : k < count R s d
          · cases ph <;> simp [hlt, Next.cursor, senderWrittenOfCursor]
          · have hkeq : k = count R s d := by omega
            cases ph with
            | waitRoom => simp [hlt, Next.cursor, senderWrittenOfCursor, hkeq]
            | loadX | storeSlot _ | pubTail => exact absurd hph.1 hlt
        · exact absurd (hpc.symm.trans atPC) (next_cursor_ne_ready _ _)
    · intro s d ha; subst ha
      rcases inv.coord s d with ⟨hnone, _⟩ | ⟨ph, hpc, _⟩
      · rw [atPC] at hnone; cases hnone
      · rcases hpc with hpc | ⟨hpc, _⟩
        · rw [atPC] at hpc; cases hpc
          simp only [cur', LW, parametricCombineS4TwoFlagLaunchWith, program_next_coord_withCta, atPC]
          unfold coordNextWithCta
          cases ph with
          | waitTail cur =>
            by_cases hlt : cur < count R s d <;>
              simp [hlt, Next.cursor, coordSharedTailOfCursor, sharedTail, channelTail]
          | pubShared _ _ => simp [Next.cursor, coordSharedTailOfCursor]
          | waitWarpHead _ => simp [Next.cursor, coordSharedTailOfCursor, sharedTail, warpHead]
          | pubHead _ => simp [Next.cursor, coordSharedTailOfCursor, sharedTail, channelHead]
        · exact absurd (hpc.symm.trans atPC) (next_cursor_ne_ready _ _)
    · intro s d ha; subst ha
      rcases inv.coord s d with ⟨hnone, _⟩ | ⟨ph, hpc, _⟩
      · rw [atPC] at hnone; cases hnone
      · rcases hpc with hpc | ⟨hpc, _⟩
        · rw [atPC] at hpc; cases hpc
          simp only [cur', LW, parametricCombineS4TwoFlagLaunchWith, program_next_coord_withCta, atPC]
          unfold coordNextWithCta
          cases ph with
          | waitTail cur =>
            by_cases hlt : cur < count R s d <;>
              simp [hlt, Next.cursor, coordHeadOfCursor, channelHead, channelTail]
          | pubShared _ _ => simp [Next.cursor, coordHeadOfCursor, channelHead, sharedTail]
          | waitWarpHead _ => simp [Next.cursor, coordHeadOfCursor, channelHead, warpHead]
          | pubHead _ => simp [Next.cursor, coordHeadOfCursor]
        · exact absurd (hpc.symm.trans atPC) (next_cursor_ne_ready _ _)
    · intro s ha; subst ha
      rcases inv.red s with ⟨hnone, _⟩ | ⟨ph, hpc, hph⟩
      · rw [atPC] at hnone; cases hnone
      · rcases hpc with hpc | ⟨hpc, _⟩
        · rw [atPC] at hpc; cases hpc
          simp only [cur', LW, parametricCombineS4TwoFlagLaunchWith, program_next_red_withCta, atPC]
          unfold redNextWithCta
          cases ph with
          | loadSH t d acc sh =>
            by_cases hlt : t < T
            · obtain ⟨hd, _⟩ := hph.2.2.2 hlt
              have hdiv : (t * n + d) / n = t := by
                rw [Nat.mul_comm, Nat.mul_add_div (Nat.lt_of_le_of_lt (Nat.zero_le d) hd),
                  Nat.div_eq_of_lt hd, Nat.add_zero]
              simp [hlt, Next.cursor, redTokOfCursor, sendHeadAddr, hdiv]
            · have hteq : t = T := by omega
              simp [hlt, Next.cursor, redTokOfCursor, hteq]
          | waitST _ _ _ _ _ => simp [Next.cursor, redTokOfCursor]
          | loadSlot _ _ _ _ _ =>
            simp only [Next.cursor, redTokOfCursor, channelSlot, String.reduceEq, ↓reduceIte, redAdvancePeer]
            split_ifs <;> rfl
          | storeOut _ _ _ => simp [Next.cursor, redTokOfCursor, recvOut]
          | storeWH _ _ _ =>
            simp only [Next.cursor, redTokOfCursor, warpHead, String.reduceEq, ↓reduceIte]
            split_ifs <;> rfl
        · exact absurd (hpc.symm.trans atPC) (next_cursor_ne_ready _ _)
    · intro s ha; subst ha
      rcases inv.red s with ⟨hnone, _⟩ | ⟨ph, hpc, _⟩
      · rw [atPC] at hnone; cases hnone
      · rcases hpc with hpc | ⟨hpc, _⟩
        · rw [atPC] at hpc; cases hpc
          simp only [cur', LW, parametricCombineS4TwoFlagLaunchWith, program_next_red_withCta, atPC]
          unfold redNextWithCta
          cases ph with
          | loadSH t _ _ _ => by_cases hlt : t < T <;> simp [hlt, Next.cursor, redAccOfCursor]
          | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ => simp [Next.cursor, redAccOfCursor]
          | storeOut _ _ _ => simp [Next.cursor, redAccOfCursor, recvOut]
          | storeWH _ _ _ => simp [Next.cursor, redAccOfCursor, warpHead]
        · exact absurd (hpc.symm.trans atPC) (next_cursor_ne_ready _ _)
    · intro s d ha; subst ha
      rcases inv.red s with ⟨hnone, _⟩ | ⟨ph, hpc, hph⟩
      · rw [atPC] at hnone; cases hnone
      · rcases hpc with hpc | ⟨hpc, _⟩
        · rw [atPC] at hpc; cases hpc
          simp only [cur', LW, parametricCombineS4TwoFlagLaunchWith, program_next_red_withCta, atPC]
          unfold redNextWithCta
          cases ph with
          | loadSH t _ _ _ => by_cases hlt : t < T <;> simp [hlt, Next.cursor, redWarpHeadOfCursor]
          | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ => simp [Next.cursor, redWarpHeadOfCursor]
          | storeOut _ _ _ => simp [Next.cursor, redWarpHeadOfCursor, recvOut]
          | storeWH t d' sh =>
            obtain ⟨_, _, _, hlt', _⟩ := hph
            by_cases hnext : d' + 1 < n
            · simp [hnext, Next.cursor, redWarpHeadOfCursor, warpHead]
            · simp only [hnext, ↓reduceIte, Next.cursor, redWarpHeadOfCursor, warpHead]
              by_cases hdeq : d.val = d'
              · simp [hdeq]
              · have hdlt : d.val < d' := by have := d.isLt; omega
                have hne : (⟨.shared (recvCta s.val), "warp_channel_head_idx", d'⟩ : Addr) ≠
                    ⟨.shared (recvCta s.val), "warp_channel_head_idx", d.val⟩ := by
                  intro h; simp at h; exact hdeq h.symm
                simp only [hne, ↓reduceIte]
                exact hlt' d hdlt
        · exact absurd (hpc.symm.trans atPC) (next_cursor_ne_ready _ _)
  change toProtocolState cap R cfg' = toProtocolState cap R cfg ∧
    ExecInv n T cap hcap R off back hr cp σ₀ cfg'
  refine ⟨hstEq, { inv with
    protoReach := hstEq ▸ inv.protoReach
    other_none := fun b hb => by
      have hne : b ≠ a := by intro e; subst e; rw [hb] at hstartSome; cases hstartSome
      simpa [cfg', Function.update_of_ne hne] using inv.other_none b hb
    no_init := fun x hx b tr => by
      rcases List.mem_append.mp hx with hx | hx
      · exact inv.no_init x hx b tr
      · simp only [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?]
    sender := fun s d => ?_
    coord := fun s d => ?_
    red := fun s => ?_ }⟩
  · by_cases ha : senderAgent s d = a
    · subst ha
      rcases inv.sender s d with ⟨hnone, _⟩ | ⟨k, ph, hpc, hk, hph⟩
      · rw [atPC] at hnone; cases hnone
      · rcases hpc with hpc | ⟨hpc, _⟩
        · rw [atPC] at hpc; cases hpc
          by_cases hlt : k < count R s d
          · refine Or.inr ⟨k, ph, Or.inr ⟨?_, hlt⟩, hk, ?_⟩
            · simp [cfg', cur', LW, parametricCombineS4TwoFlagLaunchWith]
            · simpa [hstEq] using hph
          · have hkeq : k = count R s d := by omega
            cases ph with
            | waitRoom =>
              refine Or.inl ⟨?_, by rw [hstEq]; exact hph.1.trans hkeq, by rw [hstEq]; exact hph.2.trans hkeq⟩
              simp [cfg', cur', LW, parametricCombineS4TwoFlagLaunchWith, senderNext, hlt, Next.cursor]
            | loadX | storeSlot _ | pubTail => exact absurd hph.1 hlt
        · exact absurd (hpc.symm.trans atPC) (next_cursor_ne_ready _ _)
    · have hpcEq : cfg'.pc (senderAgent s d) = cfg.pc (senderAgent s d) :=
        Function.update_of_ne ha _ _
      simpa [SenderPCInv, hstEq, hpcEq] using inv.sender s d
  · by_cases ha : coordAgent s d = a
    · subst ha
      rcases inv.coord s d with ⟨hnone, _⟩ | ⟨ph, hpc, hph⟩
      · rw [atPC] at hnone; cases hnone
      · rcases hpc with hpc | ⟨hpc, _⟩
        · rw [atPC] at hpc; cases hpc
          cases ph with
          | waitTail cur =>
            by_cases hlt : cur < count R s d
            · refine Or.inr ⟨.waitTail cur, Or.inr ⟨?_, hlt⟩, hph⟩
              simp [cfg', cur', LW, parametricCombineS4TwoFlagLaunchWith]
            · have heq : cur = count R s d := by omega
              refine Or.inl ⟨?_, by dsimp only [cfg']; rw [hph.2.1, heq], by dsimp only [cfg']; have := hph.2.2.2; omega⟩
              simp [cfg', cur', LW, parametricCombineS4TwoFlagLaunchWith, coordNextWithCta, hlt, Next.cursor]
          | pubShared cur newTail =>
            exact Or.inr ⟨.pubShared cur newTail,
              Or.inr ⟨by simp [cfg', cur', LW, parametricCombineS4TwoFlagLaunchWith], trivial⟩, hph⟩
          | waitWarpHead newTail =>
            exact Or.inr ⟨.waitWarpHead newTail,
              Or.inr ⟨by simp [cfg', cur', LW, parametricCombineS4TwoFlagLaunchWith], trivial⟩, hph⟩
          | pubHead newTail =>
            exact Or.inr ⟨.pubHead newTail,
              Or.inr ⟨by simp [cfg', cur', LW, parametricCombineS4TwoFlagLaunchWith], trivial⟩, hph⟩
        · exact absurd (hpc.symm.trans atPC) (next_cursor_ne_ready _ _)
    · have hpcEq : cfg'.pc (coordAgent s d) = cfg.pc (coordAgent s d) :=
        Function.update_of_ne ha _ _
      simpa [CoordPCInv, hpcEq] using inv.coord s d
  · by_cases ha : redAgent s = a
    · subst ha
      rcases inv.red s with ⟨hnone, _⟩ | ⟨ph, hpc, hph⟩
      · rw [atPC] at hnone; cases hnone
      · rcases hpc with hpc | ⟨hpc, _⟩
        · rw [atPC] at hpc; cases hpc
          cases ph with
          | loadSH t d acc sh =>
            by_cases hlt : t < T
            · refine Or.inr ⟨.loadSH t d acc sh, Or.inr ⟨?_, hlt⟩, ?_⟩
              · simp [cfg', cur', LW, parametricCombineS4TwoFlagLaunchWith]
              · simpa [hstEq] using hph
            · refine Or.inl ⟨?_, fun d' => by rw [hstEq]; exact hph.2.2.1 d'⟩
              simp [cfg', cur', LW, parametricCombineS4TwoFlagLaunchWith, redNextWithCta, hlt, Next.cursor]
          | waitST t d acc sh e =>
            exact Or.inr ⟨.waitST t d acc sh e,
              Or.inr ⟨by simp [cfg', cur', LW, parametricCombineS4TwoFlagLaunchWith], trivial⟩,
              by simpa [hstEq] using hph⟩
          | loadSlot t d acc sh e =>
            exact Or.inr ⟨.loadSlot t d acc sh e,
              Or.inr ⟨by simp [cfg', cur', LW, parametricCombineS4TwoFlagLaunchWith], trivial⟩,
              by simpa [hstEq] using hph⟩
          | storeOut t acc sh =>
            exact Or.inr ⟨.storeOut t acc sh,
              Or.inr ⟨by simp [cfg', cur', LW, parametricCombineS4TwoFlagLaunchWith], trivial⟩,
              by simpa [hstEq] using hph⟩
          | storeWH t d sh =>
            exact Or.inr ⟨.storeWH t d sh,
              Or.inr ⟨by simp [cfg', cur', LW, parametricCombineS4TwoFlagLaunchWith], trivial⟩, hph⟩
        · exact absurd (hpc.symm.trans atPC) (next_cursor_ne_ready _ _)
    · have hpcEq : cfg'.pc (redAgent s) = cfg.pc (redAgent s) :=
        Function.update_of_ne ha _ _
      simpa [RedPCInv, hstEq, hpcEq] using inv.red s

private theorem fireGroup_singleton_inv {l : Launch S4PC} {prog : Agent} {m final : Machine}
    {x : Emission} {vs : List (Option MemCell)}
    (hg : FireGroup l prog m [x] final vs) :
    ∃ mem pending v,
      Fire l m x mem pending v ∧
      final = ⟨mem, m.history ++ [.issued prog x], pending⟩ ∧
      vs = [v] := by
  cases hg with
  | cons _ _ _ hfire htail =>
    cases htail
    exact ⟨_, _, _, hfire, rfl, rfl⟩

/-- `step.fire` by `senderAgent s d` simulates stutter, `Step.write`, or `Step.publish`. -/
private theorem execInv_fire_sender {cfg : Config S4PC} {s d : Fin n} {h : Emission}
    {t : List Emission} {kcont : List (Option MemCell) → S4PC} {final : Machine}
    {values : List (Option MemCell)}
    (inv : ExecInv n T cap hcap R off back hr cp σ₀ cfg)
    (atPC : cfg.pc (senderAgent s d) = some (.waiting h t kcont))
    (hgroup : FireGroup (LW n T cap hcap R off hr cp) (senderAgent s d) cfg.toMachine (h :: t) final values) :
    let cfg' : Config S4PC := { final with
      pc := Function.update cfg.pc (senderAgent s d) (some (.ready (kcont values))) }
    (toProtocolState cap R cfg' = toProtocolState cap R cfg ∨
      Parametric.Step R cap hcap off (toProtocolState cap R cfg) (toProtocolState cap R cfg')) ∧
    ExecInv n T cap hcap R off back hr cp σ₀ cfg' := by
  rcases inv.sender s d with ⟨hnone, _⟩ | ⟨k, ph, hpc, hk, hph⟩
  · rw [atPC] at hnone; cases hnone
  · rcases hpc with hpc | ⟨hpc, hlt⟩
    · rw [atPC] at hpc; cases hpc
    · rw [atPC] at hpc
      unfold senderNext at hpc
      simp only [hlt, ↓reduceIte] at hpc
      cases ph with
      | waitRoom =>
        simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
        obtain ⟨rfl, rfl, rfl⟩ := hpc
        obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
        cases hfire with
        | wait _ _ _ _ _ old hread henab =>
          dsimp only at *
          have hold : old = readNatCell (cfg.mem.cell (channelHead s.val d.val)) := by
            obtain ⟨v0, hv0⟩ := inv.mem_head s d
            simp [Machine.count?, hv0] at hread
            rw [← hread, hv0]; rfl
          have hroom : k + 1 ≤ readNatCell (cfg.mem.cell (channelHead s.val d.val)) + cap := by
            simp only [Cmp.holds] at henab; omega
          let em : Emission := ⟨senderAgent s d,
            .wait (.word (channelHead s.val d.val)) .ge (k + 1 - cap) (.atomic .sys .acquire), .noValue⟩
          let cfg' : Config S4PC := {
            mem := cfg.mem, history := cfg.history ++ [.issued (senderAgent s d) em],
            pending := cfg.pending,
            pc := Function.update cfg.pc (senderAgent s d) (some (.ready (.sender k .loadX))) }
          have hstEq : toProtocolState cap R cfg' = toProtocolState cap R cfg := by
            apply toProtocolState_update_pc_eq
            · intro s' d' he; obtain ⟨rfl, rfl⟩ := senderAgent_inj he; simp [atPC, senderWrittenOfCursor]
            · intro _ _ he; exact absurd he (sender_ne_coord _ _ _ _)
            · intro _ _ he; exact absurd he (sender_ne_coord _ _ _ _)
            · intro _ he; exact absurd he (sender_ne_red _ _ _)
            · intro _ he; exact absurd he (sender_ne_red _ _ _)
            · intro _ _ he; exact absurd he (sender_ne_red _ _ _)
          change (toProtocolState cap R cfg' = toProtocolState cap R cfg ∨
            Parametric.Step R cap hcap off (toProtocolState cap R cfg) (toProtocolState cap R cfg')) ∧
            ExecInv n T cap hcap R off back hr cp σ₀ cfg'
          refine ⟨Or.inl hstEq, { inv with
            protoReach := hstEq ▸ inv.protoReach
            other_none := fun b hb => by
              have hne : b ≠ senderAgent s d := by intro e; subst e; simp at hb
              simpa [cfg', Function.update_of_ne hne] using inv.other_none b hb
            no_init := fun x hx b tr => by
              rcases List.mem_append.mp hx with hx | hx
              · exact inv.no_init x hx b tr
              · simp at hx; subst hx; simp [Occurrence.event?]
            sender := fun s' d' => ?_
            coord := fun s' d' => by
              simpa [CoordPCInv, cfg', Function.update_of_ne (sender_ne_coord s d s' d').symm] using
                inv.coord s' d'
            red := fun s' => by
              simpa [RedPCInv, cfg', hstEq, Function.update_of_ne (sender_ne_red s d s').symm] using
                inv.red s' }⟩
          · by_cases hsd : (s', d') = (s, d)
            · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd
              exact Or.inr ⟨k, .loadX, Or.inl (by simp [cfg']), hk, hlt,
                by rw [hstEq]; exact hph.1, by rw [hstEq]; exact hph.2, hroom⟩
            · have hne : senderAgent s' d' ≠ senderAgent s d :=
                fun e => hsd (by obtain ⟨rfl, rfl⟩ := senderAgent_inj e; rfl)
              simpa [SenderPCInv, cfg', hstEq, Function.update_of_ne hne] using inv.sender s' d'
      | loadX =>
        simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
        obtain ⟨rfl, rfl, rfl⟩ := hpc
        obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
        cases hfire with
        | load =>
          dsimp only at *
          let val := cfg.mem.cell (xAddr d.val (off d s + k))
          let em : Emission := ⟨senderAgent s d,
            .access .load (xAddr d.val (off d s + k)) .plain, .noValue⟩
          let cfg' : Config S4PC := {
            mem := cfg.mem, history := cfg.history ++ [.issued (senderAgent s d) em],
            pending := cfg.pending,
            pc := Function.update cfg.pc (senderAgent s d) (some (.ready (.sender k (.storeSlot val)))) }
          have hstEq : toProtocolState cap R cfg' = toProtocolState cap R cfg := by
            apply toProtocolState_update_pc_eq
            · intro s' d' he; obtain ⟨rfl, rfl⟩ := senderAgent_inj he; simp [atPC, senderWrittenOfCursor]
            · intro _ _ he; exact absurd he (sender_ne_coord _ _ _ _)
            · intro _ _ he; exact absurd he (sender_ne_coord _ _ _ _)
            · intro _ he; exact absurd he (sender_ne_red _ _ _)
            · intro _ he; exact absurd he (sender_ne_red _ _ _)
            · intro _ _ he; exact absurd he (sender_ne_red _ _ _)
          change (toProtocolState cap R cfg' = toProtocolState cap R cfg ∨
            Parametric.Step R cap hcap off (toProtocolState cap R cfg) (toProtocolState cap R cfg')) ∧
            ExecInv n T cap hcap R off back hr cp σ₀ cfg'
          refine ⟨Or.inl hstEq, { inv with
            protoReach := hstEq ▸ inv.protoReach
            other_none := fun b hb => by
              have hne : b ≠ senderAgent s d := by intro e; subst e; simp at hb
              simpa [cfg', Function.update_of_ne hne] using inv.other_none b hb
            no_init := fun x hx b tr => by
              rcases List.mem_append.mp hx with hx | hx
              · exact inv.no_init x hx b tr
              · simp at hx; subst hx; simp [Occurrence.event?]
            sender := fun s' d' => ?_
            coord := fun s' d' => by
              simpa [CoordPCInv, cfg', Function.update_of_ne (sender_ne_coord s d s' d').symm] using
                inv.coord s' d'
            red := fun s' => by
              simpa [RedPCInv, cfg', hstEq, Function.update_of_ne (sender_ne_red s d s').symm] using
                inv.red s' }⟩
          · by_cases hsd : (s', d') = (s, d)
            · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd
              exact Or.inr ⟨k, .storeSlot val, Or.inl (by simp [cfg']), hk, hlt,
                by rw [hstEq]; exact hph.2.1, by rw [hstEq]; exact hph.2.2.1, hph.2.2.2, inv.mem_x d'.val _⟩
            · have hne : senderAgent s' d' ≠ senderAgent s d :=
                fun e => hsd (by obtain ⟨rfl, rfl⟩ := senderAgent_inj e; rfl)
              simpa [SenderPCInv, cfg', hstEq, Function.update_of_ne hne] using inv.sender s' d'
      | storeSlot val =>
        simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
        obtain ⟨rfl, rfl, rfl⟩ := hpc
        obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
        cases hfire with
        | store =>
          dsimp only at *
          let pSlot := channelSlot cap s.val d.val (k % cap)
          let mem1 := cfg.mem.putCell pSlot val
          let em : Emission := ⟨senderAgent s d, .access .store pSlot .plain, .store val⟩
          let cfg' : Config S4PC := {
            mem := mem1, history := cfg.history ++ [.issued (senderAgent s d) em],
            pending := cfg.pending,
            pc := Function.update cfg.pc (senderAgent s d) (some (.ready (.sender k .pubTail))) }
          have hput_ne : ∀ q : Addr, q.region ≠ "channel_x_buffers" → mem1.cell q = cfg.mem.cell q :=
            fun q hq => putCell_ne_region cfg.mem val hq
          have hmH_le_stH := coord_memH_le_stH (cap := cap) (inv.coord s d)
          have hStep : Parametric.Step R cap hcap off (toProtocolState cap R cfg) (toProtocolState cap R cfg') := by
            have hwr : (toProtocolState cap R cfg).written (s, d) = k := hph.2.1
            have hpub : (toProtocolState cap R cfg).written (s, d) = (toProtocolState cap R cfg).tail (s, d) :=
              hph.2.1.trans hph.2.2.1.symm
            have hrm : (toProtocolState cap R cfg).written (s, d) + 1 ≤
                (toProtocolState cap R cfg).head (s, d) + cap := by
              rw [hwr]; have := hph.2.2.2.1; omega
            have hstep0 := Parametric.Step.write (R := R) (cap := cap) (hcap := hcap) (off := off)
              (toProtocolState cap R cfg) s d hpub (hwr ▸ hlt) hrm
            have heq : toProtocolState cap R cfg' =
                { toProtocolState cap R cfg with
                  ring := Function.update (toProtocolState cap R cfg).ring (s, d)
                    (Function.update ((toProtocolState cap R cfg).ring (s, d))
                      (slot cap hcap ((toProtocolState cap R cfg).written (s, d)))
                      ((toProtocolState cap R cfg).x d (off d s + (toProtocolState cap R cfg).written (s, d))))
                  written := Function.update (toProtocolState cap R cfg).written (s, d)
                    ((toProtocolState cap R cfg).written (s, d) + 1) } := by
              refine paramState_eq ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_
              all_goals dsimp only [toProtocolState]
              · funext s' t' d'; exact congrArg readIntCell (hput_ne _ (by simp [sendHeadAddr]))
              · funext d' i' _; exact congrArg readRealCell (hput_ne _ (by simp [xAddr]))
              · funext ⟨s', d'⟩ m' ⟨⟩
                by_cases hsd : (s', d') = (s, d)
                · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd
                  simp only [Function.update_self]
                  dsimp only [toProtocolState] at hwr
                  by_cases hm : m' = slot cap hcap (senderWrittenOfCursor (count R s' d') (cfg.pc (senderAgent s' d')))
                  · subst hm
                    simp only [Function.update_self, hwr, slot, cfg', mem1, pSlot, DistState.cell_putCell]
                    rw [hph.2.2.2.2, ← inv.mem_x d'.val (off d' s' + k)]
                  · rw [Function.update_of_ne hm]
                    have hne : channelSlot cap s'.val d'.val m'.val ≠ pSlot := by
                      intro he
                      obtain ⟨_, _, hmEq⟩ := channelSlot_inj m'.isLt (Nat.mod_lt k hcap) he
                      exact hm (Fin.ext (by simp [hwr, slot, hmEq]))
                    simp [cfg', mem1, DistState.cell_putCell_ne _ hne]
                · rw [Function.update_of_ne hsd]
                  have hne : channelSlot cap s'.val d'.val m'.val ≠ pSlot := by
                    intro he
                    obtain ⟨hsEq, hdEq, _⟩ := channelSlot_inj m'.isLt (Nat.mod_lt k hcap) he
                    exact hsd (Prod.ext (Fin.ext hsEq) (Fin.ext hdEq))
                  simp [cfg', mem1, DistState.cell_putCell_ne _ hne]
              · funext ⟨s', d'⟩
                by_cases hsd : (s', d') = (s, d)
                · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd
                  dsimp only [toProtocolState] at hwr
                  simp only [cfg', Function.update_self]
                  rw [hwr]
                  rfl
                · have hne : senderAgent s' d' ≠ senderAgent s d :=
                    fun e => hsd (by obtain ⟨rfl, rfl⟩ := senderAgent_inj e; rfl)
                  simp [cfg', Function.update_of_ne hne, Function.update_of_ne hsd]
              · funext ⟨s', d'⟩; exact congrArg readNatCell (hput_ne _ (by simp [channelTail]))
              · funext ⟨s', d'⟩
                simp only [cfg', Function.update_of_ne (sender_ne_coord s d s' d').symm]
                exact coordSharedTailOfCursor_mem_eq (hput_ne _ (by simp [sharedTail]))
              · funext ⟨s', d'⟩
                simp only [cfg', Function.update_of_ne (sender_ne_red s d s').symm]
                exact redWarpHeadOfCursor_mem_eq (hput_ne _ (by simp [warpHead]))
              · funext ⟨s', d'⟩
                simp only [cfg', Function.update_of_ne (sender_ne_coord s d s' d').symm]
                exact coordHeadOfCursor_mem_eq (hput_ne _ (by simp [channelHead]))
              · funext s'; simp [cfg', Function.update_of_ne (sender_ne_red s d s').symm]
              · funext s'; simp [cfg', Function.update_of_ne (sender_ne_red s d s').symm]
              · funext s' t' _; exact congrArg readRealCell (hput_ne _ (by simp [recvOut]))
            exact heq ▸ hstep0
          have htailEq : ∀ c, (toProtocolState cap R cfg').tail c = (toProtocolState cap R cfg).tail c :=
            fun c => by simp [toProtocolState, cfg', hput_ne (channelTail c.1.val c.2.val) (by simp [channelTail])]
          have hwhEq : ∀ c, (toProtocolState cap R cfg').warpHead c = (toProtocolState cap R cfg).warpHead c :=
            fun ⟨s', d'⟩ => by
              simp only [toProtocolState, cfg', Function.update_of_ne (sender_ne_red s d s').symm]
              exact redWarpHeadOfCursor_mem_eq (hput_ne _ (by simp [warpHead]))
          change (toProtocolState cap R cfg' = toProtocolState cap R cfg ∨
            Parametric.Step R cap hcap off (toProtocolState cap R cfg) (toProtocolState cap R cfg')) ∧
            ExecInv n T cap hcap R off back hr cp σ₀ cfg'
          refine ⟨Or.inr hStep, { inv with
            protoReach := inv.protoReach.tail hStep
            other_none := fun b hb => by
              have hne : b ≠ senderAgent s d := by intro e; subst e; simp at hb
              simpa [cfg', Function.update_of_ne hne] using inv.other_none b hb
            no_init := fun x hx b tr => by
              rcases List.mem_append.mp hx with hx | hx
              · exact inv.no_init x hx b tr
              · simp at hx; subst hx; simp [Occurrence.event?]
            mem_x := fun d' i => by rw [hput_ne _ (by simp [xAddr])]; exact inv.mem_x d' i
            mem_sh := fun s' t' d' => by rw [hput_ne _ (by simp [sendHeadAddr])]; exact inv.mem_sh s' t' d'
            mem_tail := fun s' d' => by rw [hput_ne _ (by simp [channelTail])]; exact inv.mem_tail s' d'
            mem_head := fun s' d' => by rw [hput_ne _ (by simp [channelHead])]; exact inv.mem_head s' d'
            mem_st := fun s' d' => by rw [hput_ne _ (by simp [sharedTail])]; exact inv.mem_st s' d'
            mem_wh := fun s' d' => by rw [hput_ne _ (by simp [warpHead])]; exact inv.mem_wh s' d'
            sender := fun s' d' => ?_
            coord := fun s' d' => by
              simpa [CoordPCInv, cfg', Function.update_of_ne (sender_ne_coord s d s' d').symm,
                hput_ne (sharedTail s'.val d'.val) (by simp [sharedTail]), hput_ne (channelHead s'.val d'.val) (by simp [channelHead])] using inv.coord s' d'
            red := fun s' => by
              simpa [RedPCInv, cfg', Function.update_of_ne (sender_ne_red s d s').symm, hwhEq,
                (fun d' : Fin n => hput_ne (warpHead s'.val d'.val) (by simp [warpHead])), (fun d' : Fin n => hput_ne (sharedTail s'.val d'.val) (by simp [sharedTail]))] using inv.red s' }⟩
          · by_cases hsd : (s', d') = (s, d)
            · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd
              exact Or.inr ⟨k, .pubTail, Or.inl (by simp [cfg']), hk, hlt,
                by simp [toProtocolState, cfg', senderWrittenOfCursor], by rw [htailEq]; exact hph.2.2.1⟩
            · have hne : senderAgent s' d' ≠ senderAgent s d :=
                fun e => hsd (by obtain ⟨rfl, rfl⟩ := senderAgent_inj e; rfl)
              have hwrEq : (toProtocolState cap R cfg').written (s', d') =
                  (toProtocolState cap R cfg).written (s', d') := by
                simp [toProtocolState, cfg', Function.update_of_ne hne]
              simpa [SenderPCInv, cfg', Function.update_of_ne hne, hwrEq, htailEq,
                hput_ne (channelHead s'.val d'.val) (by simp [channelHead])] using inv.sender s' d'
      | pubTail =>
        simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
        obtain ⟨rfl, rfl, rfl⟩ := hpc
        obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
        cases hfire with
        | store =>
          dsimp only at *
          let pTail := channelTail s.val d.val
          let mem1 := cfg.mem.putCell pTail (.of .nat (k + 1))
          let em : Emission := ⟨senderAgent s d, .access .store pTail (.atomic .sys .release),
            .store (.of .nat (k + 1))⟩
          let cfg' : Config S4PC := {
            mem := mem1, history := cfg.history ++ [.issued (senderAgent s d) em],
            pending := cfg.pending,
            pc := Function.update cfg.pc (senderAgent s d) (some (.ready (.sender (k + 1) .waitRoom))) }
          have hput_ne : ∀ q : Addr, q.region ≠ "channel_tail_idx" → mem1.cell q = cfg.mem.cell q :=
            fun q hq => putCell_ne_region cfg.mem (.of .nat (k + 1)) hq
          have hStep : Parametric.Step R cap hcap off (toProtocolState cap R cfg) (toProtocolState cap R cfg') := by
            have hpend : (toProtocolState cap R cfg).written (s, d) =
                (toProtocolState cap R cfg).tail (s, d) + 1 := by rw [hph.2.1, hph.2.2]
            have hstep0 := Parametric.Step.publish (R := R) (cap := cap) (hcap := hcap) (off := off)
              (toProtocolState cap R cfg) s d hpend
            have heq : toProtocolState cap R cfg' =
                { toProtocolState cap R cfg with
                  tail := Function.update (toProtocolState cap R cfg).tail (s, d)
                    ((toProtocolState cap R cfg).written (s, d)) } := by
              refine paramState_eq ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_
              all_goals dsimp only [toProtocolState]
              · funext s' t' d'; exact congrArg readIntCell (hput_ne _ (by simp [sendHeadAddr]))
              · funext d' i' _; exact congrArg readRealCell (hput_ne _ (by simp [xAddr]))
              · funext ⟨s', d'⟩ m' _; exact congrArg readRealCell (hput_ne _ (by simp [channelSlot]))
              · funext ⟨s', d'⟩
                by_cases hsd : (s', d') = (s, d)
                · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd; simp [cfg', senderWrittenOfCursor, atPC]
                · have hne : senderAgent s' d' ≠ senderAgent s d :=
                    fun e => hsd (by obtain ⟨rfl, rfl⟩ := senderAgent_inj e; rfl)
                  simp [cfg', Function.update_of_ne hne]
              · funext ⟨s', d'⟩
                by_cases hsd : (s', d') = (s, d)
                · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd
                  have hwr' : senderWrittenOfCursor (count R s' d') (cfg.pc (senderAgent s' d')) = k + 1 := hph.2.1
                  simp [cfg', mem1, pTail, hwr']
                · have hne : channelTail s'.val d'.val ≠ pTail := by
                    intro he; simp only [channelTail, pTail, Addr.mk.injEq, Space.global.injEq] at he
                    exact hsd (Prod.ext (Fin.ext he.1) (Fin.ext he.2.2))
                  simp [cfg', mem1, DistState.cell_putCell_ne _ hne, Function.update_of_ne hsd]
              · funext ⟨s', d'⟩
                simp only [cfg', Function.update_of_ne (sender_ne_coord s d s' d').symm]
                exact coordSharedTailOfCursor_mem_eq (hput_ne _ (by simp [sharedTail]))
              · funext ⟨s', d'⟩
                simp only [cfg', Function.update_of_ne (sender_ne_red s d s').symm]
                exact redWarpHeadOfCursor_mem_eq (hput_ne _ (by simp [warpHead]))
              · funext ⟨s', d'⟩
                simp only [cfg', Function.update_of_ne (sender_ne_coord s d s' d').symm]
                exact coordHeadOfCursor_mem_eq (hput_ne _ (by simp [channelHead]))
              · funext s'; simp [cfg', Function.update_of_ne (sender_ne_red s d s').symm]
              · funext s'; simp [cfg', Function.update_of_ne (sender_ne_red s d s').symm]
              · funext s' t' _; exact congrArg readRealCell (hput_ne _ (by simp [recvOut]))
            exact heq ▸ hstep0
          have hwhEq : ∀ c, (toProtocolState cap R cfg').warpHead c = (toProtocolState cap R cfg).warpHead c :=
            fun ⟨s', d'⟩ => by
              simp only [toProtocolState, cfg', Function.update_of_ne (sender_ne_red s d s').symm]
              exact redWarpHeadOfCursor_mem_eq (hput_ne _ (by simp [warpHead]))
          change (toProtocolState cap R cfg' = toProtocolState cap R cfg ∨
            Parametric.Step R cap hcap off (toProtocolState cap R cfg) (toProtocolState cap R cfg')) ∧
            ExecInv n T cap hcap R off back hr cp σ₀ cfg'
          refine ⟨Or.inr hStep, { inv with
            protoReach := inv.protoReach.tail hStep
            other_none := fun b hb => by
              have hne : b ≠ senderAgent s d := by intro e; subst e; simp at hb
              simpa [cfg', Function.update_of_ne hne] using inv.other_none b hb
            no_init := fun x hx b tr => by
              rcases List.mem_append.mp hx with hx | hx
              · exact inv.no_init x hx b tr
              · simp at hx; subst hx; simp [Occurrence.event?]
            mem_x := fun d' i => by rw [hput_ne _ (by simp [xAddr])]; exact inv.mem_x d' i
            mem_sh := fun s' t' d' => by rw [hput_ne _ (by simp [sendHeadAddr])]; exact inv.mem_sh s' t' d'
            mem_tail := fun s' d' => by
              by_cases hsd : (s', d') = (s, d)
              · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd; exact ⟨k + 1, by simp [cfg', mem1, pTail]⟩
              · have hne : channelTail s'.val d'.val ≠ pTail := by
                  intro he; simp only [channelTail, pTail, Addr.mk.injEq, Space.global.injEq] at he
                  exact hsd (Prod.ext (Fin.ext he.1) (Fin.ext he.2.2))
                rw [show cfg'.mem.cell (channelTail s'.val d'.val) = cfg.mem.cell (channelTail s'.val d'.val) from
                  DistState.cell_putCell_ne _ hne _]
                exact inv.mem_tail s' d'
            mem_head := fun s' d' => by rw [hput_ne _ (by simp [channelHead])]; exact inv.mem_head s' d'
            mem_st := fun s' d' => by rw [hput_ne _ (by simp [sharedTail])]; exact inv.mem_st s' d'
            mem_wh := fun s' d' => by rw [hput_ne _ (by simp [warpHead])]; exact inv.mem_wh s' d'
            sender := fun s' d' => ?_
            coord := fun s' d' => by
              simpa [CoordPCInv, cfg', Function.update_of_ne (sender_ne_coord s d s' d').symm,
                hput_ne (sharedTail s'.val d'.val) (by simp [sharedTail]), hput_ne (channelHead s'.val d'.val) (by simp [channelHead])] using inv.coord s' d'
            red := fun s' => by
              simpa [RedPCInv, cfg', Function.update_of_ne (sender_ne_red s d s').symm, hwhEq,
                (fun d' : Fin n => hput_ne (warpHead s'.val d'.val) (by simp [warpHead])), (fun d' : Fin n => hput_ne (sharedTail s'.val d'.val) (by simp [sharedTail]))] using inv.red s' }⟩
          · by_cases hsd : (s', d') = (s, d)
            · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd
              exact Or.inr ⟨k + 1, .waitRoom, Or.inl (by simp [cfg']), hlt,
                by simp [toProtocolState, cfg', senderWrittenOfCursor],
                by simp [toProtocolState, cfg', mem1, pTail]⟩
            · have hne : senderAgent s' d' ≠ senderAgent s d :=
                fun e => hsd (by obtain ⟨rfl, rfl⟩ := senderAgent_inj e; rfl)
              have hneT : channelTail s'.val d'.val ≠ pTail := by
                intro he; simp only [channelTail, pTail, Addr.mk.injEq, Space.global.injEq] at he
                exact hsd (Prod.ext (Fin.ext he.1) (Fin.ext he.2.2))
              have hwrEq : (toProtocolState cap R cfg').written (s', d') =
                  (toProtocolState cap R cfg).written (s', d') := by
                simp [toProtocolState, cfg', Function.update_of_ne hne]
              have htEq : (toProtocolState cap R cfg').tail (s', d') =
                  (toProtocolState cap R cfg).tail (s', d') := by
                simp [toProtocolState, cfg', mem1, DistState.cell_putCell_ne _ hneT]
              simpa [SenderPCInv, cfg', Function.update_of_ne hne, hwrEq, htEq,
                hput_ne (channelHead s'.val d'.val) (by simp [channelHead])] using inv.sender s' d'

/-- `step.fire` by `coordAgent s d` simulates stutter, `Step.relayTail`, or `Step.relayHead`. -/
private theorem execInv_fire_coord (hAN : AfterNotifyS4 n T R σ₀)
    (hRL : RowLayoutS4 n T R off back σ₀) (hST : StartS4 n σ₀)
    {cfg : Config S4PC} {s d : Fin n} {h : Emission} {t : List Emission}
    {kcont : List (Option MemCell) → S4PC} {final : Machine} {values : List (Option MemCell)}
    (inv : ExecInv n T cap hcap R off back hr cp σ₀ cfg)
    (atPC : cfg.pc (coordAgent s d) = some (.waiting h t kcont))
    (hgroup : FireGroup (LW n T cap hcap R off hr cp) (coordAgent s d) cfg.toMachine (h :: t) final values) :
    let cfg' : Config S4PC := { final with
      pc := Function.update cfg.pc (coordAgent s d) (some (.ready (kcont values))) }
    (toProtocolState cap R cfg' = toProtocolState cap R cfg ∨
      Parametric.Step R cap hcap off (toProtocolState cap R cfg) (toProtocolState cap R cfg')) ∧
    ExecInv n T cap hcap R off back hr cp σ₀ cfg' := by
  have hpi := execInv_paramInv hAN hRL hST inv
  rcases inv.coord s d with ⟨hnone, _⟩ | ⟨ph, hpc, hph⟩
  · rw [atPC] at hnone; cases hnone
  · rcases hpc with hpc | ⟨hpc, hlt⟩
    · rw [atPC] at hpc; cases hpc
    · rw [atPC] at hpc
      unfold coordNextWithCta at hpc
      cases ph with
      | waitTail cur =>
        simp only [hlt, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
        obtain ⟨rfl, rfl, rfl⟩ := hpc
        obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
        cases hfire with
        | wait _ _ _ _ _ old hread henab =>
          dsimp only at *
          have hold : old = (toProtocolState cap R cfg).tail (s, d) := by
            obtain ⟨v0, hv0⟩ := inv.mem_tail s d
            simp [Machine.count?, hv0] at hread
            simp [toProtocolState, hv0, ← hread]
          have hcurLtOld : cur < old := by simp only [Cmp.holds] at henab; omega
          have holdLeC : old ≤ count R s d := by
            have h1 := hpi.tail (s, d); have h2 := hpi.bound s d; omega
          let em : Emission := ⟨coordAgent s d,
            .wait (.word (channelTail s.val d.val)) .ge (cur + 1) (.atomic .sys .acquire), .noValue⟩
          let cfg' : Config S4PC := {
            mem := cfg.mem, history := cfg.history ++ [.issued (coordAgent s d) em],
            pending := cfg.pending,
            pc := Function.update cfg.pc (coordAgent s d) (some (.ready (.coord (.pubShared cur old)))) }
          have hStep : Parametric.Step R cap hcap off (toProtocolState cap R cfg) (toProtocolState cap R cfg') := by
            have hstep0 := Parametric.Step.relayTail (R := R) (cap := cap) (hcap := hcap) (off := off)
              (toProtocolState cap R cfg) s d
            have heq : toProtocolState cap R cfg' =
                { toProtocolState cap R cfg with
                  sharedTail := Function.update (toProtocolState cap R cfg).sharedTail (s, d)
                    ((toProtocolState cap R cfg).tail (s, d)) } := by
              refine paramState_eq rfl rfl rfl ?_ rfl ?_ ?_ ?_ ?_ ?_ rfl
              all_goals dsimp only [toProtocolState]
              · funext ⟨s', d'⟩; simp [cfg', Function.update_of_ne (sender_ne_coord s' d' s d)]
              · funext ⟨s', d'⟩
                by_cases hsd : (s', d') = (s, d)
                · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd
                  simp [cfg', coordSharedTailOfCursor, hold, toProtocolState]
                · have hne : coordAgent s' d' ≠ coordAgent s d :=
                    fun e => hsd (by obtain ⟨rfl, rfl⟩ := coordAgent_inj e; rfl)
                  simp [cfg', Function.update_of_ne hne, Function.update_of_ne hsd]
              · funext ⟨s', d'⟩; simp [cfg', Function.update_of_ne (coord_ne_red s d s').symm]
              · funext ⟨s', d'⟩
                by_cases hsd : (s', d') = (s, d)
                · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd
                  simp [cfg', coordHeadOfCursor, atPC, channelHead, channelTail]
                · have hne : coordAgent s' d' ≠ coordAgent s d :=
                    fun e => hsd (by obtain ⟨rfl, rfl⟩ := coordAgent_inj e; rfl)
                  simp [cfg', Function.update_of_ne hne]
              · funext s'; simp [cfg', Function.update_of_ne (coord_ne_red s d s').symm]
              · funext s'; simp [cfg', Function.update_of_ne (coord_ne_red s d s').symm]
            exact heq ▸ hstep0
          have hwrEq : ∀ c, (toProtocolState cap R cfg').written c = (toProtocolState cap R cfg).written c :=
            fun ⟨s', d'⟩ => by simp [toProtocolState, cfg', Function.update_of_ne (sender_ne_coord s' d' s d)]
          have hwhEq : ∀ c, (toProtocolState cap R cfg').warpHead c = (toProtocolState cap R cfg).warpHead c :=
            fun ⟨s', d'⟩ => by simp [toProtocolState, cfg', Function.update_of_ne (coord_ne_red s d s').symm]
          change (toProtocolState cap R cfg' = toProtocolState cap R cfg ∨
            Parametric.Step R cap hcap off (toProtocolState cap R cfg) (toProtocolState cap R cfg')) ∧
            ExecInv n T cap hcap R off back hr cp σ₀ cfg'
          refine ⟨Or.inr hStep, { inv with
            protoReach := inv.protoReach.tail hStep
            other_none := fun b hb => by
              have hne : b ≠ coordAgent s d := by intro e; subst e; simp at hb
              simpa [cfg', Function.update_of_ne hne] using inv.other_none b hb
            no_init := fun x hx b tr => by
              rcases List.mem_append.mp hx with hx | hx
              · exact inv.no_init x hx b tr
              · simp at hx; subst hx; simp [Occurrence.event?]
            sender := fun s' d' => by
              simpa [SenderPCInv, cfg', Function.update_of_ne (sender_ne_coord s' d' s d), hwrEq] using
                inv.sender s' d'
            coord := fun s' d' => ?_
            red := fun s' => by
              simpa [RedPCInv, cfg', Function.update_of_ne (coord_ne_red s d s').symm, hwhEq] using
                inv.red s' }⟩
          · by_cases hsd : (s', d') = (s, d)
            · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd
              exact Or.inr ⟨.pubShared cur old, Or.inl (by simp [cfg']),
                hcurLtOld, holdLeC, hph.2.1, hph.2.2.1 hlt⟩
            · have hne : coordAgent s' d' ≠ coordAgent s d :=
                fun e => hsd (by obtain ⟨rfl, rfl⟩ := coordAgent_inj e; rfl)
              simpa [CoordPCInv, cfg', Function.update_of_ne hne] using inv.coord s' d'
      | pubShared cur newTail =>
        simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
        obtain ⟨rfl, rfl, rfl⟩ := hpc
        obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
        cases hfire with
        | store =>
          dsimp only at *
          let pST := sharedTail s.val d.val
          let mem1 := cfg.mem.putCell pST (.of .nat newTail)
          let nextPC : S4PC :=
            if newTail < count R s d then .coord (.waitWarpHead newTail) else .coord (.waitTail newTail)
          let em : Emission := ⟨coordAgent s d,
            .access .store pST (.atomic .cta .release), .store (.of .nat newTail)⟩
          let cfg' : Config S4PC := {
            mem := mem1, history := cfg.history ++ [.issued (coordAgent s d) em],
            pending := cfg.pending,
            pc := Function.update cfg.pc (coordAgent s d) (some (.ready nextPC)) }
          have hput_ne : ∀ q : Addr, q.region ≠ "shared_channel_tail_idx" → mem1.cell q = cfg.mem.cell q :=
            fun q hq => putCell_ne_region cfg.mem (.of .nat newTail) hq
          have hstEq : toProtocolState cap R cfg' = toProtocolState cap R cfg := by
            refine paramState_eq ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_
            all_goals dsimp only [toProtocolState]
            · funext s' t' d'; exact congrArg readIntCell (hput_ne _ (by simp [sendHeadAddr]))
            · funext d' i' _; exact congrArg readRealCell (hput_ne _ (by simp [xAddr]))
            · funext ⟨s', d'⟩ m' _; exact congrArg readRealCell (hput_ne _ (by simp [channelSlot]))
            · funext ⟨s', d'⟩; simp [cfg', Function.update_of_ne (sender_ne_coord s' d' s d)]
            · funext ⟨s', d'⟩; exact congrArg readNatCell (hput_ne _ (by simp [channelTail]))
            · funext ⟨s', d'⟩
              by_cases hsd : (s', d') = (s, d)
              · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd
                simp only [cfg', Function.update_self, atPC, nextPC]
                split_ifs <;> simp [coordSharedTailOfCursor, mem1, pST]
              · have hne : coordAgent s' d' ≠ coordAgent s d :=
                  fun e => hsd (by obtain ⟨rfl, rfl⟩ := coordAgent_inj e; rfl)
                have hneP : sharedTail s'.val d'.val ≠ pST := by
                  intro he; simp only [sharedTail, pST, recvCta, Addr.mk.injEq, Space.shared.injEq,
                    Cta.mk.injEq] at he
                  exact hsd (Prod.ext (Fin.ext he.1.1) (Fin.ext he.2.2))
                simp only [cfg', Function.update_of_ne hne]
                exact coordSharedTailOfCursor_mem_eq (DistState.cell_putCell_ne _ hneP _)
            · funext ⟨s', d'⟩
              simp only [cfg', Function.update_of_ne (coord_ne_red s d s').symm]
              exact redWarpHeadOfCursor_mem_eq (hput_ne _ (by simp [warpHead]))
            · funext ⟨s', d'⟩
              by_cases hsd : (s', d') = (s, d)
              · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd
                simp only [cfg', Function.update_self, atPC, nextPC]
                have hc := hput_ne (channelHead s'.val d'.val) (by simp [channelHead])
                split_ifs <;> (simp only [coordHeadOfCursor, hc]; simp [channelHead, sharedTail])
              · have hne : coordAgent s' d' ≠ coordAgent s d :=
                  fun e => hsd (by obtain ⟨rfl, rfl⟩ := coordAgent_inj e; rfl)
                simp only [cfg', Function.update_of_ne hne]
                exact coordHeadOfCursor_mem_eq (hput_ne _ (by simp [channelHead]))
            · funext s'; simp [cfg', Function.update_of_ne (coord_ne_red s d s').symm]
            · funext s'; simp [cfg', Function.update_of_ne (coord_ne_red s d s').symm]
            · funext s' t' _; exact congrArg readRealCell (hput_ne _ (by simp [recvOut]))
          have hstMono : ∀ s' d' : Fin n,
              readNatCell (cfg.mem.cell (sharedTail s'.val d'.val)) ≤
              readNatCell (mem1.cell (sharedTail s'.val d'.val)) := by
            intro s' d'
            by_cases hsd : (s', d') = (s, d)
            · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd
              simp only [mem1, pST, DistState.cell_putCell, readNatCell_nat]; omega
            · have hneP : sharedTail s'.val d'.val ≠ pST := by
                intro he; simp only [sharedTail, pST, recvCta, Addr.mk.injEq, Space.shared.injEq,
                  Cta.mk.injEq] at he
                exact hsd (Prod.ext (Fin.ext he.1.1) (Fin.ext he.2.2))
              rw [DistState.cell_putCell_ne _ hneP]
          change (toProtocolState cap R cfg' = toProtocolState cap R cfg ∨
            Parametric.Step R cap hcap off (toProtocolState cap R cfg) (toProtocolState cap R cfg')) ∧
            ExecInv n T cap hcap R off back hr cp σ₀ cfg'
          refine ⟨Or.inl hstEq, { inv with
            protoReach := hstEq ▸ inv.protoReach
            other_none := fun b hb => by
              have hne : b ≠ coordAgent s d := by intro e; subst e; simp at hb
              simpa [cfg', Function.update_of_ne hne] using inv.other_none b hb
            no_init := fun x hx b tr => by
              rcases List.mem_append.mp hx with hx | hx
              · exact inv.no_init x hx b tr
              · simp at hx; subst hx; simp [Occurrence.event?]
            mem_x := fun d' i => by rw [hput_ne _ (by simp [xAddr])]; exact inv.mem_x d' i
            mem_sh := fun s' t' d' => by rw [hput_ne _ (by simp [sendHeadAddr])]; exact inv.mem_sh s' t' d'
            mem_tail := fun s' d' => by rw [hput_ne _ (by simp [channelTail])]; exact inv.mem_tail s' d'
            mem_head := fun s' d' => by rw [hput_ne _ (by simp [channelHead])]; exact inv.mem_head s' d'
            mem_st := fun s' d' => by
              by_cases hsd : (s', d') = (s, d)
              · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd; exact ⟨newTail, by simp [cfg', mem1, pST]⟩
              · have hneP : sharedTail s'.val d'.val ≠ pST := by
                  intro he; simp only [sharedTail, pST, recvCta, Addr.mk.injEq, Space.shared.injEq,
                    Cta.mk.injEq] at he
                  exact hsd (Prod.ext (Fin.ext he.1.1) (Fin.ext he.2.2))
                rw [show cfg'.mem.cell (sharedTail s'.val d'.val) = cfg.mem.cell (sharedTail s'.val d'.val) from
                  DistState.cell_putCell_ne _ hneP _]
                exact inv.mem_st s' d'
            mem_wh := fun s' d' => by rw [hput_ne _ (by simp [warpHead])]; exact inv.mem_wh s' d'
            sender := fun s' d' => by
              simpa [SenderPCInv, cfg', Function.update_of_ne (sender_ne_coord s' d' s d), hstEq,
                hput_ne (channelHead s'.val d'.val) (by simp [channelHead])] using inv.sender s' d'
            coord := fun s' d' => ?_
            red := fun s' => ?_ }⟩
          · by_cases hsd : (s', d') = (s, d)
            · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd
              by_cases hltC : newTail < count R s' d'
              · refine Or.inr ⟨.waitWarpHead newTail,
                  Or.inl (by simp [cfg', nextPC, hltC]),
                  by omega, hltC, by simp [cfg', mem1, pST], ?_⟩
                rw [show cfg'.mem.cell (channelHead s'.val d'.val) = cfg.mem.cell (channelHead s'.val d'.val) from
                  hput_ne _ (by simp [channelHead])]; omega
              · refine Or.inr ⟨.waitTail newTail,
                  Or.inl (by simp [cfg', nextPC, hltC]),
                  hph.2.1, by simp [cfg', mem1, pST], fun hc => absurd hc hltC, ?_⟩
                rw [show cfg'.mem.cell (channelHead s'.val d'.val) = cfg.mem.cell (channelHead s'.val d'.val) from
                  hput_ne _ (by simp [channelHead])]; omega
            · have hne : coordAgent s' d' ≠ coordAgent s d :=
                fun e => hsd (by obtain ⟨rfl, rfl⟩ := coordAgent_inj e; rfl)
              have hneP : sharedTail s'.val d'.val ≠ pST := by
                intro he; simp only [sharedTail, pST, recvCta, Addr.mk.injEq, Space.shared.injEq,
                  Cta.mk.injEq] at he
                exact hsd (Prod.ext (Fin.ext he.1.1) (Fin.ext he.2.2))
              simpa [CoordPCInv, cfg', mem1, Function.update_of_ne hne,
                DistState.cell_putCell_ne cfg.mem hneP (.of .nat newTail), hput_ne (channelHead s'.val d'.val) (by simp [channelHead])] using inv.coord s' d'
          · have hne : redAgent s' ≠ coordAgent s d := (coord_ne_red _ _ _).symm
            have hwhC : ∀ d' : Fin n, cfg'.mem.cell (warpHead s'.val d'.val) =
                cfg.mem.cell (warpHead s'.val d'.val) := fun d' => hput_ne _ (by simp [warpHead])
            rcases inv.red s' with ⟨hnone, hw⟩ | ⟨ph', hpc', hph'⟩
            · exact Or.inl ⟨by simpa [cfg', Function.update_of_ne hne] using hnone,
                fun d' => by rw [hstEq, hwhC]; exact hw d'⟩
            · refine Or.inr ⟨ph', by simpa [cfg', Function.update_of_ne hne] using hpc', ?_⟩
              cases ph' with
              | loadSH t' d' acc' sh' =>
                refine ⟨hph'.1, hph'.2.1, fun d'' => by rw [hstEq, hwhC]; exact hph'.2.2.1 d'',
                  fun ht => ?_⟩
                obtain ⟨hd', hsh', hst', hacc'⟩ := hph'.2.2.2 ht
                exact ⟨hd', hsh', fun d'' h1 h2 => lt_of_lt_of_le (hst' d'' h1 h2) (hstMono s' d''), hacc'⟩
              | waitST t' d' acc' sh' e' =>
                obtain ⟨hw', ht, hd', he', hnn', hsh', hst', hacc'⟩ := hph'
                exact ⟨fun d'' => by rw [hstEq, hwhC]; exact hw' d'', ht, hd', he', hnn', hsh',
                  fun d'' h1 h2 => lt_of_lt_of_le (hst' d'' h1 h2) (hstMono s' d''), hacc'⟩
              | loadSlot t' d' acc' sh' e' =>
                obtain ⟨hw', ht, hd', he', hnn', hsh', hst', hacc'⟩ := hph'
                exact ⟨fun d'' => by rw [hstEq, hwhC]; exact hw' d'', ht, hd', he', hnn', hsh',
                  fun d'' h1 h2 => lt_of_lt_of_le (hst' d'' h1 h2) (hstMono s' d''), hacc'⟩
              | storeOut t' acc' sh' =>
                exact ⟨fun d'' => by rw [hstEq, hwhC]; exact hph'.1 d'', hph'.2⟩
              | storeWH t' d' sh' =>
                obtain ⟨ht, hd', hsh', hlt', hge'⟩ := hph'
                exact ⟨ht, hd', hsh', fun d'' h1 => by rw [hwhC]; exact hlt' d'' h1,
                  fun d'' h1 => by rw [hwhC]; exact hge' d'' h1⟩
      | waitWarpHead newTail =>
        simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
        obtain ⟨rfl, rfl, rfl⟩ := hpc
        obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
        cases hfire with
        | wait _ _ _ _ _ old hread henab =>
          dsimp only at *
          have hold : old = readNatCell (cfg.mem.cell (warpHead s.val d.val)) := by
            obtain ⟨v0, hv0⟩ := inv.mem_wh s d
            simp [Machine.count?, hv0] at hread
            rw [← hread, hv0]; rfl
          have hstST : (toProtocolState cap R cfg).sharedTail (s, d) = newTail := by
            simp only [toProtocolState, atPC, coordSharedTailOfCursor]
            exact hph.2.2.1
          have hposLe : pos R s d ((toProtocolState cap R cfg).tok s) ≤ newTail := by
            have := hpi.consumed s d; omega
          have hposLtC : pos R s d ((toProtocolState cap R cfg).tok s) < count R s d := by omega
          have holdLePos : old ≤ pos R s d ((toProtocolState cap R cfg).tok s) := by
            rw [hold]; exact red_memWH_le_pos hAN hRL hST inv hposLtC
          have hposEq : pos R s d ((toProtocolState cap R cfg).tok s) = newTail := by
            simp only [Cmp.holds] at henab; omega
          have hstWH_eq : (toProtocolState cap R cfg).warpHead (s, d) = newTail := by
            rcases hpi.warp s d with h1 | h2
            · omega
            · omega
          have hstH_lt : (toProtocolState cap R cfg).head (s, d) < newTail := by
            simp [toProtocolState, atPC, coordHeadOfCursor, channelHead, warpHead]; exact hph.2.2.2
          let em : Emission := ⟨coordAgent s d,
            .wait (.word (warpHead s.val d.val)) .ge newTail
              (if cp then .plain else .atomic .cta .acquire), .noValue⟩
          let cfg' : Config S4PC := {
            mem := cfg.mem, history := cfg.history ++ [.issued (coordAgent s d) em],
            pending := cfg.pending,
            pc := Function.update cfg.pc (coordAgent s d) (some (.ready (.coord (.pubHead newTail)))) }
          have hStep : Parametric.Step R cap hcap off (toProtocolState cap R cfg) (toProtocolState cap R cfg') := by
            have hstep0 := Parametric.Step.relayHead (R := R) (cap := cap) (hcap := hcap) (off := off)
              (toProtocolState cap R cfg) s d
            have hmax : max ((toProtocolState cap R cfg).head (s, d))
                ((toProtocolState cap R cfg).warpHead (s, d)) = newTail := by
              rw [hstWH_eq]; omega
            have heq : toProtocolState cap R cfg' =
                { toProtocolState cap R cfg with
                  head := Function.update (toProtocolState cap R cfg).head (s, d)
                    (max ((toProtocolState cap R cfg).head (s, d))
                         ((toProtocolState cap R cfg).warpHead (s, d))) } := by
              refine paramState_eq rfl rfl rfl ?_ rfl ?_ ?_ ?_ ?_ ?_ rfl
              all_goals dsimp only [toProtocolState]
              · funext ⟨s', d'⟩; simp [cfg', Function.update_of_ne (sender_ne_coord s' d' s d)]
              · funext ⟨s', d'⟩
                by_cases hsd : (s', d') = (s, d)
                · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd
                  simp [cfg', coordSharedTailOfCursor, atPC, sharedTail, warpHead]
                · have hne : coordAgent s' d' ≠ coordAgent s d :=
                    fun e => hsd (by obtain ⟨rfl, rfl⟩ := coordAgent_inj e; rfl)
                  simp [cfg', Function.update_of_ne hne]
              · funext ⟨s', d'⟩; simp [cfg', Function.update_of_ne (coord_ne_red s d s').symm]
              · funext ⟨s', d'⟩
                by_cases hsd : (s', d') = (s, d)
                · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd
                  dsimp only [toProtocolState] at hmax
                  simp only [cfg', Function.update_self, coordHeadOfCursor]
                  exact hmax.symm
                · have hne : coordAgent s' d' ≠ coordAgent s d :=
                    fun e => hsd (by obtain ⟨rfl, rfl⟩ := coordAgent_inj e; rfl)
                  simp [cfg', Function.update_of_ne hne, Function.update_of_ne hsd]
              · funext s'; simp [cfg', Function.update_of_ne (coord_ne_red s d s').symm]
              · funext s'; simp [cfg', Function.update_of_ne (coord_ne_red s d s').symm]
            exact heq ▸ hstep0
          have hwrEq : ∀ c, (toProtocolState cap R cfg').written c = (toProtocolState cap R cfg).written c :=
            fun ⟨s', d'⟩ => by simp [toProtocolState, cfg', Function.update_of_ne (sender_ne_coord s' d' s d)]
          have hwhEq : ∀ c, (toProtocolState cap R cfg').warpHead c = (toProtocolState cap R cfg).warpHead c :=
            fun ⟨s', d'⟩ => by simp [toProtocolState, cfg', Function.update_of_ne (coord_ne_red s d s').symm]
          change (toProtocolState cap R cfg' = toProtocolState cap R cfg ∨
            Parametric.Step R cap hcap off (toProtocolState cap R cfg) (toProtocolState cap R cfg')) ∧
            ExecInv n T cap hcap R off back hr cp σ₀ cfg'
          refine ⟨Or.inr hStep, { inv with
            protoReach := inv.protoReach.tail hStep
            other_none := fun b hb => by
              have hne : b ≠ coordAgent s d := by intro e; subst e; simp at hb
              simpa [cfg', Function.update_of_ne hne] using inv.other_none b hb
            no_init := fun x hx b tr => by
              rcases List.mem_append.mp hx with hx | hx
              · exact inv.no_init x hx b tr
              · simp at hx; subst hx; simp [Occurrence.event?]
            sender := fun s' d' => by
              simpa [SenderPCInv, cfg', Function.update_of_ne (sender_ne_coord s' d' s d), hwrEq] using
                inv.sender s' d'
            coord := fun s' d' => ?_
            red := fun s' => by
              simpa [RedPCInv, cfg', Function.update_of_ne (coord_ne_red s d s').symm, hwhEq] using
                inv.red s' }⟩
          · by_cases hsd : (s', d') = (s, d)
            · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd
              exact Or.inr ⟨.pubHead newTail, Or.inl (by simp [cfg']), hph⟩
            · have hne : coordAgent s' d' ≠ coordAgent s d :=
                fun e => hsd (by obtain ⟨rfl, rfl⟩ := coordAgent_inj e; rfl)
              simpa [CoordPCInv, cfg', Function.update_of_ne hne] using inv.coord s' d'
      | pubHead newTail =>
        simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
        obtain ⟨rfl, rfl, rfl⟩ := hpc
        obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
        cases hfire with
        | store =>
          dsimp only at *
          let pH := channelHead s.val d.val
          let mem1 := cfg.mem.putCell pH (.of .nat newTail)
          let em : Emission := ⟨coordAgent s d,
            .access .store pH (if hr then .atomic .sys .relaxed else .atomic .sys .release),
            .store (.of .nat newTail)⟩
          let cfg' : Config S4PC := {
            mem := mem1, history := cfg.history ++ [.issued (coordAgent s d) em],
            pending := cfg.pending,
            pc := Function.update cfg.pc (coordAgent s d) (some (.ready (.coord (.waitTail newTail)))) }
          have hput_ne : ∀ q : Addr, q.region ≠ "channel_head_idx" → mem1.cell q = cfg.mem.cell q :=
            fun q hq => putCell_ne_region cfg.mem (.of .nat newTail) hq
          have hstEq : toProtocolState cap R cfg' = toProtocolState cap R cfg := by
            refine paramState_eq ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_
            all_goals dsimp only [toProtocolState]
            · funext s' t' d'; exact congrArg readIntCell (hput_ne _ (by simp [sendHeadAddr]))
            · funext d' i' _; exact congrArg readRealCell (hput_ne _ (by simp [xAddr]))
            · funext ⟨s', d'⟩ m' _; exact congrArg readRealCell (hput_ne _ (by simp [channelSlot]))
            · funext ⟨s', d'⟩; simp [cfg', Function.update_of_ne (sender_ne_coord s' d' s d)]
            · funext ⟨s', d'⟩; exact congrArg readNatCell (hput_ne _ (by simp [channelTail]))
            · funext ⟨s', d'⟩
              by_cases hsd : (s', d') = (s, d)
              · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd
                have hc := hput_ne (sharedTail s'.val d'.val) (by simp [sharedTail])
                simp only [cfg', Function.update_self, atPC, coordSharedTailOfCursor, hc]
                simp [sharedTail, channelHead]
              · have hne : coordAgent s' d' ≠ coordAgent s d :=
                  fun e => hsd (by obtain ⟨rfl, rfl⟩ := coordAgent_inj e; rfl)
                simp only [cfg', Function.update_of_ne hne]
                exact coordSharedTailOfCursor_mem_eq (hput_ne _ (by simp [sharedTail]))
            · funext ⟨s', d'⟩
              simp only [cfg', Function.update_of_ne (coord_ne_red s d s').symm]
              exact redWarpHeadOfCursor_mem_eq (hput_ne _ (by simp [warpHead]))
            · funext ⟨s', d'⟩
              by_cases hsd : (s', d') = (s, d)
              · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd
                simp [cfg', coordHeadOfCursor, atPC, mem1, pH]
              · have hne : coordAgent s' d' ≠ coordAgent s d :=
                  fun e => hsd (by obtain ⟨rfl, rfl⟩ := coordAgent_inj e; rfl)
                have hneP : channelHead s'.val d'.val ≠ pH := by
                  intro he; simp only [channelHead, pH, Addr.mk.injEq, Space.global.injEq] at he
                  exact hsd (Prod.ext (Fin.ext he.1) (Fin.ext he.2.2))
                simp only [cfg', Function.update_of_ne hne]
                exact coordHeadOfCursor_mem_eq (DistState.cell_putCell_ne _ hneP _)
            · funext s'; simp [cfg', Function.update_of_ne (coord_ne_red s d s').symm]
            · funext s'; simp [cfg', Function.update_of_ne (coord_ne_red s d s').symm]
            · funext s' t' _; exact congrArg readRealCell (hput_ne _ (by simp [recvOut]))
          have hHeadMono : ∀ s' d' : Fin n,
              readNatCell (cfg.mem.cell (channelHead s'.val d'.val)) ≤
              readNatCell (mem1.cell (channelHead s'.val d'.val)) := by
            intro s' d'
            by_cases hsd : (s', d') = (s, d)
            · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd
              simp only [mem1, pH, DistState.cell_putCell, readNatCell_nat]; omega
            · have hneP : channelHead s'.val d'.val ≠ pH := by
                intro he; simp only [channelHead, pH, Addr.mk.injEq, Space.global.injEq] at he
                exact hsd (Prod.ext (Fin.ext he.1) (Fin.ext he.2.2))
              rw [DistState.cell_putCell_ne _ hneP]
          change (toProtocolState cap R cfg' = toProtocolState cap R cfg ∨
            Parametric.Step R cap hcap off (toProtocolState cap R cfg) (toProtocolState cap R cfg')) ∧
            ExecInv n T cap hcap R off back hr cp σ₀ cfg'
          refine ⟨Or.inl hstEq, { inv with
            protoReach := hstEq ▸ inv.protoReach
            other_none := fun b hb => by
              have hne : b ≠ coordAgent s d := by intro e; subst e; simp at hb
              simpa [cfg', Function.update_of_ne hne] using inv.other_none b hb
            no_init := fun x hx b tr => by
              rcases List.mem_append.mp hx with hx | hx
              · exact inv.no_init x hx b tr
              · simp at hx; subst hx; simp [Occurrence.event?]
            mem_x := fun d' i => by rw [hput_ne _ (by simp [xAddr])]; exact inv.mem_x d' i
            mem_sh := fun s' t' d' => by rw [hput_ne _ (by simp [sendHeadAddr])]; exact inv.mem_sh s' t' d'
            mem_tail := fun s' d' => by rw [hput_ne _ (by simp [channelTail])]; exact inv.mem_tail s' d'
            mem_head := fun s' d' => by
              by_cases hsd : (s', d') = (s, d)
              · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd; exact ⟨newTail, by simp [cfg', mem1, pH]⟩
              · have hneP : channelHead s'.val d'.val ≠ pH := by
                  intro he; simp only [channelHead, pH, Addr.mk.injEq, Space.global.injEq] at he
                  exact hsd (Prod.ext (Fin.ext he.1) (Fin.ext he.2.2))
                rw [show cfg'.mem.cell (channelHead s'.val d'.val) = cfg.mem.cell (channelHead s'.val d'.val) from
                  DistState.cell_putCell_ne _ hneP _]
                exact inv.mem_head s' d'
            mem_st := fun s' d' => by rw [hput_ne _ (by simp [sharedTail])]; exact inv.mem_st s' d'
            mem_wh := fun s' d' => by rw [hput_ne _ (by simp [warpHead])]; exact inv.mem_wh s' d'
            sender := fun s' d' => ?_
            coord := fun s' d' => ?_
            red := fun s' => by
              simpa [RedPCInv, cfg', Function.update_of_ne (coord_ne_red s d s').symm, hstEq,
                (fun d' : Fin n => hput_ne (warpHead s'.val d'.val) (by simp [warpHead])), (fun d' : Fin n => hput_ne (sharedTail s'.val d'.val) (by simp [sharedTail]))] using inv.red s' }⟩
          · have hne : senderAgent s' d' ≠ coordAgent s d := sender_ne_coord _ _ _ _
            rcases inv.sender s' d' with ⟨hnone, h1, h2⟩ | ⟨k', ph', hpc', hk', hph'⟩
            · exact Or.inl ⟨by simpa [cfg', Function.update_of_ne hne] using hnone,
                by rw [hstEq]; exact h1, by rw [hstEq]; exact h2⟩
            · refine Or.inr ⟨k', ph', by simpa [cfg', Function.update_of_ne hne] using hpc', hk', ?_⟩
              cases ph' with
              | waitRoom => simpa [hstEq] using hph'
              | loadX =>
                refine ⟨hph'.1, by rw [hstEq]; exact hph'.2.1, by rw [hstEq]; exact hph'.2.2.1, ?_⟩
                dsimp only [cfg']; have := hHeadMono s' d'; omega
              | storeSlot val =>
                refine ⟨hph'.1, by rw [hstEq]; exact hph'.2.1, by rw [hstEq]; exact hph'.2.2.1, ?_, hph'.2.2.2.2⟩
                dsimp only [cfg']; have := hHeadMono s' d'; omega
              | pubTail => simpa [hstEq] using hph'
          · by_cases hsd : (s', d') = (s, d)
            · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd
              refine Or.inr ⟨.waitTail newTail, Or.inl (by simp [cfg']),
                Nat.le_of_lt hph.2.1, ?_, fun _ => by simp [cfg', mem1, pH], by simp [cfg', mem1, pH]⟩
              rw [show cfg'.mem.cell (sharedTail s'.val d'.val) = cfg.mem.cell (sharedTail s'.val d'.val) from
                hput_ne _ (by simp [sharedTail])]
              exact hph.2.2.1
            · have hne : coordAgent s' d' ≠ coordAgent s d :=
                fun e => hsd (by obtain ⟨rfl, rfl⟩ := coordAgent_inj e; rfl)
              have hneP : channelHead s'.val d'.val ≠ pH := by
                intro he; simp only [channelHead, pH, Addr.mk.injEq, Space.global.injEq] at he
                exact hsd (Prod.ext (Fin.ext he.1) (Fin.ext he.2.2))
              simpa [CoordPCInv, cfg', mem1, Function.update_of_ne hne,
                hput_ne (sharedTail s'.val d'.val) (by simp [sharedTail]), DistState.cell_putCell_ne cfg.mem hneP (.of .nat newTail)] using inv.coord s' d'

/-- Helper: when `redAgent s` finishes the last peer of token `t` (`acc = ∑ d ∈ R.dest s t, back`),
moving to `.storeOut t acc sh` is an exact `Parametric.Step.read`. -/
private theorem red_read_step (hAN : AfterNotifyS4 n T R σ₀)
    (hRL : RowLayoutS4 n T R off back σ₀) (hST : StartS4 n σ₀)
    {cfg : Config S4PC} {s : Fin n} {t : Fin T} {acc : ℝ} {sh : Nat → Int}
    {occ : Occurrence}
    (inv : ExecInv n T cap hcap R off back hr cp σ₀ cfg)
    (htok : (toProtocolState cap R cfg).tok s = t.val)
    (hacc : (toProtocolState cap R cfg).acc s = none)
    (hwh : ∀ d' : Fin n, readNatCell (cfg.mem.cell (warpHead s.val d'.val)) =
      (toProtocolState cap R cfg).warpHead (s, d'))
    (hready : ∀ d' : Fin n, d' ∈ R.dest s t →
      pos R s d' t < readNatCell (cfg.mem.cell (sharedTail s.val d'.val)))
    (hsum : acc = ∑ d' ∈ R.dest s t, back s d' (t, ())) :
    let cfg' : Config S4PC := { cfg with
      history := cfg.history ++ [occ]
      pc := Function.update cfg.pc (redAgent s) (some (.ready (.red (.storeOut t.val acc sh)))) }
    Parametric.Step R cap hcap off (toProtocolState cap R cfg) (toProtocolState cap R cfg') := by
  have hpi := execInv_paramInv hAN hRL hST inv
  have hshEq : (toProtocolState cap R cfg).sendHead = fun s' t' d' => k27SendHead R s' t' d' := by
    funext s' t' d'; simp [toProtocolState, inv.mem_sh s' t' d']
  have hready' : ∀ d' : Fin n, 0 ≤ (toProtocolState cap R cfg).sendHead s t d' →
      ((toProtocolState cap R cfg).sendHead s t d').toNat <
        (toProtocolState cap R cfg).sharedTail (s, d') := by
    intro d' hnn
    rw [hshEq] at hnn ⊢
    have hd' : d' ∈ R.dest s t := (k27SendHead_nonneg R s t d').mp hnn
    rw [k27SendHead_toNat R s t d' hd']
    exact lt_of_lt_of_le (hready d' hd') (coord_memST_le_stST (cap := cap) (inv.coord s d'))
  have hreadSum : readSum hcap (toProtocolState cap R cfg) s t = fun _ => acc := by
    funext ⟨⟩
    rw [hsum]
    simp only [readSum]
    have hfil : Finset.univ.filter (fun d' => 0 ≤ (toProtocolState cap R cfg).sendHead s t d') =
        R.dest s t := by ext d'; simp [hshEq, k27SendHead_nonneg]
    rw [hfil]
    refine Finset.sum_congr rfl fun d' hd' => ?_
    rw [hshEq, k27SendHead_toNat R s t d' hd']
    have hlo : pos R s d' ((toProtocolState cap R cfg).tok s) ≤ pos R s d' t := by rw [htok]
    have hhi : pos R s d' t < (toProtocolState cap R cfg).written (s, d') := by
      have h1 := lt_of_lt_of_le (hready d' hd') (coord_memST_le_stST (cap := cap) (inv.coord s d'))
      have h2 := hpi.shared (s, d'); have h3 := hpi.tail (s, d'); omega
    have hslot := congrFun (hpi.slots s d' (pos R s d' t) hlo hhi) ()
    rw [hslot]
    exact toProtocolState_rowLayout_withCta hRL s t d' hd' ()
  have hstep0 := Parametric.Step.read (R := R) (cap := cap) (hcap := hcap) (off := off)
    (toProtocolState cap R cfg) s t htok hacc hready'
  let cfg' : Config S4PC := { cfg with
    history := cfg.history ++ [occ]
    pc := Function.update cfg.pc (redAgent s) (some (.ready (.red (.storeOut t.val acc sh)))) }
  have heq : toProtocolState cap R cfg' =
      { toProtocolState cap R cfg with
        acc := Function.update (toProtocolState cap R cfg).acc s
          (some (readSum hcap (toProtocolState cap R cfg) s t)) } := by
    refine paramState_eq rfl rfl rfl ?_ rfl ?_ ?_ ?_ ?_ ?_ rfl
    all_goals dsimp only [toProtocolState]
    · funext ⟨s', d'⟩; simp [cfg', Function.update_of_ne (sender_ne_red s' d' s)]
    · funext ⟨s', d'⟩; simp [cfg', Function.update_of_ne (coord_ne_red s' d' s)]
    · funext ⟨s', d'⟩
      by_cases hs : s' = s
      · subst hs; have hwh' := hwh d'; dsimp only [toProtocolState] at hwh'
        simp only [cfg', Function.update_self, redWarpHeadOfCursor]; exact hwh'
      · have hne : redAgent s' ≠ redAgent s := fun e => hs (redAgent_inj e)
        simp [cfg', Function.update_of_ne hne]
    · funext ⟨s', d'⟩; simp [cfg', Function.update_of_ne (coord_ne_red s' d' s)]
    · funext s'
      by_cases hs : s' = s
      · subst hs; dsimp only [toProtocolState] at htok
        simp only [cfg', Function.update_self, redTokOfCursor]; exact htok.symm
      · have hne : redAgent s' ≠ redAgent s := fun e => hs (redAgent_inj e)
        simp [cfg', Function.update_of_ne hne]
    · funext s'
      by_cases hs : s' = s
      · subst hs; simp [cfg', redAccOfCursor]; exact hreadSum.symm
      · have hne : redAgent s' ≠ redAgent s := fun e => hs (redAgent_inj e)
        simp [cfg', Function.update_of_ne hne, Function.update_of_ne hs]
  dsimp only
  exact heq ▸ hstep0

set_option maxHeartbeats 400000 in
/-- `step.fire` by `redAgent s` simulates stutter, `Step.read`, or `Step.commit`. -/
private theorem execInv_fire_red (hAN : AfterNotifyS4 n T R σ₀)
    (hRL : RowLayoutS4 n T R off back σ₀) (hST : StartS4 n σ₀)
    {cfg : Config S4PC} {s : Fin n} {h : Emission} {t : List Emission}
    {kcont : List (Option MemCell) → S4PC} {final : Machine} {values : List (Option MemCell)}
    (inv : ExecInv n T cap hcap R off back hr cp σ₀ cfg)
    (atPC : cfg.pc (redAgent s) = some (.waiting h t kcont))
    (hgroup : FireGroup (LW n T cap hcap R off hr cp) (redAgent s) cfg.toMachine (h :: t) final values) :
    let cfg' : Config S4PC := { final with
      pc := Function.update cfg.pc (redAgent s) (some (.ready (kcont values))) }
    (toProtocolState cap R cfg' = toProtocolState cap R cfg ∨
      Parametric.Step R cap hcap off (toProtocolState cap R cfg) (toProtocolState cap R cfg')) ∧
    ExecInv n T cap hcap R off back hr cp σ₀ cfg' := by
  have hpi := execInv_paramInv hAN hRL hST inv
  rcases inv.red s with ⟨hnone, _⟩ | ⟨ph, hpc, hph⟩
  · rw [atPC] at hnone; cases hnone
  · rcases hpc with hpc | ⟨hpc, hcond⟩
    · rw [atPC] at hpc; cases hpc
    · rw [atPC] at hpc
      unfold redNextWithCta at hpc
      cases ph with
      | loadSH tok d acc sh =>
        simp only [hcond, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
        obtain ⟨rfl, rfl, rfl⟩ := hpc
        obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
        cases hfire with
        | load =>
          dsimp only at *
          obtain ⟨hd, hsh, hst, hacc⟩ := hph.2.2.2 hcond
          have hdiv : (tok * n + d) / n = tok := by
            rw [Nat.mul_comm, Nat.mul_add_div (Nat.lt_of_le_of_lt (Nat.zero_le d) hd),
              Nat.div_eq_of_lt hd, Nat.add_zero]
          have htokEq : (toProtocolState cap R cfg).tok s = tok := by
            simp [toProtocolState, atPC, redTokOfCursor, sendHeadAddr, hdiv]
          have haccNone : (toProtocolState cap R cfg).acc s = none := by
            simp [toProtocolState, atPC, redAccOfCursor]
          have hcell : cfg.mem.cell (sendHeadAddr n s.val tok d) =
              .of .int (k27SendHead R s ⟨tok, hcond⟩ ⟨d, hd⟩) :=
            inv.mem_sh s ⟨tok, hcond⟩ ⟨d, hd⟩
          have heEq : readIntCellOpt (some (cfg.mem.cell (sendHeadAddr n s.val tok d))) =
              k27SendHead R s ⟨tok, hcond⟩ ⟨d, hd⟩ := by rw [hcell]; rfl
          let e := k27SendHead R s ⟨tok, hcond⟩ ⟨d, hd⟩
          let sh' := Function.update sh d e
          have hsh' : ∀ d' : Fin n, d'.val ≤ d → sh' d'.val = k27SendHead R s ⟨tok, hcond⟩ d' := by
            intro d' hle
            by_cases hde : d'.val = d
            · have : d' = ⟨d, hd⟩ := Fin.ext hde; subst this; simp [sh', e]
            · simp [sh', Function.update_of_ne hde, hsh d' (by omega)]
          let em : Emission := ⟨redAgent s, .access .load (sendHeadAddr n s.val tok d) .plain, .noValue⟩
          by_cases hnn : 0 ≤ e
          · let cfg' : Config S4PC := {
              mem := cfg.mem, history := cfg.history ++ [.issued (redAgent s) em],
              pending := cfg.pending,
              pc := Function.update cfg.pc (redAgent s) (some (.ready (.red (.waitST tok d acc sh' e)))) }
            have hstEq : toProtocolState cap R cfg' = toProtocolState cap R cfg := by
              apply toProtocolState_update_pc_eq
              · intro _ _ hc; exact absurd hc (sender_ne_red _ _ _).symm
              · intro _ _ hc; exact absurd hc (coord_ne_red _ _ _).symm
              · intro _ _ hc; exact absurd hc (coord_ne_red _ _ _).symm
              · intro s' hc; obtain rfl := redAgent_inj hc
                simp [atPC, redTokOfCursor, sendHeadAddr, hdiv]
              · intro s' hc; obtain rfl := redAgent_inj hc
                simp [atPC, redAccOfCursor]
              · intro s' d' hc; obtain rfl := redAgent_inj hc
                simp [atPC, redWarpHeadOfCursor]
            have hpcGoal : Function.update cfg.pc (redAgent s) (some (.ready
                (if 0 ≤ readIntCellOpt (some (cfg.mem.cell (sendHeadAddr n s.val tok d))) then
                  .red (.waitST tok d acc (Function.update sh d (readIntCellOpt (some (cfg.mem.cell (sendHeadAddr n s.val tok d)))))
                    (readIntCellOpt (some (cfg.mem.cell (sendHeadAddr n s.val tok d)))))
                else .red (redAdvancePeer n tok d acc (Function.update sh d (readIntCellOpt (some (cfg.mem.cell (sendHeadAddr n s.val tok d))))))))) =
                cfg'.pc := by simp [cfg', heEq, hnn, sh', e]
            simp only [List.head?_cons, Option.join_some]; rw [hpcGoal]
            change (toProtocolState cap R cfg' = toProtocolState cap R cfg ∨
              Parametric.Step R cap hcap off (toProtocolState cap R cfg) (toProtocolState cap R cfg')) ∧
              ExecInv n T cap hcap R off back hr cp σ₀ cfg'
            refine ⟨Or.inl hstEq, { inv with
              protoReach := hstEq ▸ inv.protoReach
              other_none := fun b hb => by
                have hne : b ≠ redAgent s := by intro hc; subst hc; simp at hb
                simpa [cfg', Function.update_of_ne hne] using inv.other_none b hb
              no_init := fun x hx b tr => by
                rcases List.mem_append.mp hx with hx | hx
                · exact inv.no_init x hx b tr
                · simp at hx; subst hx; simp [Occurrence.event?]
              sender := fun s' d' => by
                simpa [SenderPCInv, cfg', hstEq, Function.update_of_ne (sender_ne_red s' d' s)] using
                  inv.sender s' d'
              coord := fun s' d' => by
                simpa [CoordPCInv, cfg', Function.update_of_ne (coord_ne_red s' d' s)] using
                  inv.coord s' d'
              red := fun s' => ?_ }⟩
            · by_cases hs : s' = s
              · subst hs
                exact Or.inr ⟨.waitST tok d acc sh' e, Or.inl (by simp [cfg']),
                  fun d' => by rw [hstEq]; exact hph.2.2.1 d',
                  hcond, hd, rfl, hnn, hsh', hst, hacc⟩
              · have hne : redAgent s' ≠ redAgent s := fun hc => hs (redAgent_inj hc)
                simpa [RedPCInv, cfg', hstEq, Function.update_of_ne hne] using inv.red s'
          · have hnotMem : ⟨d, hd⟩ ∉ R.dest s ⟨tok, hcond⟩ := by
              intro hm; exact hnn ((k27SendHead_nonneg R s ⟨tok, hcond⟩ ⟨d, hd⟩).mpr hm)
            have hstNext : ∀ d' : Fin n, d'.val < d + 1 → d' ∈ R.dest s ⟨tok, hcond⟩ →
                pos R s d' tok < readNatCell (cfg.mem.cell (sharedTail s.val d'.val)) := by
              intro d' hlt' hd'
              by_cases hde : d'.val = d
              · have : d' = ⟨d, hd⟩ := Fin.ext hde; subst this; exact absurd hd' hnotMem
              · exact hst d' (by omega) hd'
            have haccNext : acc = ∑ d' ∈ Finset.univ.filter
                (fun d' : Fin n => d'.val < d + 1 ∧ d' ∈ R.dest s ⟨tok, hcond⟩),
                back s d' (⟨tok, hcond⟩, ()) := by
              rw [filter_lt_succ (fun d' : Fin n => d' ∈ R.dest s ⟨tok, hcond⟩) hd]
              simp [hnotMem, hacc]
            by_cases hdNext : d + 1 < n
            · let cfg' : Config S4PC := {
                mem := cfg.mem, history := cfg.history ++ [.issued (redAgent s) em],
                pending := cfg.pending,
                pc := Function.update cfg.pc (redAgent s) (some (.ready (.red (.loadSH tok (d + 1) acc sh')))) }
              have hstEq : toProtocolState cap R cfg' = toProtocolState cap R cfg := by
                apply toProtocolState_update_pc_eq
                · intro _ _ hc; exact absurd hc (sender_ne_red _ _ _).symm
                · intro _ _ hc; exact absurd hc (coord_ne_red _ _ _).symm
                · intro _ _ hc; exact absurd hc (coord_ne_red _ _ _).symm
                · intro s' hc; obtain rfl := redAgent_inj hc
                  simp [atPC, redTokOfCursor, sendHeadAddr, hdiv]
                · intro s' hc; obtain rfl := redAgent_inj hc
                  simp [atPC, redAccOfCursor]
                · intro s' d' hc; obtain rfl := redAgent_inj hc
                  simp [atPC, redWarpHeadOfCursor]
              have hpcGoal : Function.update cfg.pc (redAgent s) (some (.ready
                  (if 0 ≤ readIntCellOpt (some (cfg.mem.cell (sendHeadAddr n s.val tok d))) then
                    .red (.waitST tok d acc (Function.update sh d (readIntCellOpt (some (cfg.mem.cell (sendHeadAddr n s.val tok d)))))
                      (readIntCellOpt (some (cfg.mem.cell (sendHeadAddr n s.val tok d)))))
                  else .red (redAdvancePeer n tok d acc (Function.update sh d (readIntCellOpt (some (cfg.mem.cell (sendHeadAddr n s.val tok d))))))))) =
                  cfg'.pc := by simp [cfg', heEq, hnn, redAdvancePeer, hdNext, sh', e]
              simp only [List.head?_cons, Option.join_some]; rw [hpcGoal]
              change (toProtocolState cap R cfg' = toProtocolState cap R cfg ∨
                Parametric.Step R cap hcap off (toProtocolState cap R cfg) (toProtocolState cap R cfg')) ∧
                ExecInv n T cap hcap R off back hr cp σ₀ cfg'
              refine ⟨Or.inl hstEq, { inv with
                protoReach := hstEq ▸ inv.protoReach
                other_none := fun b hb => by
                  have hne : b ≠ redAgent s := by intro hc; subst hc; simp at hb
                  simpa [cfg', Function.update_of_ne hne] using inv.other_none b hb
                no_init := fun x hx b tr => by
                  rcases List.mem_append.mp hx with hx | hx
                  · exact inv.no_init x hx b tr
                  · simp at hx; subst hx; simp [Occurrence.event?]
                sender := fun s' d' => by
                  simpa [SenderPCInv, cfg', hstEq, Function.update_of_ne (sender_ne_red s' d' s)] using
                    inv.sender s' d'
                coord := fun s' d' => by
                  simpa [CoordPCInv, cfg', Function.update_of_ne (coord_ne_red s' d' s)] using
                    inv.coord s' d'
                red := fun s' => ?_ }⟩
              · by_cases hs : s' = s
                · subst hs
                  exact Or.inr ⟨.loadSH tok (d + 1) acc sh', Or.inl (by simp [cfg']),
                    hph.1, fun hc => by omega,
                    fun d' => by rw [hstEq]; exact hph.2.2.1 d',
                    fun _ => ⟨hdNext, fun d' hlt' => hsh' d' (by omega), hstNext, haccNext⟩⟩
                · have hne : redAgent s' ≠ redAgent s := fun hc => hs (redAgent_inj hc)
                  simpa [RedPCInv, cfg', hstEq, Function.update_of_ne hne] using inv.red s'
            · have hdn : d + 1 = n := by omega
              have haccAll : acc = ∑ d' ∈ R.dest s ⟨tok, hcond⟩, back s d' (⟨tok, hcond⟩, ()) := by
                rw [haccNext]
                congr 1; ext d'; simp [hdn, d'.isLt]
              have hreadyAll : ∀ d' : Fin n, d' ∈ R.dest s ⟨tok, hcond⟩ →
                  pos R s d' tok < readNatCell (cfg.mem.cell (sharedTail s.val d'.val)) :=
                fun d' hd' => hstNext d' (by rw [hdn]; exact d'.isLt) hd'
              let cfg' : Config S4PC := {
                mem := cfg.mem, history := cfg.history ++ [.issued (redAgent s) em],
                pending := cfg.pending,
                pc := Function.update cfg.pc (redAgent s) (some (.ready (.red (.storeOut tok acc sh')))) }
              have hStep := red_read_step (sh := sh') (occ := .issued (redAgent s) em) hAN hRL hST
                inv (t := ⟨tok, hcond⟩) htokEq haccNone hph.2.2.1 hreadyAll haccAll
              have hpcGoal : Function.update cfg.pc (redAgent s) (some (.ready
                  (if 0 ≤ readIntCellOpt (some (cfg.mem.cell (sendHeadAddr n s.val tok d))) then
                    .red (.waitST tok d acc (Function.update sh d (readIntCellOpt (some (cfg.mem.cell (sendHeadAddr n s.val tok d)))))
                      (readIntCellOpt (some (cfg.mem.cell (sendHeadAddr n s.val tok d)))))
                  else .red (redAdvancePeer n tok d acc (Function.update sh d (readIntCellOpt (some (cfg.mem.cell (sendHeadAddr n s.val tok d))))))))) =
                  cfg'.pc := by simp [cfg', heEq, hnn, redAdvancePeer, hdNext, sh', e]
              simp only [List.head?_cons, Option.join_some]; rw [hpcGoal]
              have hwrEq : ∀ c, (toProtocolState cap R cfg').written c = (toProtocolState cap R cfg).written c :=
                fun ⟨s', d'⟩ => by simp [toProtocolState, cfg', Function.update_of_ne (sender_ne_red s' d' s)]
              have hwhEq : ∀ c, (toProtocolState cap R cfg').warpHead c = (toProtocolState cap R cfg).warpHead c := by
                intro ⟨s', d'⟩
                by_cases hs : s' = s
                · subst hs
                  simp only [toProtocolState, cfg', Function.update_self, redWarpHeadOfCursor]
                  exact hph.2.2.1 d'
                · have hne : redAgent s' ≠ redAgent s := fun hc => hs (redAgent_inj hc)
                  simp [toProtocolState, cfg', Function.update_of_ne hne]
              change (toProtocolState cap R cfg' = toProtocolState cap R cfg ∨
                Parametric.Step R cap hcap off (toProtocolState cap R cfg) (toProtocolState cap R cfg')) ∧
                ExecInv n T cap hcap R off back hr cp σ₀ cfg'
              refine ⟨Or.inr hStep, { inv with
                protoReach := inv.protoReach.tail hStep
                other_none := fun b hb => by
                  have hne : b ≠ redAgent s := by intro hc; subst hc; simp at hb
                  simpa [cfg', Function.update_of_ne hne] using inv.other_none b hb
                no_init := fun x hx b tr => by
                  rcases List.mem_append.mp hx with hx | hx
                  · exact inv.no_init x hx b tr
                  · simp at hx; subst hx; simp [Occurrence.event?]
                sender := fun s' d' => by
                  simpa [SenderPCInv, cfg', Function.update_of_ne (sender_ne_red s' d' s), hwrEq] using
                    inv.sender s' d'
                coord := fun s' d' => by
                  simpa [CoordPCInv, cfg', Function.update_of_ne (coord_ne_red s' d' s)] using
                    inv.coord s' d'
                red := fun s' => ?_ }⟩
              · by_cases hs : s' = s
                · subst hs
                  exact Or.inr ⟨.storeOut tok acc sh', Or.inl (by simp [cfg']),
                    fun d' => by rw [hwhEq]; exact hph.2.2.1 d',
                    hcond, fun d' => hsh' d' (by have := d'.isLt; omega), haccAll⟩
                · have hne : redAgent s' ≠ redAgent s := fun hc => hs (redAgent_inj hc)
                  simpa [RedPCInv, cfg', Function.update_of_ne hne, hwhEq] using inv.red s'
      | waitST tok d acc sh e =>
        simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
        obtain ⟨rfl, rfl, rfl⟩ := hpc
        obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
        cases hfire with
        | wait _ _ _ _ _ old hread henab =>
          dsimp only at *
          obtain ⟨hw, ht, hd, heEq, hnn, hsh, hst, hacc⟩ := hph
          have hdMem : ⟨d, hd⟩ ∈ R.dest s ⟨tok, ht⟩ :=
            (k27SendHead_nonneg R s ⟨tok, ht⟩ ⟨d, hd⟩).mp (heEq ▸ hnn)
          have heNat : e.toNat = pos R s ⟨d, hd⟩ tok := by
            rw [heEq]; exact k27SendHead_toNat R s ⟨tok, ht⟩ ⟨d, hd⟩ hdMem
          have hold : old = readNatCell (cfg.mem.cell (sharedTail s.val d)) := by
            obtain ⟨v0, hv0⟩ := inv.mem_st s ⟨d, hd⟩
            simp [Machine.count?, hv0] at hread
            rw [← hread, hv0]; rfl
          have hstD : pos R s ⟨d, hd⟩ tok < readNatCell (cfg.mem.cell (sharedTail s.val d)) := by
            simp only [Cmp.holds] at henab; omega
          let em : Emission := ⟨redAgent s,
            .wait (.word (sharedTail s.val d)) .ge (e.toNat + 1) (.atomic .cta .acquire), .noValue⟩
          let cfg' : Config S4PC := {
            mem := cfg.mem, history := cfg.history ++ [.issued (redAgent s) em],
            pending := cfg.pending,
            pc := Function.update cfg.pc (redAgent s) (some (.ready (.red (.loadSlot tok d acc sh e)))) }
          have hstEq : toProtocolState cap R cfg' = toProtocolState cap R cfg := by
            apply toProtocolState_update_pc_eq
            · intro _ _ hc; exact absurd hc (sender_ne_red _ _ _).symm
            · intro _ _ hc; exact absurd hc (coord_ne_red _ _ _).symm
            · intro _ _ hc; exact absurd hc (coord_ne_red _ _ _).symm
            · intro s' hc; obtain rfl := redAgent_inj hc; simp [atPC, redTokOfCursor]
            · intro s' hc; obtain rfl := redAgent_inj hc; simp [atPC, redAccOfCursor]
            · intro s' d' hc; obtain rfl := redAgent_inj hc; simp [atPC, redWarpHeadOfCursor]
          change (toProtocolState cap R cfg' = toProtocolState cap R cfg ∨
            Parametric.Step R cap hcap off (toProtocolState cap R cfg) (toProtocolState cap R cfg')) ∧
            ExecInv n T cap hcap R off back hr cp σ₀ cfg'
          refine ⟨Or.inl hstEq, { inv with
            protoReach := hstEq ▸ inv.protoReach
            other_none := fun b hb => by
              have hne : b ≠ redAgent s := by intro hc; subst hc; simp at hb
              simpa [cfg', Function.update_of_ne hne] using inv.other_none b hb
            no_init := fun x hx b tr => by
              rcases List.mem_append.mp hx with hx | hx
              · exact inv.no_init x hx b tr
              · simp at hx; subst hx; simp [Occurrence.event?]
            sender := fun s' d' => by
              simpa [SenderPCInv, cfg', hstEq, Function.update_of_ne (sender_ne_red s' d' s)] using
                inv.sender s' d'
            coord := fun s' d' => by
              simpa [CoordPCInv, cfg', Function.update_of_ne (coord_ne_red s' d' s)] using
                inv.coord s' d'
            red := fun s' => ?_ }⟩
          · by_cases hs : s' = s
            · subst hs
              refine Or.inr ⟨.loadSlot tok d acc sh e, Or.inl (by simp [cfg']),
                fun d' => by rw [hstEq]; exact hw d',
                ht, hd, heEq, hnn, hsh, ?_, hacc⟩
              intro d' hle hd'
              by_cases hde : d'.val = d
              · have : d' = ⟨d, hd⟩ := Fin.ext hde; subst this; exact hstD
              · exact hst d' (by omega) hd'
            · have hne : redAgent s' ≠ redAgent s := fun hc => hs (redAgent_inj hc)
              simpa [RedPCInv, cfg', hstEq, Function.update_of_ne hne] using inv.red s'
      | loadSlot tok d acc sh e =>
        simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
        obtain ⟨rfl, rfl, rfl⟩ := hpc
        obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
        cases hfire with
        | load =>
          dsimp only at *
          obtain ⟨hw, ht, hd, heEq, hnn, hsh, hst, hacc⟩ := hph
          have hdMem : ⟨d, hd⟩ ∈ R.dest s ⟨tok, ht⟩ :=
            (k27SendHead_nonneg R s ⟨tok, ht⟩ ⟨d, hd⟩).mp (heEq ▸ hnn)
          have heNat : e.toNat = pos R s ⟨d, hd⟩ tok := by
            rw [heEq]; exact k27SendHead_toNat R s ⟨tok, ht⟩ ⟨d, hd⟩ hdMem
          have htokEq : (toProtocolState cap R cfg).tok s = tok := by
            simp only [toProtocolState, atPC, redTokOfCursor, channelSlot, String.reduceEq, ↓reduceIte, redAdvancePeer]
            split_ifs <;> rfl
          have haccNone : (toProtocolState cap R cfg).acc s = none := by
            simp [toProtocolState, atPC, redAccOfCursor]
          have hval : readRealCellOpt (some (cfg.mem.cell (channelSlot cap s.val d (e.toNat % cap)))) =
              back s ⟨d, hd⟩ (⟨tok, ht⟩, ()) := by
            have hlo : pos R s ⟨d, hd⟩ ((toProtocolState cap R cfg).tok s) ≤ pos R s ⟨d, hd⟩ tok := by
              rw [htokEq]
            have hhi : pos R s ⟨d, hd⟩ tok < (toProtocolState cap R cfg).written (s, ⟨d, hd⟩) := by
              have h1 := lt_of_lt_of_le (hst ⟨d, hd⟩ (le_refl d) hdMem)
                (coord_memST_le_stST (cap := cap) (inv.coord s ⟨d, hd⟩))
              have h2 := hpi.shared (s, ⟨d, hd⟩); have h3 := hpi.tail (s, ⟨d, hd⟩); omega
            have hslot := congrFun (hpi.slots s ⟨d, hd⟩ (pos R s ⟨d, hd⟩ tok) hlo hhi) ()
            have hrl := toProtocolState_rowLayout_withCta (cap := cap) (hcap := hcap) (hr := hr) (sym := true) (cp := cp)
              hRL s ⟨tok, ht⟩ ⟨d, hd⟩ hdMem ()
            simpa [readRealCellOpt, toProtocolState, slot, heNat] using hslot.trans hrl
          let acc' := acc + readRealCellOpt (some (cfg.mem.cell (channelSlot cap s.val d (e.toNat % cap))))
          have haccNext : acc' = ∑ d' ∈ Finset.univ.filter
              (fun d' : Fin n => d'.val < d + 1 ∧ d' ∈ R.dest s ⟨tok, ht⟩),
              back s d' (⟨tok, ht⟩, ()) := by
            rw [filter_lt_succ (fun d' : Fin n => d' ∈ R.dest s ⟨tok, ht⟩) hd]
            simp only [hdMem, ↓reduceIte]
            rw [Finset.sum_insert (by simp)]
            simp only [acc', hval, hacc, add_comm]
          let em : Emission := ⟨redAgent s,
            .access .load (channelSlot cap s.val d (e.toNat % cap)) .plain, .noValue⟩
          by_cases hdNext : d + 1 < n
          · let cfg' : Config S4PC := {
              mem := cfg.mem, history := cfg.history ++ [.issued (redAgent s) em],
              pending := cfg.pending,
              pc := Function.update cfg.pc (redAgent s) (some (.ready (.red (.loadSH tok (d + 1) acc' sh)))) }
            have hstEq : toProtocolState cap R cfg' = toProtocolState cap R cfg := by
              apply toProtocolState_update_pc_eq
              · intro _ _ hc; exact absurd hc (sender_ne_red _ _ _).symm
              · intro _ _ hc; exact absurd hc (coord_ne_red _ _ _).symm
              · intro _ _ hc; exact absurd hc (coord_ne_red _ _ _).symm
              · intro s' hc; obtain rfl := redAgent_inj hc
                simp [atPC, redTokOfCursor, channelSlot, redAdvancePeer, hdNext]
              · intro s' hc; obtain rfl := redAgent_inj hc; simp [atPC, redAccOfCursor]
              · intro s' d' hc; obtain rfl := redAgent_inj hc; simp [atPC, redWarpHeadOfCursor]
            have hpcGoal : Function.update cfg.pc (redAgent s) (some (.ready (.red (redAdvancePeer n tok d acc' sh)))) =
                cfg'.pc := by simp [cfg', redAdvancePeer, hdNext]
            simp only [List.head?_cons, Option.join_some]; rw [hpcGoal]
            change (toProtocolState cap R cfg' = toProtocolState cap R cfg ∨
              Parametric.Step R cap hcap off (toProtocolState cap R cfg) (toProtocolState cap R cfg')) ∧
              ExecInv n T cap hcap R off back hr cp σ₀ cfg'
            refine ⟨Or.inl hstEq, { inv with
              protoReach := hstEq ▸ inv.protoReach
              other_none := fun b hb => by
                have hne : b ≠ redAgent s := by intro hc; subst hc; simp at hb
                simpa [cfg', Function.update_of_ne hne] using inv.other_none b hb
              no_init := fun x hx b tr => by
                rcases List.mem_append.mp hx with hx | hx
                · exact inv.no_init x hx b tr
                · simp at hx; subst hx; simp [Occurrence.event?]
              sender := fun s' d' => by
                simpa [SenderPCInv, cfg', hstEq, Function.update_of_ne (sender_ne_red s' d' s)] using
                  inv.sender s' d'
              coord := fun s' d' => by
                simpa [CoordPCInv, cfg', Function.update_of_ne (coord_ne_red s' d' s)] using
                  inv.coord s' d'
              red := fun s' => ?_ }⟩
            · by_cases hs : s' = s
              · subst hs
                exact Or.inr ⟨.loadSH tok (d + 1) acc' sh, Or.inl (by simp [cfg']),
                  Nat.le_of_lt ht, fun hc => by omega,
                  fun d' => by rw [hstEq]; exact hw d',
                  fun _ => ⟨hdNext, fun d' hlt' => hsh d' (by omega),
                    fun d' hlt' => hst d' (by omega), haccNext⟩⟩
              · have hne : redAgent s' ≠ redAgent s := fun hc => hs (redAgent_inj hc)
                simpa [RedPCInv, cfg', hstEq, Function.update_of_ne hne] using inv.red s'
          · have hdn : d + 1 = n := by omega
            have haccAll : acc' = ∑ d' ∈ R.dest s ⟨tok, ht⟩, back s d' (⟨tok, ht⟩, ()) := by
              rw [haccNext]; congr 1; ext d'; simp [hdn, d'.isLt]
            have hreadyAll : ∀ d' : Fin n, d' ∈ R.dest s ⟨tok, ht⟩ →
                pos R s d' tok < readNatCell (cfg.mem.cell (sharedTail s.val d'.val)) :=
              fun d' hd' => hst d' (by have := d'.isLt; omega) hd'
            let cfg' : Config S4PC := {
              mem := cfg.mem, history := cfg.history ++ [.issued (redAgent s) em],
              pending := cfg.pending,
              pc := Function.update cfg.pc (redAgent s) (some (.ready (.red (.storeOut tok acc' sh)))) }
            have hStep := red_read_step (sh := sh) (occ := .issued (redAgent s) em) hAN hRL hST
              inv (t := ⟨tok, ht⟩) htokEq haccNone hw hreadyAll haccAll
            have hpcGoal : Function.update cfg.pc (redAgent s) (some (.ready (.red (redAdvancePeer n tok d acc' sh)))) =
                cfg'.pc := by simp [cfg', redAdvancePeer, hdNext]
            simp only [List.head?_cons, Option.join_some]; rw [hpcGoal]
            have hwrEq : ∀ c, (toProtocolState cap R cfg').written c = (toProtocolState cap R cfg).written c :=
              fun ⟨s', d'⟩ => by simp [toProtocolState, cfg', Function.update_of_ne (sender_ne_red s' d' s)]
            have hwhEq : ∀ c, (toProtocolState cap R cfg').warpHead c = (toProtocolState cap R cfg).warpHead c := by
              intro ⟨s', d'⟩
              by_cases hs : s' = s
              · subst hs
                simp only [toProtocolState, cfg', Function.update_self, redWarpHeadOfCursor]
                exact hw d'
              · have hne : redAgent s' ≠ redAgent s := fun hc => hs (redAgent_inj hc)
                simp [toProtocolState, cfg', Function.update_of_ne hne]
            change (toProtocolState cap R cfg' = toProtocolState cap R cfg ∨
              Parametric.Step R cap hcap off (toProtocolState cap R cfg) (toProtocolState cap R cfg')) ∧
              ExecInv n T cap hcap R off back hr cp σ₀ cfg'
            refine ⟨Or.inr hStep, { inv with
              protoReach := inv.protoReach.tail hStep
              other_none := fun b hb => by
                have hne : b ≠ redAgent s := by intro hc; subst hc; simp at hb
                simpa [cfg', Function.update_of_ne hne] using inv.other_none b hb
              no_init := fun x hx b tr => by
                rcases List.mem_append.mp hx with hx | hx
                · exact inv.no_init x hx b tr
                · simp at hx; subst hx; simp [Occurrence.event?]
              sender := fun s' d' => by
                simpa [SenderPCInv, cfg', Function.update_of_ne (sender_ne_red s' d' s), hwrEq] using
                  inv.sender s' d'
              coord := fun s' d' => by
                simpa [CoordPCInv, cfg', Function.update_of_ne (coord_ne_red s' d' s)] using
                  inv.coord s' d'
              red := fun s' => ?_ }⟩
            · by_cases hs : s' = s
              · subst hs
                exact Or.inr ⟨.storeOut tok acc' sh, Or.inl (by simp [cfg']),
                  fun d' => by rw [hwhEq]; exact hw d',
                  ht, fun d' => hsh d' (by have := d'.isLt; omega), haccAll⟩
              · have hne : redAgent s' ≠ redAgent s := fun hc => hs (redAgent_inj hc)
                simpa [RedPCInv, cfg', Function.update_of_ne hne, hwhEq] using inv.red s'
      | storeOut tok acc sh =>
        simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
        obtain ⟨rfl, rfl, rfl⟩ := hpc
        obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
        cases hfire with
        | store =>
          dsimp only at *
          obtain ⟨hw, ht, hsh, hacc⟩ := hph
          let pOut := recvOut s.val tok
          let mem1 := cfg.mem.putCell pOut (MemCell.real acc)
          let em : Emission := ⟨redAgent s, .access .store pOut .plain, .store (MemCell.real acc)⟩
          let cfg' : Config S4PC := {
            mem := mem1, history := cfg.history ++ [.issued (redAgent s) em],
            pending := cfg.pending,
            pc := Function.update cfg.pc (redAgent s) (some (.ready (.red (.storeWH tok 0 sh)))) }
          have hput_ne : ∀ q : Addr, q.region ≠ "recv_x" → mem1.cell q = cfg.mem.cell q :=
            fun q hq => putCell_ne_region cfg.mem (MemCell.real acc) hq
          have htokEq : (toProtocolState cap R cfg).tok s = tok := by
            simp [toProtocolState, atPC, redTokOfCursor, recvOut]
          have haccSome : (toProtocolState cap R cfg).acc s = some (fun _ => acc) := by
            simp [toProtocolState, atPC, redAccOfCursor, recvOut]
          have hStep : Parametric.Step R cap hcap off (toProtocolState cap R cfg) (toProtocolState cap R cfg') := by
            have hstep0 := Parametric.Step.commit (R := R) (cap := cap) (hcap := hcap) (off := off)
              (toProtocolState cap R cfg) s ⟨tok, ht⟩ htokEq (fun _ => acc) haccSome
            have heq : toProtocolState cap R cfg' =
                { toProtocolState cap R cfg with
                  out := Function.update (toProtocolState cap R cfg).out s
                    (Function.update ((toProtocolState cap R cfg).out s) ⟨tok, ht⟩ (fun _ => acc))
                  warpHead := fun c => if c.1 = s then
                    nextHead ((toProtocolState cap R cfg).sendHead s ⟨tok, ht⟩ c.2)
                    else (toProtocolState cap R cfg).warpHead c
                  tok := Function.update (toProtocolState cap R cfg).tok s (tok + 1)
                  acc := Function.update (toProtocolState cap R cfg).acc s none } := by
              refine paramState_eq ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_
              all_goals dsimp only [toProtocolState]
              · funext s' t' d'; exact congrArg readIntCell (hput_ne _ (by simp [sendHeadAddr]))
              · funext d' i' _; exact congrArg readRealCell (hput_ne _ (by simp [xAddr]))
              · funext ⟨s', d'⟩ m' _; exact congrArg readRealCell (hput_ne _ (by simp [channelSlot]))
              · funext ⟨s', d'⟩; simp [cfg', Function.update_of_ne (sender_ne_red s' d' s)]
              · funext ⟨s', d'⟩; exact congrArg readNatCell (hput_ne _ (by simp [channelTail]))
              · funext ⟨s', d'⟩
                simp only [cfg', Function.update_of_ne (coord_ne_red s' d' s)]
                exact coordSharedTailOfCursor_mem_eq (hput_ne _ (by simp [sharedTail]))
              · funext ⟨s', d'⟩
                by_cases hs : s' = s
                · subst hs
                  simp [cfg', redWarpHeadOfCursor, inv.mem_sh s' ⟨tok, ht⟩ d', hsh d']
                · have hne : redAgent s' ≠ redAgent s := fun hc => hs (redAgent_inj hc)
                  simp only [cfg', Function.update_of_ne hne, hs, ↓reduceIte]
                  exact redWarpHeadOfCursor_mem_eq (hput_ne _ (by simp [warpHead]))
              · funext ⟨s', d'⟩
                simp only [cfg', Function.update_of_ne (coord_ne_red s' d' s)]
                exact coordHeadOfCursor_mem_eq (hput_ne _ (by simp [channelHead]))
              · funext s'
                by_cases hs : s' = s
                · subst hs; simp [cfg', redTokOfCursor]
                · have hne : redAgent s' ≠ redAgent s := fun hc => hs (redAgent_inj hc)
                  simp [cfg', Function.update_of_ne hne, Function.update_of_ne hs]
              · funext s'
                by_cases hs : s' = s
                · subst hs; simp [cfg', redAccOfCursor]
                · have hne : redAgent s' ≠ redAgent s := fun hc => hs (redAgent_inj hc)
                  simp [cfg', Function.update_of_ne hne, Function.update_of_ne hs]
              · funext s' t' ⟨⟩
                by_cases hs : s' = s
                · subst hs
                  simp only [Function.update_self]
                  by_cases ht' : t' = ⟨tok, ht⟩
                  · subst ht'; simp [cfg', mem1, pOut]
                  · rw [Function.update_of_ne ht']
                    have hne : recvOut s'.val t'.val ≠ pOut := by
                      intro he; simp only [recvOut, pOut, Addr.mk.injEq] at he
                      exact ht' (Fin.ext he.2.2)
                    simp [cfg', mem1, DistState.cell_putCell_ne _ hne]
                · rw [Function.update_of_ne hs]
                  have hne : recvOut s'.val t'.val ≠ pOut := by
                    intro he; simp only [recvOut, pOut, Addr.mk.injEq, Space.global.injEq] at he
                    exact hs (Fin.ext he.1)
                  simp [cfg', mem1, DistState.cell_putCell_ne _ hne]
            exact heq ▸ hstep0
          have hwrEq : ∀ c, (toProtocolState cap R cfg').written c = (toProtocolState cap R cfg).written c :=
            fun ⟨s', d'⟩ => by simp [toProtocolState, cfg', Function.update_of_ne (sender_ne_red s' d' s)]
          have htEq : ∀ c, (toProtocolState cap R cfg').tail c = (toProtocolState cap R cfg).tail c :=
            fun c => by simp [toProtocolState, cfg', hput_ne (channelTail c.1.val c.2.val) (by simp [channelTail])]
          change (toProtocolState cap R cfg' = toProtocolState cap R cfg ∨
            Parametric.Step R cap hcap off (toProtocolState cap R cfg) (toProtocolState cap R cfg')) ∧
            ExecInv n T cap hcap R off back hr cp σ₀ cfg'
          refine ⟨Or.inr hStep, { inv with
            protoReach := inv.protoReach.tail hStep
            other_none := fun b hb => by
              have hne : b ≠ redAgent s := by intro hc; subst hc; simp at hb
              simpa [cfg', Function.update_of_ne hne] using inv.other_none b hb
            no_init := fun x hx b tr => by
              rcases List.mem_append.mp hx with hx | hx
              · exact inv.no_init x hx b tr
              · simp at hx; subst hx; simp [Occurrence.event?]
            mem_x := fun d' i => by rw [hput_ne _ (by simp [xAddr])]; exact inv.mem_x d' i
            mem_sh := fun s' t' d' => by rw [hput_ne _ (by simp [sendHeadAddr])]; exact inv.mem_sh s' t' d'
            mem_tail := fun s' d' => by rw [hput_ne _ (by simp [channelTail])]; exact inv.mem_tail s' d'
            mem_head := fun s' d' => by rw [hput_ne _ (by simp [channelHead])]; exact inv.mem_head s' d'
            mem_st := fun s' d' => by rw [hput_ne _ (by simp [sharedTail])]; exact inv.mem_st s' d'
            mem_wh := fun s' d' => by rw [hput_ne _ (by simp [warpHead])]; exact inv.mem_wh s' d'
            sender := fun s' d' => by
              simpa [SenderPCInv, cfg', Function.update_of_ne (sender_ne_red s' d' s), hwrEq, htEq,
                hput_ne (channelHead s'.val d'.val) (by simp [channelHead])] using inv.sender s' d'
            coord := fun s' d' => by
              simpa [CoordPCInv, cfg', Function.update_of_ne (coord_ne_red s' d' s),
                hput_ne (sharedTail s'.val d'.val) (by simp [sharedTail]), hput_ne (channelHead s'.val d'.val) (by simp [channelHead])] using inv.coord s' d'
            red := fun s' => ?_ }⟩
          · by_cases hs : s' = s
            · subst hs
              refine Or.inr ⟨.storeWH tok 0 sh, Or.inl (by simp [cfg']),
                ht, Nat.lt_of_le_of_lt (Nat.zero_le s'.val) s'.isLt, hsh,
                fun _ hlt' => by omega, fun d' _ => ?_⟩
              rw [show cfg'.mem.cell (warpHead s'.val d'.val) = cfg.mem.cell (warpHead s'.val d'.val) from
                hput_ne _ (by simp [warpHead]), hw d']
              simpa [htokEq] using hpi.warp s' d'
            · have hne : redAgent s' ≠ redAgent s := fun hc => hs (redAgent_inj hc)
              have hwhNe : ∀ d' : Fin n, (toProtocolState cap R cfg').warpHead (s', d') =
                  (toProtocolState cap R cfg).warpHead (s', d') := fun d' => by
                simp only [toProtocolState, cfg', Function.update_of_ne hne]
                exact redWarpHeadOfCursor_mem_eq (hput_ne _ (by simp [warpHead]))
              simpa [RedPCInv, cfg', Function.update_of_ne hne, hwhNe,
                (fun d' : Fin n => hput_ne (warpHead s'.val d'.val) (by simp [warpHead])), (fun d' : Fin n => hput_ne (sharedTail s'.val d'.val) (by simp [sharedTail]))] using inv.red s'
      | storeWH tok d sh =>
        simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
        obtain ⟨rfl, rfl, rfl⟩ := hpc
        obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
        cases hfire with
        | store =>
          dsimp only at *
          obtain ⟨ht, hd, hsh, hlt', hge'⟩ := hph
          let pWH := warpHead s.val d
          let mem1 := cfg.mem.putCell pWH (.of .nat (nextHead (sh d)))
          let nextPC : S4PC :=
            if d + 1 < n then .red (.storeWH tok (d + 1) sh) else .red (.loadSH (tok + 1) 0 0 (fun _ => 0))
          let em : Emission := ⟨redAgent s,
            .access .store pWH (if cp then .plain else .atomic .cta .release),
            .store (.of .nat (nextHead (sh d)))⟩
          let cfg' : Config S4PC := {
            mem := mem1, history := cfg.history ++ [.issued (redAgent s) em],
            pending := cfg.pending,
            pc := Function.update cfg.pc (redAgent s) (some (.ready nextPC)) }
          have hput_ne : ∀ q : Addr, q.region ≠ "warp_channel_head_idx" → mem1.cell q = cfg.mem.cell q :=
            fun q hq => putCell_ne_region cfg.mem (.of .nat (nextHead (sh d))) hq
          have hstEq : toProtocolState cap R cfg' = toProtocolState cap R cfg := by
            refine paramState_eq ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_
            all_goals dsimp only [toProtocolState]
            · funext s' t' d'; exact congrArg readIntCell (hput_ne _ (by simp [sendHeadAddr]))
            · funext d' i' _; exact congrArg readRealCell (hput_ne _ (by simp [xAddr]))
            · funext ⟨s', d'⟩ m' _; exact congrArg readRealCell (hput_ne _ (by simp [channelSlot]))
            · funext ⟨s', d'⟩; simp [cfg', Function.update_of_ne (sender_ne_red s' d' s)]
            · funext ⟨s', d'⟩; exact congrArg readNatCell (hput_ne _ (by simp [channelTail]))
            · funext ⟨s', d'⟩
              simp only [cfg', Function.update_of_ne (coord_ne_red s' d' s)]
              exact coordSharedTailOfCursor_mem_eq (hput_ne _ (by simp [sharedTail]))
            · funext ⟨s', d'⟩
              by_cases hs : s' = s
              · subst hs
                simp only [cfg', Function.update_self, atPC, nextPC]
                by_cases hdn : d + 1 < n
                · simp [hdn, redWarpHeadOfCursor, warpHead]
                · simp only [hdn, ↓reduceIte, redWarpHeadOfCursor, warpHead]
                  by_cases hde : d'.val = d
                  · simp [hde, mem1, pWH, warpHead]
                  · have hneP : warpHead s'.val d'.val ≠ pWH := by
                      intro he; simp only [warpHead, pWH, Addr.mk.injEq] at he; exact hde he.2.2
                    have hneP' : (⟨.shared (recvCta s'.val), "warp_channel_head_idx", d⟩ : Addr) ≠
                        ⟨.shared (recvCta s'.val), "warp_channel_head_idx", d'.val⟩ :=
                      fun he => hneP he.symm
                    simp only [hneP', ↓reduceIte]
                    have hmc : mem1.cell (warpHead s'.val d'.val) = cfg.mem.cell (warpHead s'.val d'.val) :=
                      DistState.cell_putCell_ne _ hneP _
                    simp only [warpHead] at hmc; rw [hmc]
              · have hne : redAgent s' ≠ redAgent s := fun hc => hs (redAgent_inj hc)
                have hneP : warpHead s'.val d'.val ≠ pWH := by
                  intro he; simp only [warpHead, pWH, recvCta, Addr.mk.injEq, Space.shared.injEq,
                    Cta.mk.injEq] at he
                  exact hs (Fin.ext he.1.1)
                simp only [cfg', Function.update_of_ne hne]
                exact redWarpHeadOfCursor_mem_eq (DistState.cell_putCell_ne _ hneP _)
            · funext ⟨s', d'⟩
              simp only [cfg', Function.update_of_ne (coord_ne_red s' d' s)]
              exact coordHeadOfCursor_mem_eq (hput_ne _ (by simp [channelHead]))
            · funext s'
              by_cases hs : s' = s
              · subst hs; simp only [cfg', Function.update_self, atPC, nextPC]
                split_ifs <;> simp [redTokOfCursor, warpHead]
              · have hne : redAgent s' ≠ redAgent s := fun hc => hs (redAgent_inj hc)
                simp [cfg', Function.update_of_ne hne]
            · funext s'
              by_cases hs : s' = s
              · subst hs; simp only [cfg', Function.update_self, atPC, nextPC]
                split_ifs <;> simp [redAccOfCursor, warpHead]
              · have hne : redAgent s' ≠ redAgent s := fun hc => hs (redAgent_inj hc)
                simp [cfg', Function.update_of_ne hne]
            · funext s' t' _; exact congrArg readRealCell (hput_ne _ (by simp [recvOut]))
          have hltNext : ∀ d' : Fin n, d'.val < d + 1 →
              readNatCell (mem1.cell (warpHead s.val d'.val)) = nextHead (sh d'.val) := by
            intro d' hdlt
            by_cases hde : d'.val = d
            · rw [hde]; simp [mem1, pWH, warpHead]
            · have hneP : warpHead s.val d'.val ≠ pWH := by
                intro he; simp only [warpHead, pWH, Addr.mk.injEq] at he; exact hde he.2.2
              rw [DistState.cell_putCell_ne _ hneP]; exact hlt' d' (by omega)
          change (toProtocolState cap R cfg' = toProtocolState cap R cfg ∨
            Parametric.Step R cap hcap off (toProtocolState cap R cfg) (toProtocolState cap R cfg')) ∧
            ExecInv n T cap hcap R off back hr cp σ₀ cfg'
          refine ⟨Or.inl hstEq, { inv with
            protoReach := hstEq ▸ inv.protoReach
            other_none := fun b hb => by
              have hne : b ≠ redAgent s := by intro hc; subst hc; simp at hb
              simpa [cfg', Function.update_of_ne hne] using inv.other_none b hb
            no_init := fun x hx b tr => by
              rcases List.mem_append.mp hx with hx | hx
              · exact inv.no_init x hx b tr
              · simp at hx; subst hx; simp [Occurrence.event?]
            mem_x := fun d' i => by rw [hput_ne _ (by simp [xAddr])]; exact inv.mem_x d' i
            mem_sh := fun s' t' d' => by rw [hput_ne _ (by simp [sendHeadAddr])]; exact inv.mem_sh s' t' d'
            mem_tail := fun s' d' => by rw [hput_ne _ (by simp [channelTail])]; exact inv.mem_tail s' d'
            mem_head := fun s' d' => by rw [hput_ne _ (by simp [channelHead])]; exact inv.mem_head s' d'
            mem_st := fun s' d' => by rw [hput_ne _ (by simp [sharedTail])]; exact inv.mem_st s' d'
            mem_wh := fun s' d' => by
              by_cases hsd : (s', d') = (s, ⟨d, hd⟩)
              · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd
                exact ⟨nextHead (sh d), by simp [cfg', mem1, pWH]⟩
              · have hneP : warpHead s'.val d'.val ≠ pWH := by
                  intro he; simp only [warpHead, pWH, recvCta, Addr.mk.injEq, Space.shared.injEq,
                    Cta.mk.injEq] at he
                  exact hsd (Prod.ext (Fin.ext he.1.1) (Fin.ext he.2.2))
                rw [show cfg'.mem.cell (warpHead s'.val d'.val) = cfg.mem.cell (warpHead s'.val d'.val) from
                  DistState.cell_putCell_ne _ hneP _]
                exact inv.mem_wh s' d'
            sender := fun s' d' => by
              simpa [SenderPCInv, cfg', Function.update_of_ne (sender_ne_red s' d' s), hstEq,
                hput_ne (channelHead s'.val d'.val) (by simp [channelHead])] using inv.sender s' d'
            coord := fun s' d' => by
              simpa [CoordPCInv, cfg', Function.update_of_ne (coord_ne_red s' d' s),
                hput_ne (sharedTail s'.val d'.val) (by simp [sharedTail]), hput_ne (channelHead s'.val d'.val) (by simp [channelHead])] using inv.coord s' d'
            red := fun s' => ?_ }⟩
          · by_cases hs : s' = s
            · subst hs
              by_cases hdn : d + 1 < n
              · refine Or.inr ⟨.storeWH tok (d + 1) sh, Or.inl (by simp [cfg', nextPC, hdn]),
                  ht, hdn, hsh, hltNext, fun d' hge => ?_⟩
                have hneP : warpHead s'.val d'.val ≠ pWH := by
                  intro he; simp only [warpHead, pWH, Addr.mk.injEq] at he; omega
                rw [show cfg'.mem.cell (warpHead s'.val d'.val) = cfg.mem.cell (warpHead s'.val d'.val) from
                  DistState.cell_putCell_ne _ hneP _]
                exact hge' d' (by omega)
              · refine Or.inr ⟨.loadSH (tok + 1) 0 0 (fun _ => 0), Or.inl (by simp [cfg', nextPC, hdn]),
                  ht, fun _ => rfl, fun d' => ?_, fun _ => ⟨Nat.lt_of_le_of_lt (Nat.zero_le s'.val) s'.isLt,
                    fun _ h => by omega, fun _ h => by omega, by simp⟩⟩
                simp [toProtocolState, cfg', nextPC, hdn, redWarpHeadOfCursor]
            · have hne : redAgent s' ≠ redAgent s := fun hc => hs (redAgent_inj hc)
              have hwhC : ∀ d' : Fin n, mem1.cell (warpHead s'.val d'.val) =
                  cfg.mem.cell (warpHead s'.val d'.val) := fun d' => by
                have hneP : warpHead s'.val d'.val ≠ pWH := by
                  intro he; simp only [warpHead, pWH, recvCta, Addr.mk.injEq, Space.shared.injEq,
                    Cta.mk.injEq] at he
                  exact hs (Fin.ext he.1.1)
                exact DistState.cell_putCell_ne _ hneP _
              simpa [RedPCInv, cfg', Function.update_of_ne hne, hstEq, hwhC,
                (fun d' : Fin n => hput_ne (sharedTail s'.val d'.val) (by simp [sharedTail]))] using inv.red s'

/-- Combined step simulation and `ExecInv` preservation. -/
private theorem execInv_step (hAN : AfterNotifyS4 n T R σ₀)
    (hRL : RowLayoutS4 n T R off back σ₀) (hST : StartS4 n σ₀)
    {cfg cfg' : Config S4PC} {c : Choice}
    (inv : ExecInv n T cap hcap R off back hr cp σ₀ cfg)
    (hstep : step (LW n T cap hcap R off hr cp) cfg c cfg') :
    (toProtocolState cap R cfg' = toProtocolState cap R cfg ∨
      Parametric.Step R cap hcap off (toProtocolState cap R cfg) (toProtocolState cap R cfg')) ∧
    ExecInv n T cap hcap R off back hr cp σ₀ cfg' := by
  cases hstep with
  | segment atPC code _ _ success =>
    have ⟨heq, hinv'⟩ := execInv_segment inv atPC code success
    exact ⟨Or.inl heq, hinv'⟩
  | @fire a h t k _ _ atPC _ hgroup =>
    have hstartSome : (parametricCombineStart n a).isSome := by
      by_contra hn
      have hnone : parametricCombineStart n a = none := by
        cases hs : parametricCombineStart n a <;> simp_all
      rw [inv.other_none a hnone] at atPC; cases atPC
    rcases start_isSome_cases hstartSome with ⟨s, d, rfl⟩ | ⟨s, d, rfl⟩ | ⟨s, rfl⟩
    · exact execInv_fire_sender inv atPC hgroup
    · exact execInv_fire_coord hAN hRL hST inv atPC hgroup
    · exact execInv_fire_red hAN hRL hST inv atPC hgroup
  | deliver outstanding =>
    simp [inv.pending_nil] at outstanding

private theorem execInv_run (hAN : AfterNotifyS4 n T R σ₀)
    (hRL : RowLayoutS4 n T R off back σ₀) (hST : StartS4 n σ₀)
    {sched : Schedule} {f : Config S4PC}
    (hrun : Run (LW n T cap hcap R off hr cp) ((LW n T cap hcap R off hr cp).initial σ₀) sched f) :
    ExecInv n T cap hcap R off back hr cp σ₀ f := by
  have go : ∀ {c₁ c₂ : Config S4PC} {sc : Schedule},
      ExecInv n T cap hcap R off back hr cp σ₀ c₁ →
      Run (LW n T cap hcap R off hr cp) c₁ sc c₂ →
      ExecInv n T cap hcap R off back hr cp σ₀ c₂ := by
    intro c₁ c₂ sc hc hr'
    induction hr' with
    | nil => exact hc
    | cons st _ ih => exact ih (execInv_step hAN hRL hST hc st).2
  exact go (execInv_initial hAN hST) hrun

/-! ### Forward Simulation Theorems (`#2607` Link) -/

/-- **Step simulation theorem (`#2607` link):** every reachable S4 `step` of
`parametricCombineS4Launch` maps under `toProtocolState` either to a stutter
(`toProtocolState cfg' = toProtocolState cfg`) or to a single `Parametric.Step` in
`Parametric.lean`. -/
theorem s4_step_simulates_parametric (n T cap : Nat) (hcap : 0 < cap)
    (R : MoERouting n T) (off : Fin n → Fin n → Nat)
    (back : Fin n → RankTensor n (Fin T × Unit)) (σ₀ : DistState)
    (hAN : AfterNotifyS4 n T R σ₀) (hRL : RowLayoutS4 n T R off back σ₀) (hST : StartS4 n σ₀)
    {sched : Schedule} {cfg cfg' : Config S4PC} {c : Choice}
    (hreach : Run (parametricCombineS4Launch n T cap hcap R off)
      ((parametricCombineS4Launch n T cap hcap R off).initial σ₀) sched cfg)
    (hstep : step (parametricCombineS4Launch n T cap hcap R off) cfg c cfg') :
    toProtocolState cap R cfg' = toProtocolState cap R cfg ∨
    Parametric.Step R cap hcap off (toProtocolState cap R cfg) (toProtocolState cap R cfg') := by
  rw [parametricCombineS4Launch,
    ← parametricCombineS4TwoFlagLaunchWith_false n T cap hcap R off false true] at hreach hstep
  exact (execInv_step hAN hRL hST (execInv_run hAN hRL hST hreach) hstep).1

/-- **Run simulation theorem (`#2607` link):** every S4 `Run` of `parametricCombineS4Launch`
simulates a `Parametric.Reachable` execution in `#2607`'s `Parametric.lean`. -/
theorem s4_run_simulates_parametric (n T cap : Nat) (hcap : 0 < cap)
    (R : MoERouting n T) (off : Fin n → Fin n → Nat)
    (back : Fin n → RankTensor n (Fin T × Unit)) (σ₀ : DistState)
    (hAN : AfterNotifyS4 n T R σ₀) (hRL : RowLayoutS4 n T R off back σ₀) (hST : StartS4 n σ₀)
    {sched : Schedule} {f : Config S4PC}
    (hrun : Run (parametricCombineS4Launch n T cap hcap R off)
      ((parametricCombineS4Launch n T cap hcap R off).initial σ₀) sched f) :
    Parametric.Reachable R cap hcap off
      (toProtocolState cap R ((parametricCombineS4Launch n T cap hcap R off).initial σ₀))
      (toProtocolState cap R f) := by
  rw [parametricCombineS4Launch,
    ← parametricCombineS4TwoFlagLaunchWith_false n T cap hcap R off false true] at hrun ⊢
  exact (execInv_run hAN hRL hST hrun).protoReach

/-- Every `Complete` S4 configuration maps under `toProtocolState` to a `Parametric.Complete`
protocol state. -/
theorem s4_complete_toProtocolState (n T cap : Nat) (R : MoERouting n T) {f : Config S4PC}
    (hdone : Complete f) :
    Parametric.Complete (toProtocolState cap R f) := by
  intro s
  simp [toProtocolState, hdone.1 (redAgent s), redTokOfCursor, redAccOfCursor]

/-! ### Fault-Freedom (`¬ Fault`) and Liveness (`CanCompleteFromEveryPrefix`) -/

private theorem accessible_global_symm (a : Agent) (r : Nat) (reg : VeriTile.Triton.RegionName)
    (off : Nat) : AccessibleAt (fun _ => true) a ⟨.global r, reg, off⟩ :=
  ⟨accessible_global a r, Or.inr rfl⟩

private theorem accessible_shared_same_cta {a : Agent} {c : Cta} (hcta : a.cta? = some c)
    (reg : VeriTile.Triton.RegionName) (off : Nat) :
    AccessibleAt (fun _ => true) a ⟨.shared c, reg, off⟩ :=
  ⟨accessible_shared_iff.mpr hcta, trivial⟩

private theorem execInv_noFault {cfg : Config S4PC}
    (inv : ExecInv n T cap hcap R off back hr cp σ₀ cfg) :
    ¬ Fault (LW n T cap hcap R off hr cp) cfg := by
  have hnf := no_inFlight_of_no_init inv.no_init
  have hpend := inv.pending_nil
  rintro (⟨a, cur, atPC, hno, hbad⟩ | ⟨o, ho, _⟩)
  · cases cur with
    | ready pc =>
      apply hno
      refine ⟨_, step.segment atPC rfl rfl (fun p hp => by
        simp [LW, parametricCombineS4TwoFlagLaunchWith, parametricCombineProgramWithCta, idleSegment] at hp) rfl⟩
    | waiting h t kcont =>
      have hstartSome : (parametricCombineStart n a).isSome := by
        by_contra hn
        have hnone : parametricCombineStart n a = none := by
          cases hs : parametricCombineStart n a <;> simp_all
        rw [inv.other_none a hnone] at atPC; cases atPC
      have fireOrBlockWait : ∀ (p : Addr) (target : Nat) (m : Mode) (v0 : Nat),
          h = ⟨a, .wait (.word p) .ge target m, .noValue⟩ → t = [] →
          AccessibleAt (fun _ => true) a p →
          cfg.mem.cell p = .of .nat v0 → False := by
        intro p target m v0 hh ht hacc hcell
        subst hh; subst ht
        have hevAcc : (Event.wait (.word p) .ge target m).AccessibleBy (fun _ => true) a := by
          intro kd q mo hm; simp [Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact hacc
        by_cases hge : target ≤ v0
        · apply hno
          refine ⟨_, step.fire atPC (fun x hx => by simp at hx; subst hx; exact agent_within_self a)
            (.cons hevAcc (fun _ q _ _ => hnf q) (by simp [PendingFence, hpend])
              (Fire.wait a (.word p) .ge target m v0 (by simp [Machine.count?, hcell]) hge) (.nil _))⟩
        · apply hbad
          refine ⟨fun x hx => by simp at hx; subst hx; exact agent_within_self a,
            [], _, [], cfg.toMachine, [], rfl, .nil _, hevAcc, fun _ q _ _ => hnf q,
            Or.inr ⟨.word p, .ge, target, m, v0, rfl, rfl, by simp [Machine.count?, hcell], hge⟩⟩
      have fireLoad : ∀ (p : Addr) (m : Mode),
          h = ⟨a, .access .load p m, .noValue⟩ → t = [] →
          AccessibleAt (fun _ => true) a p → False := by
        intro p m hh ht hacc
        subst hh; subst ht
        have hevAcc : (Event.access .load p m).AccessibleBy (fun _ => true) a := by
          intro kd q mo hm; simp [Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact hacc
        apply hno
        exact ⟨_, step.fire atPC (fun x hx => by simp at hx; subst hx; exact agent_within_self a)
          (.cons hevAcc (fun _ q _ _ => hnf q) (by simp [PendingFence, hpend])
            (Fire.load a p m) (.nil _))⟩
      have fireStore : ∀ (p : Addr) (m : Mode) (v : MemCell),
          h = ⟨a, .access .store p m, .store v⟩ → t = [] →
          AccessibleAt (fun _ => true) a p → False := by
        intro p m v hh ht hacc
        subst hh; subst ht
        have hevAcc : (Event.access .store p m).AccessibleBy (fun _ => true) a := by
          intro kd q mo hm; simp [Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact hacc
        apply hno
        exact ⟨_, step.fire atPC (fun x hx => by simp at hx; subst hx; exact agent_within_self a)
          (.cons hevAcc (fun _ q _ _ => hnf q) (by simp [PendingFence, hpend])
            (Fire.store a p m v) (.nil _))⟩
      rcases start_isSome_cases hstartSome with ⟨s, d, rfl⟩ | ⟨s, d, rfl⟩ | ⟨s, rfl⟩
      · rcases inv.sender s d with ⟨hnone, _⟩ | ⟨k, ph, hpc, _, _⟩
        · rw [atPC] at hnone; cases hnone
        · rcases hpc with hpc | ⟨hpc, hlt⟩
          · rw [atPC] at hpc; cases hpc
          · rw [atPC] at hpc; unfold senderNext at hpc; simp only [hlt, ↓reduceIte] at hpc
            cases ph with
            | waitRoom =>
              simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
              obtain ⟨rfl, rfl, _⟩ := hpc
              obtain ⟨v0, hv0⟩ := inv.mem_head s d
              exact fireOrBlockWait _ _ _ v0 rfl rfl (accessible_global_symm _ _ _ _) hv0
            | loadX =>
              simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
              obtain ⟨rfl, rfl, _⟩ := hpc
              exact fireLoad _ _ rfl rfl (accessible_global_symm _ _ _ _)
            | storeSlot val =>
              simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
              obtain ⟨rfl, rfl, _⟩ := hpc
              exact fireStore _ _ _ rfl rfl (accessible_global_symm _ _ _ _)
            | pubTail =>
              simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
              obtain ⟨rfl, rfl, _⟩ := hpc
              exact fireStore _ _ _ rfl rfl (accessible_global_symm _ _ _ _)
      · rcases inv.coord s d with ⟨hnone, _⟩ | ⟨ph, hpc, _⟩
        · rw [atPC] at hnone; cases hnone
        · rcases hpc with hpc | ⟨hpc, hlt⟩
          · rw [atPC] at hpc; cases hpc
          · rw [atPC] at hpc; unfold coordNextWithCta at hpc
            cases ph with
            | waitTail cur =>
              simp only [hlt, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
              obtain ⟨rfl, rfl, _⟩ := hpc
              obtain ⟨v0, hv0⟩ := inv.mem_tail s d
              exact fireOrBlockWait _ _ _ v0 rfl rfl (accessible_global_symm _ _ _ _) hv0
            | pubShared cur newTail =>
              simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
              obtain ⟨rfl, rfl, _⟩ := hpc
              exact fireStore _ _ _ rfl rfl (accessible_shared_same_cta rfl _ _)
            | waitWarpHead newTail =>
              simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
              obtain ⟨rfl, rfl, _⟩ := hpc
              obtain ⟨v0, hv0⟩ := inv.mem_wh s d
              exact fireOrBlockWait _ _ _ v0 rfl rfl (accessible_shared_same_cta rfl _ _) hv0
            | pubHead newTail =>
              simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
              obtain ⟨rfl, rfl, _⟩ := hpc
              exact fireStore _ _ _ rfl rfl (accessible_global_symm _ _ _ _)
      · rcases inv.red s with ⟨hnone, _⟩ | ⟨ph, hpc, hph⟩
        · rw [atPC] at hnone; cases hnone
        · rcases hpc with hpc | ⟨hpc, hlt⟩
          · rw [atPC] at hpc; cases hpc
          · rw [atPC] at hpc; unfold redNextWithCta at hpc
            cases ph with
            | loadSH tok d acc sh =>
              simp only [hlt, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
              obtain ⟨rfl, rfl, _⟩ := hpc
              exact fireLoad _ _ rfl rfl (accessible_global_symm _ _ _ _)
            | waitST tok d acc sh e =>
              simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
              obtain ⟨rfl, rfl, _⟩ := hpc
              obtain ⟨_, _, hd, _⟩ := hph
              obtain ⟨v0, hv0⟩ := inv.mem_st s ⟨d, hd⟩
              exact fireOrBlockWait _ _ _ v0 rfl rfl (accessible_shared_same_cta rfl _ _) hv0
            | loadSlot tok d acc sh e =>
              simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
              obtain ⟨rfl, rfl, _⟩ := hpc
              exact fireLoad _ _ rfl rfl (accessible_global_symm _ _ _ _)
            | storeOut tok acc sh =>
              simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
              obtain ⟨rfl, rfl, _⟩ := hpc
              exact fireStore _ _ _ rfl rfl (accessible_global_symm _ _ _ _)
            | storeWH tok d sh =>
              simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
              obtain ⟨rfl, rfl, _⟩ := hpc
              exact fireStore _ _ _ rfl rfl (accessible_shared_same_cta rfl _ _)
  · rw [hpend] at ho; cases ho

/-- Every reachable configuration of `parametricCombineS4Launch` is fault-free (`¬ Fault`). -/
theorem parametricCombineS4_noFault (n T cap : Nat) (hcap : 0 < cap)
    (R : MoERouting n T) (off : Fin n → Fin n → Nat)
    (back : Fin n → RankTensor n (Fin T × Unit)) (σ₀ : DistState)
    (hAN : AfterNotifyS4 n T R σ₀) (hRL : RowLayoutS4 n T R off back σ₀) (hST : StartS4 n σ₀) :
    ∀ sched f, Run (parametricCombineS4Launch n T cap hcap R off)
      ((parametricCombineS4Launch n T cap hcap R off).initial σ₀) sched f →
      ¬ Fault (parametricCombineS4Launch n T cap hcap R off) f := by
  rw [parametricCombineS4Launch,
    ← parametricCombineS4TwoFlagLaunchWith_false n T cap hcap R off false true]
  exact fun _ _ hrun => execInv_noFault (execInv_run hAN hRL hST hrun)

/-! ### Remaining-Step Measure and `CanCompleteFromEveryPrefix` -/

private def senderPhaseRem (C k : Nat) : SenderPhase → Nat
  | .waitRoom => 4 * (C - k)
  | .loadX => 4 * (C - k) - 1
  | .storeSlot _ => 4 * (C - k) - 2
  | .pubTail => 4 * (C - k) - 3

private def senderCursorRem (C : Nat) : Option (Cursor S4PC) → Nat
  | none => 0
  | some (.ready (.sender k ph)) => 2 * senderPhaseRem C k ph + 1
  | some (.waiting _ _ kcont) =>
    match kcont [none] with
    | .sender k .loadX => 2 * (4 * (C - k))
    | .sender k (.storeSlot _) => 2 * (4 * (C - k) - 1)
    | .sender k .pubTail => 2 * (4 * (C - k) - 2)
    | .sender k' .waitRoom => 2 * (4 * (C - (k' - 1)) - 3)
    | _ => 0
  | _ => 0

private def coordPhaseRem (C : Nat) : CoordPhase → Nat
  | .waitTail cur => 4 * (C - cur)
  | .pubShared _ newTail => 4 * (C - newTail) + 3
  | .waitWarpHead newTail => 4 * (C - newTail) + 2
  | .pubHead newTail => 4 * (C - newTail) + 1

private def coordCursorRem (C : Nat) : Option (Cursor S4PC) → Nat
  | none => 0
  | some (.ready (.coord ph)) => 2 * coordPhaseRem C ph + 1
  | some (.waiting ⟨_, ev, dat⟩ _ kcont) =>
    match ev with
    | .wait (.word p) _ target _ =>
      if p.region.name = "channel_tail_idx" then
        2 * (4 * (C - (target - 1)))
      else
        2 * (4 * (C - target) + 2)
    | .access .store p _ =>
      let newTail := match dat with | .store v => readNatCell v | _ => 0
      if p.region.name = "shared_channel_tail_idx" then
        2 * (4 * (C - newTail) + 3)
      else
        2 * (4 * (C - newTail) + 1)
    | _ => 0
  | _ => 0

private def redPhaseRem (n T : Nat) : RedPhase → Nat
  | .loadSH t d _ _ => if t < T then (T - 1 - t) * (4 * n + 1) + 3 * (n - 1 - d) + n + 4 else 0
  | .waitST t d _ _ _ => (T - 1 - t) * (4 * n + 1) + 3 * (n - 1 - d) + n + 3
  | .loadSlot t d _ _ _ => (T - 1 - t) * (4 * n + 1) + 3 * (n - 1 - d) + n + 2
  | .storeOut t _ _ => (T - 1 - t) * (4 * n + 1) + n + 1
  | .storeWH t d _ => (T - 1 - t) * (4 * n + 1) + (n - d)

private def redCursorRem (n T cap : Nat) : Option (Cursor S4PC) → Nat
  | none => 0
  | some (.ready (.red ph)) => 2 * redPhaseRem n T ph + 1
  | some (.waiting ⟨_, ev, _⟩ _ kcont) =>
    match ev with
    | .access .load p _ =>
      if p.region.name = "send_head" then
        2 * redPhaseRem n T (.loadSH (p.offset / n) (p.offset % n) 0 (fun _ => 0))
      else
        let t := match kcont [none] with
          | .red (.loadSH t _ _ _) => t | .red (.storeOut t _ _) => t | _ => 0
        2 * redPhaseRem n T (.loadSlot t (p.offset / cap) 0 (fun _ => 0) 0)
    | .wait _ _ _ _ =>
      match kcont [none] with
      | .red (.loadSlot t d _ _ _) => 2 * redPhaseRem n T (.waitST t d 0 (fun _ => 0) 0)
      | _ => 0
    | .access .store p _ =>
      if p.region.name = "recv_x" then
        2 * redPhaseRem n T (.storeOut p.offset 0 (fun _ => 0))
      else
        let t := match kcont [none] with
          | .red (.storeWH t _ _) => t | .red (.loadSH t' _ _ _) => t' - 1 | _ => 0
        2 * redPhaseRem n T (.storeWH t p.offset (fun _ => 0))
    | _ => 0
  | _ => 0

private def totalRem (n T cap : Nat) (R : MoERouting n T) (cfg : Config S4PC) : Nat :=
  (∑ s : Fin n, ∑ d : Fin n, senderCursorRem (count R s d) (cfg.pc (senderAgent s d))) +
  (∑ s : Fin n, ∑ d : Fin n, coordCursorRem (count R s d) (cfg.pc (coordAgent s d))) +
  (∑ s : Fin n, redCursorRem n T cap (cfg.pc (redAgent s)))

private theorem finset_sum_lt_update {α : Type} [Fintype α] [DecidableEq α] (f g : α → Nat) (i : α)
    (same : ∀ j, j ≠ i → f j = g j) (lt : f i < g i) : ∑ j, f j < ∑ j, g j :=
  Finset.sum_lt_sum (fun j _ => by
    by_cases h : j = i
    · subst h; exact lt.le
    · exact (same j h).le) ⟨i, Finset.mem_univ _, lt⟩

private theorem totalRem_step_lt (hAN : AfterNotifyS4 n T R σ₀)
    (hRL : RowLayoutS4 n T R off back σ₀) (hST : StartS4 n σ₀)
    {cfg cfg' : Config S4PC} {c : Choice}
    (inv : ExecInv n T cap hcap R off back hr cp σ₀ cfg)
    (hstep : step (LW n T cap hcap R off hr cp) cfg c cfg') :
    totalRem n T cap R cfg' < totalRem n T cap R cfg := by
  have hltSender : ∀ (s d : Fin n) (cur' : Option (Cursor S4PC)),
      cfg'.pc = Function.update cfg.pc (senderAgent s d) cur' →
      senderCursorRem (count R s d) cur' < senderCursorRem (count R s d) (cfg.pc (senderAgent s d)) →
      totalRem n T cap R cfg' < totalRem n T cap R cfg := by
    intro s d cur' hpcEq hlt
    unfold totalRem
    have h2 : (∑ s' : Fin n, ∑ d' : Fin n, coordCursorRem (count R s' d') (cfg'.pc (coordAgent s' d'))) =
        (∑ s' : Fin n, ∑ d' : Fin n, coordCursorRem (count R s' d') (cfg.pc (coordAgent s' d'))) := by
      refine Finset.sum_congr rfl fun s' _ => Finset.sum_congr rfl fun d' _ => ?_
      rw [hpcEq, Function.update_of_ne (sender_ne_coord s d s' d').symm]
    have h3 : (∑ s' : Fin n, redCursorRem n T cap (cfg'.pc (redAgent s'))) =
        (∑ s' : Fin n, redCursorRem n T cap (cfg.pc (redAgent s'))) := by
      refine Finset.sum_congr rfl fun s' _ => ?_
      rw [hpcEq, Function.update_of_ne (sender_ne_red s d s').symm]
    rw [h2, h3]
    apply Nat.add_lt_add_right
    apply Nat.add_lt_add_right
    apply finset_sum_lt_update _ _ s
    · intro s' hs'
      refine Finset.sum_congr rfl fun d' _ => ?_
      have hne : senderAgent s' d' ≠ senderAgent s d := fun e => hs' (senderAgent_inj e).1
      rw [hpcEq, Function.update_of_ne hne]
    · apply finset_sum_lt_update _ _ d
      · intro d' hd'
        have hne : senderAgent s d' ≠ senderAgent s d := fun e => hd' (senderAgent_inj e).2
        rw [hpcEq, Function.update_of_ne hne]
      · rw [hpcEq, Function.update_self]; exact hlt
  have hltCoord : ∀ (s d : Fin n) (cur' : Option (Cursor S4PC)),
      cfg'.pc = Function.update cfg.pc (coordAgent s d) cur' →
      coordCursorRem (count R s d) cur' < coordCursorRem (count R s d) (cfg.pc (coordAgent s d)) →
      totalRem n T cap R cfg' < totalRem n T cap R cfg := by
    intro s d cur' hpcEq hlt
    unfold totalRem
    have h1 : (∑ s' : Fin n, ∑ d' : Fin n, senderCursorRem (count R s' d') (cfg'.pc (senderAgent s' d'))) =
        (∑ s' : Fin n, ∑ d' : Fin n, senderCursorRem (count R s' d') (cfg.pc (senderAgent s' d'))) := by
      refine Finset.sum_congr rfl fun s' _ => Finset.sum_congr rfl fun d' _ => ?_
      rw [hpcEq, Function.update_of_ne (sender_ne_coord s' d' s d)]
    have h3 : (∑ s' : Fin n, redCursorRem n T cap (cfg'.pc (redAgent s'))) =
        (∑ s' : Fin n, redCursorRem n T cap (cfg.pc (redAgent s'))) := by
      refine Finset.sum_congr rfl fun s' _ => ?_
      rw [hpcEq, Function.update_of_ne (coord_ne_red s d s').symm]
    rw [h1, h3]
    apply Nat.add_lt_add_right
    apply Nat.add_lt_add_left
    apply finset_sum_lt_update _ _ s
    · intro s' hs'
      refine Finset.sum_congr rfl fun d' _ => ?_
      have hne : coordAgent s' d' ≠ coordAgent s d := fun e => hs' (coordAgent_inj e).1
      rw [hpcEq, Function.update_of_ne hne]
    · apply finset_sum_lt_update _ _ d
      · intro d' hd'
        have hne : coordAgent s d' ≠ coordAgent s d := fun e => hd' (coordAgent_inj e).2
        rw [hpcEq, Function.update_of_ne hne]
      · rw [hpcEq, Function.update_self]; exact hlt
  have hltRed : ∀ (s : Fin n) (cur' : Option (Cursor S4PC)),
      cfg'.pc = Function.update cfg.pc (redAgent s) cur' →
      redCursorRem n T cap cur' < redCursorRem n T cap (cfg.pc (redAgent s)) →
      totalRem n T cap R cfg' < totalRem n T cap R cfg := by
    intro s cur' hpcEq hlt
    unfold totalRem
    have h1 : (∑ s' : Fin n, ∑ d' : Fin n, senderCursorRem (count R s' d') (cfg'.pc (senderAgent s' d'))) =
        (∑ s' : Fin n, ∑ d' : Fin n, senderCursorRem (count R s' d') (cfg.pc (senderAgent s' d'))) := by
      refine Finset.sum_congr rfl fun s' _ => Finset.sum_congr rfl fun d' _ => ?_
      rw [hpcEq, Function.update_of_ne (sender_ne_red s' d' s)]
    have h2 : (∑ s' : Fin n, ∑ d' : Fin n, coordCursorRem (count R s' d') (cfg'.pc (coordAgent s' d'))) =
        (∑ s' : Fin n, ∑ d' : Fin n, coordCursorRem (count R s' d') (cfg.pc (coordAgent s' d'))) := by
      refine Finset.sum_congr rfl fun s' _ => Finset.sum_congr rfl fun d' _ => ?_
      rw [hpcEq, Function.update_of_ne (coord_ne_red s' d' s)]
    rw [h1, h2]
    apply Nat.add_lt_add_left
    apply finset_sum_lt_update _ _ s
    · intro s' hs'
      have hne : redAgent s' ≠ redAgent s := fun e => hs' (redAgent_inj e)
      rw [hpcEq, Function.update_of_ne hne]
    · rw [hpcEq, Function.update_self]; exact hlt
  cases hstep with
  | @segment a pc seg mem atPC _ _ _ _ =>
    have hstartSome : (parametricCombineStart n a).isSome := by
      by_contra hn
      have hnone : parametricCombineStart n a = none := by
        cases hs : parametricCombineStart n a <;> simp_all
      rw [inv.other_none a hnone] at atPC; cases atPC
    rcases start_isSome_cases hstartSome with ⟨s, d, rfl⟩ | ⟨s, d, rfl⟩ | ⟨s, rfl⟩
    · apply hltSender s d _ rfl
      rcases inv.sender s d with ⟨hnone, _⟩ | ⟨k, ph, hpc, _, _⟩
      · rw [atPC] at hnone; cases hnone
      · rcases hpc with hpc | ⟨hpc, _⟩
        · rw [atPC] at hpc; cases hpc
          simp only [LW, parametricCombineS4TwoFlagLaunchWith, program_next_sender_withCta, atPC]
          unfold senderNext
          by_cases hlt : k < count R s d
          · cases ph <;> simp [hlt, Next.cursor, senderCursorRem, senderPhaseRem]
          · simp [hlt, Next.cursor, senderCursorRem]
        · exact absurd (hpc.symm.trans atPC) (next_cursor_ne_ready _ _)
    · apply hltCoord s d _ rfl
      rcases inv.coord s d with ⟨hnone, _⟩ | ⟨ph, hpc, _⟩
      · rw [atPC] at hnone; cases hnone
      · rcases hpc with hpc | ⟨hpc, _⟩
        · rw [atPC] at hpc; cases hpc
          simp only [LW, parametricCombineS4TwoFlagLaunchWith, program_next_coord_withCta, atPC]
          unfold coordNextWithCta
          cases ph with
          | waitTail cur =>
            by_cases hlt : cur < count R s d <;>
              simp [hlt, Next.cursor, coordCursorRem, coordPhaseRem, channelTail]
          | pubShared cur newTail =>
            simp [Next.cursor, coordCursorRem, coordPhaseRem, sharedTail]
          | waitWarpHead newTail =>
            simp [Next.cursor, coordCursorRem, coordPhaseRem, warpHead]
          | pubHead newTail =>
            simp [Next.cursor, coordCursorRem, coordPhaseRem, channelHead]
        · exact absurd (hpc.symm.trans atPC) (next_cursor_ne_ready _ _)
    · apply hltRed s _ rfl
      rcases inv.red s with ⟨hnone, _⟩ | ⟨ph, hpc, hph⟩
      · rw [atPC] at hnone; cases hnone
      · rcases hpc with hpc | ⟨hpc, _⟩
        · rw [atPC] at hpc; cases hpc
          simp only [LW, parametricCombineS4TwoFlagLaunchWith, program_next_red_withCta, atPC]
          unfold redNextWithCta
          cases ph with
          | loadSH tok d acc sh =>
            by_cases hlt : tok < T
            · obtain ⟨hd, _⟩ := hph.2.2.2 hlt
              have hdiv : (tok * n + d) / n = tok := by
                rw [Nat.mul_comm, Nat.mul_add_div (Nat.lt_of_le_of_lt (Nat.zero_le d) hd),
                  Nat.div_eq_of_lt hd, Nat.add_zero]
              have hmod : (tok * n + d) % n = d := by
                rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hd]
              simp only [hlt, ↓reduceIte, Next.cursor, redCursorRem, redPhaseRem, sendHeadAddr, hdiv, hmod]
              omega
            · simp only [hlt, ↓reduceIte, Next.cursor, redCursorRem, redPhaseRem]; omega
          | waitST tok d acc sh e =>
            simp only [Next.cursor, redCursorRem, redPhaseRem]; omega
          | loadSlot tok d acc sh e =>
            have hdiv : (d * cap + e.toNat % cap) / cap = d := by
              rw [Nat.mul_comm, Nat.mul_add_div hcap, Nat.div_eq_of_lt (Nat.mod_lt _ hcap), Nat.add_zero]
            by_cases hdn : d + 1 < n
            · simp only [Next.cursor, redCursorRem, redPhaseRem, channelSlot, String.reduceEq, ↓reduceIte, hdiv, redAdvancePeer, hdn]
              omega
            · simp only [Next.cursor, redCursorRem, redPhaseRem, channelSlot, String.reduceEq, ↓reduceIte, hdiv, redAdvancePeer, hdn]
              omega
          | storeOut tok acc sh =>
            simp only [Next.cursor, redCursorRem, redPhaseRem, recvOut, String.reduceEq, ↓reduceIte]; omega
          | storeWH tok d sh =>
            by_cases hdn : d + 1 < n
            · simp only [Next.cursor, redCursorRem, redPhaseRem, warpHead, String.reduceEq, ↓reduceIte, hdn]; omega
            · simp only [Next.cursor, redCursorRem, redPhaseRem, warpHead, String.reduceEq, ↓reduceIte, hdn, Nat.add_sub_cancel]; omega
        · exact absurd (hpc.symm.trans atPC) (next_cursor_ne_ready _ _)
  | @fire a h t kcont _ _ atPC _ hgroup =>
    have hstartSome : (parametricCombineStart n a).isSome := by
      by_contra hn
      have hnone : parametricCombineStart n a = none := by
        cases hs : parametricCombineStart n a <;> simp_all
      rw [inv.other_none a hnone] at atPC; cases atPC
    rcases start_isSome_cases hstartSome with ⟨s, d, rfl⟩ | ⟨s, d, rfl⟩ | ⟨s, rfl⟩
    · apply hltSender s d _ rfl
      rcases inv.sender s d with ⟨hnone, _⟩ | ⟨k, ph, hpc, _, _⟩
      · rw [atPC] at hnone; cases hnone
      · rcases hpc with hpc | ⟨hpc, hlt⟩
        · rw [atPC] at hpc; cases hpc
        · rw [atPC] at hpc; unfold senderNext at hpc; simp only [hlt, ↓reduceIte] at hpc
          cases ph with
          | waitRoom | loadX | storeSlot _ | pubTail =>
            simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            obtain ⟨rfl, rfl, rfl⟩ := hpc
            obtain ⟨_, _, _, _, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
            simp only [atPC, senderCursorRem, senderPhaseRem]; omega
    · apply hltCoord s d _ rfl
      rcases inv.coord s d with ⟨hnone, _⟩ | ⟨ph, hpc, hph⟩
      · rw [atPC] at hnone; cases hnone
      · rcases hpc with hpc | ⟨hpc, hlt⟩
        · rw [atPC] at hpc; cases hpc
        · rw [atPC] at hpc; unfold coordNextWithCta at hpc
          cases ph with
          | waitTail cur =>
            simp only [hlt, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            obtain ⟨rfl, rfl, rfl⟩ := hpc
            obtain ⟨_, _, _, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
            cases hfire with
            | wait _ _ _ _ _ old hread henab =>
              have hpi := execInv_paramInv hAN hRL hST inv
              have holdLe : old ≤ count R s d := by
                obtain ⟨v0, hv0⟩ := inv.mem_tail s d
                simp [Machine.count?, hv0] at hread
                have h1 := hpi.tail (s, d); have h2 := hpi.bound s d
                have h3 : (toProtocolState cap R cfg).tail (s, d) = old := by simp [toProtocolState, hv0, ← hread]
                omega
              simp only [Cmp.holds] at henab
              simp only [atPC, coordCursorRem, coordPhaseRem, channelTail, List.head?_cons,
                Option.join_some, readNatCellOpt_some_nat, String.reduceEq, ↓reduceIte]
              omega
          | pubShared cur newTail =>
            simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            obtain ⟨rfl, rfl, rfl⟩ := hpc
            obtain ⟨_, _, _, _, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
            have hntLe : newTail ≤ count R s d := hph.2.1
            split_ifs <;>
              simp only [atPC, coordCursorRem, coordPhaseRem, sharedTail, readNatCell_nat,
                String.reduceEq, ↓reduceIte] <;> omega
          | waitWarpHead newTail | pubHead newTail =>
            simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            obtain ⟨rfl, rfl, rfl⟩ := hpc
            obtain ⟨_, _, _, _, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
            have hntLt : newTail < count R s d := hph.2.1
            simp only [atPC, coordCursorRem, coordPhaseRem, warpHead, channelHead, readNatCell_nat,
              String.reduceEq, ↓reduceIte]
            omega
    · apply hltRed s _ rfl
      rcases inv.red s with ⟨hnone, _⟩ | ⟨ph, hpc, hph⟩
      · rw [atPC] at hnone; cases hnone
      · rcases hpc with hpc | ⟨hpc, hlt⟩
        · rw [atPC] at hpc; cases hpc
        · rw [atPC] at hpc; unfold redNextWithCta at hpc
          cases ph with
          | loadSH tok d acc sh =>
            simp only [hlt, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            obtain ⟨rfl, rfl, rfl⟩ := hpc
            obtain ⟨_, _, _, _, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
            obtain ⟨hd, _⟩ := hph.2.2.2 hlt
            have hdiv : (tok * n + d) / n = tok := by
              rw [Nat.mul_comm, Nat.mul_add_div (Nat.lt_of_le_of_lt (Nat.zero_le d) hd),
                Nat.div_eq_of_lt hd, Nat.add_zero]
            have hmod : (tok * n + d) % n = d := by
              rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hd]
            dsimp only
            unfold redAdvancePeer
            split_ifs <;> simp only [atPC, redCursorRem, redPhaseRem, sendHeadAddr, hdiv, hmod, hlt,
              ↓reduceIte] <;> omega
          | waitST tok d acc sh e =>
            simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            obtain ⟨rfl, rfl, rfl⟩ := hpc
            obtain ⟨_, _, _, _, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
            simp only [atPC, redCursorRem, redPhaseRem]; omega
          | loadSlot tok d acc sh e =>
            simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            obtain ⟨rfl, rfl, rfl⟩ := hpc
            obtain ⟨_, _, _, _, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
            obtain ⟨_, ht, hd, _⟩ := hph
            have hdiv : (d * cap + e.toNat % cap) / cap = d := by
              rw [Nat.mul_comm, Nat.mul_add_div hcap, Nat.div_eq_of_lt (Nat.mod_lt _ hcap), Nat.add_zero]
            dsimp only
            by_cases hdn : d + 1 < n
            · simp only [atPC, redCursorRem, redPhaseRem, channelSlot, hdiv, ht,
                redAdvancePeer, hdn, String.reduceEq, ↓reduceIte]
              omega
            · simp only [atPC, redCursorRem, redPhaseRem, channelSlot, hdiv, ht,
                redAdvancePeer, hdn, String.reduceEq, ↓reduceIte]
              omega
          | storeOut tok acc sh =>
            simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            obtain ⟨rfl, rfl, rfl⟩ := hpc
            obtain ⟨_, _, _, _, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
            have hnPos : 0 < n := Nat.lt_of_le_of_lt (Nat.zero_le s.val) s.isLt
            simp only [atPC, redCursorRem, redPhaseRem, recvOut, String.reduceEq, ↓reduceIte]; omega
          | storeWH tok d sh =>
            simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            obtain ⟨rfl, rfl, rfl⟩ := hpc
            obtain ⟨_, _, _, _, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
            obtain ⟨ht, hd, _⟩ := hph
            by_cases hdn : d + 1 < n
            · simp only [hdn, ↓reduceIte, atPC, redCursorRem, redPhaseRem, warpHead, String.reduceEq]; omega
            · by_cases htt : tok + 1 < T
              · simp only [hdn, ↓reduceIte, atPC, redCursorRem, redPhaseRem, warpHead, htt,
                  Nat.add_sub_cancel, String.reduceEq]
                have h1 : (T - 1 - (tok + 1)) * (4 * n + 1) + (4 * n + 1) =
                    (T - 1 - tok) * (4 * n + 1) := by
                  rw [← Nat.succ_mul]
                  congr 1; omega
                omega
              · simp only [hdn, ↓reduceIte, atPC, redCursorRem, redPhaseRem, warpHead, htt,
                  Nat.add_sub_cancel, String.reduceEq]
                omega
  | deliver outstanding =>
    simp [inv.pending_nil] at outstanding

/-- Progress: every incomplete reachable configuration has an enabled S4 step. -/
private theorem execInv_progress (hAN : AfterNotifyS4 n T R σ₀)
    (hRL : RowLayoutS4 n T R off back σ₀) (hST : StartS4 n σ₀)
    {cfg : Config S4PC} (inv : ExecInv n T cap hcap R off back hr cp σ₀ cfg)
    (hnot : ¬ Complete cfg) :
    ∃ a cfg', step (LW n T cap hcap R off hr cp) cfg (.agent a) cfg' := by
  classical
  have hpi := execInv_paramInv hAN hRL hST inv
  have hnf := no_inFlight_of_no_init inv.no_init
  have hpend := inv.pending_nil
  -- First: if any agent is `.ready`, run `step.segment`.
  by_cases hReady : ∃ a pc, cfg.pc a = some (.ready pc)
  · obtain ⟨a, pc, atPC⟩ := hReady
    exact ⟨a, _, step.segment atPC rfl rfl (fun _ hp => by
      simp [LW, parametricCombineS4TwoFlagLaunchWith, parametricCombineProgramWithCta, idleSegment] at hp) rfl⟩
  push_neg at hReady
  -- Helper: fire a non-wait or satisfied wait.
  have fireStep : ∀ (a : Agent) (em : Emission) (kcont : List (Option MemCell) → S4PC),
      cfg.pc a = some (.waiting em [] kcont) →
      em.actor = a → em.event.AccessibleBy (fun _ => true) a →
      (∃ mem' v, Fire (LW n T cap hcap R off hr cp) cfg.toMachine em mem' cfg.pending v) →
      ∃ a' cfg', step (LW n T cap hcap R off hr cp) cfg (.agent a') cfg' := by
    intro a em kcont atPC hact hacc ⟨mem', v, hfire⟩
    exact ⟨a, _, step.fire atPC (fun x hx => by simp at hx; subst hx; rw [hact]; exact agent_within_self a)
      (.cons (hact ▸ hacc) (fun _ q _ _ => hnf q) (by simp [PendingFence, hpend]) hfire (.nil _))⟩
  -- Helper: fire any non-wait waiting agent.
  have checkSender : ∀ s d : Fin n,
      (∃ a' cfg', step (LW n T cap hcap R off hr cp) cfg (.agent a') cfg') ∨
      (cfg.pc (senderAgent s d) = none ∧ (toProtocolState cap R cfg).written (s, d) = count R s d ∧
        (toProtocolState cap R cfg).tail (s, d) = count R s d) ∨
      (∃ k < count R s d,
        cfg.pc (senderAgent s d) = (senderNext cap R off s d k .waitRoom).cursor ∧
        (toProtocolState cap R cfg).written (s, d) = k ∧ (toProtocolState cap R cfg).tail (s, d) = k) := by
    intro s d
    rcases inv.sender s d with h | ⟨k, ph, hpc, _, hph⟩
    · exact Or.inr (Or.inl h)
    · rcases hpc with hpc | ⟨hpc, hlt⟩
      · exact absurd hpc (hReady _ _)
      · cases ph with
        | waitRoom => exact Or.inr (Or.inr ⟨k, hlt, hpc, hph.1, hph.2⟩)
        | loadX =>
          left; unfold senderNext at hpc; simp only [hlt, ↓reduceIte, Next.cursor] at hpc
          exact fireStep _ _ _ hpc rfl (fun _ _ _ hm => by simp [Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩; exact accessible_global_symm _ _ _ _)
            ⟨_, _, Fire.load _ _ _⟩
        | storeSlot val =>
          left; unfold senderNext at hpc; simp only [hlt, ↓reduceIte, Next.cursor] at hpc
          exact fireStep _ _ _ hpc rfl (fun _ _ _ hm => by simp [Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩; exact accessible_global_symm _ _ _ _)
            ⟨_, _, Fire.store _ _ _ _⟩
        | pubTail =>
          left; unfold senderNext at hpc; simp only [hlt, ↓reduceIte, Next.cursor] at hpc
          exact fireStep _ _ _ hpc rfl (fun _ _ _ hm => by simp [Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩; exact accessible_global_symm _ _ _ _)
            ⟨_, _, Fire.store _ _ _ _⟩
  have checkCoord : ∀ s d : Fin n,
      (∃ a' cfg', step (LW n T cap hcap R off hr cp) cfg (.agent a') cfg') ∨
      (cfg.pc (coordAgent s d) = none ∧ readNatCell (cfg.mem.cell (sharedTail s.val d.val)) = count R s d) ∨
      (∃ cur < count R s d,
        cfg.pc (coordAgent s d) = (coordNextWithCta R hr s d (.waitTail cur) cp).cursor ∧
        readNatCell (cfg.mem.cell (sharedTail s.val d.val)) = cur ∧
        readNatCell (cfg.mem.cell (channelHead s.val d.val)) = cur) ∨
      (∃ newTail, 0 < newTail ∧ newTail < count R s d ∧
        cfg.pc (coordAgent s d) = (coordNextWithCta R hr s d (.waitWarpHead newTail) cp).cursor ∧
        readNatCell (cfg.mem.cell (sharedTail s.val d.val)) = newTail) := by
    intro s d
    rcases inv.coord s d with ⟨hn, hst, _⟩ | ⟨ph, hpc, hph⟩
    · exact Or.inr (Or.inl ⟨hn, hst⟩)
    · rcases hpc with hpc | ⟨hpc, hlt⟩
      · exact absurd hpc (hReady _ _)
      · cases ph with
        | waitTail cur => exact Or.inr (Or.inr (Or.inl ⟨cur, hlt, hpc, hph.2.1, hph.2.2.1 hlt⟩))
        | pubShared cur newTail =>
          left; unfold coordNextWithCta at hpc; simp only [Next.cursor] at hpc
          exact fireStep _ _ _ hpc rfl (fun _ _ _ hm => by simp [Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩; exact accessible_shared_same_cta rfl _ _)
            ⟨_, _, Fire.store _ _ _ _⟩
        | waitWarpHead newTail =>
          exact Or.inr (Or.inr (Or.inr ⟨newTail, hph.1, hph.2.1, hpc, hph.2.2.1⟩))
        | pubHead newTail =>
          left; unfold coordNextWithCta at hpc; simp only [Next.cursor] at hpc
          exact fireStep _ _ _ hpc rfl (fun _ _ _ hm => by simp [Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩; exact accessible_global_symm _ _ _ _)
            ⟨_, _, Fire.store _ _ _ _⟩
  have checkRed : ∀ s : Fin n,
      (∃ a' cfg', step (LW n T cap hcap R off hr cp) cfg (.agent a') cfg') ∨
      cfg.pc (redAgent s) = none ∨
      (∃ tok d acc sh e, ∃ ht : tok < T, ∃ hd : d < n,
        cfg.pc (redAgent s) = (redNextWithCta n T cap s (.waitST tok d acc sh e) cp).cursor ∧
        e = k27SendHead R s ⟨tok, ht⟩ ⟨d, hd⟩ ∧ 0 ≤ e ∧
        (∀ d' : Fin n, readNatCell (cfg.mem.cell (warpHead s.val d'.val)) =
          (toProtocolState cap R cfg).warpHead (s, d'))) := by
    intro s
    rcases inv.red s with ⟨hn, _⟩ | ⟨ph, hpc, hph⟩
    · exact Or.inr (Or.inl hn)
    · rcases hpc with hpc | ⟨hpc, hlt⟩
      · exact absurd hpc (hReady _ _)
      · cases ph with
        | loadSH tok d acc sh =>
          left; unfold redNextWithCta at hpc; simp only [hlt, ↓reduceIte, Next.cursor] at hpc
          exact fireStep _ _ _ hpc rfl (fun _ _ _ hm => by simp [Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩; exact accessible_global_symm _ _ _ _)
            ⟨_, _, Fire.load _ _ _⟩
        | waitST tok d acc sh e =>
          obtain ⟨hw, ht, hd, he, hnn, _⟩ := hph
          exact Or.inr (Or.inr ⟨tok, d, acc, sh, e, ht, hd, hpc, he, hnn, hw⟩)
        | loadSlot tok d acc sh e =>
          left; unfold redNextWithCta at hpc; simp only [Next.cursor] at hpc
          exact fireStep _ _ _ hpc rfl (fun _ _ _ hm => by simp [Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩; exact accessible_global_symm _ _ _ _)
            ⟨_, _, Fire.load _ _ _⟩
        | storeOut tok acc sh =>
          left; unfold redNextWithCta at hpc; simp only [Next.cursor] at hpc
          exact fireStep _ _ _ hpc rfl (fun _ _ _ hm => by simp [Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩; exact accessible_global_symm _ _ _ _)
            ⟨_, _, Fire.store _ _ _ _⟩
        | storeWH tok d sh =>
          left; unfold redNextWithCta at hpc; simp only [Next.cursor] at hpc
          exact fireStep _ _ _ hpc rfl (fun _ _ _ hm => by simp [Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩; exact accessible_shared_same_cta rfl _ _)
            ⟨_, _, Fire.store _ _ _ _⟩
  -- If some redAgent is waiting on `sharedTail`, either it fires or its channel makes progress!
  by_cases hRedWait : ∃ s : Fin n, cfg.pc (redAgent s) ≠ none
  · obtain ⟨s, hne⟩ := hRedWait
    rcases checkRed s with hstep | hnone | ⟨tok, d, acc, sh, e, ht, hd, hpcR, heEq, hnn, hw⟩
    · exact hstep
    · exact absurd hnone hne
    · let df : Fin n := ⟨d, hd⟩
      have hdMem : df ∈ R.dest s ⟨tok, ht⟩ := (k27SendHead_nonneg R s ⟨tok, ht⟩ df).mp (heEq ▸ hnn)
      have heNat : e.toNat = pos R s df tok := by rw [heEq]; exact k27SendHead_toNat R s ⟨tok, ht⟩ df hdMem
      have hposLtC : pos R s df tok < count R s df := by
        have h1 := pos_succ R s df ⟨tok, ht⟩
        have h2 := pos_le_count R s df (tok + 1)
        simp only [hdMem, ↓reduceIte] at h1; omega
      obtain ⟨vST, hvST⟩ := inv.mem_st s df
      by_cases hgeST : e.toNat + 1 ≤ vST
      · unfold redNextWithCta at hpcR; simp only [Next.cursor] at hpcR
        exact fireStep _ _ _ hpcR rfl (fun _ _ _ hm => by simp [Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩; exact accessible_shared_same_cta rfl _ _)
          ⟨_, _, Fire.wait _ _ _ _ _ vST (by simp [Machine.count?, hvST, df]) hgeST⟩
      · rcases checkCoord s df with hstep | ⟨_, hstC⟩ | ⟨cur, hcurLt, hpcC, hstCur, hHeadCur⟩ |
            ⟨newTail, _, hntLt, hpcC, hstNT⟩
        · exact hstep
        · simp [hvST] at hstC; omega
        · obtain ⟨vT, hvT⟩ := inv.mem_tail s df
          by_cases hgeT : cur + 1 ≤ vT
          · unfold coordNextWithCta at hpcC; simp only [hcurLt, ↓reduceIte, Next.cursor] at hpcC
            exact fireStep _ _ _ hpcC rfl (fun _ _ _ hm => by simp [Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩; exact accessible_global_symm _ _ _ _)
              ⟨_, _, Fire.wait _ _ _ _ _ vT (by simp [Machine.count?, hvT]) hgeT⟩
          · rcases checkSender s df with hstep | ⟨_, _, htC⟩ | ⟨k, hkLt, hpcS, _, htK⟩
            · exact hstep
            · simp [toProtocolState, hvT] at htC; omega
            · obtain ⟨vH, hvH⟩ := inv.mem_head s df
              have hvH_eq : vH = cur := by simpa [hvH] using hHeadCur
              have hkEq : k ≤ cur := by simp [toProtocolState, hvT] at htK; omega
              have hgeH : k + 1 - cap ≤ vH := by omega
              unfold senderNext at hpcS; simp only [hkLt, ↓reduceIte, Next.cursor] at hpcS
              exact fireStep _ _ _ hpcS rfl (fun _ _ _ hm => by simp [Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩; exact accessible_global_symm _ _ _ _)
                ⟨_, _, Fire.wait _ _ _ _ _ vH (by simp [Machine.count?, hvH]) hgeH⟩
        · obtain ⟨vWH, hvWH⟩ := inv.mem_wh s df
          have htokEq : (toProtocolState cap R cfg).tok s = tok := by
            simp [toProtocolState, hpcR, redNextWithCta, Next.cursor, redTokOfCursor]
          have hvWH_eq : vWH = pos R s df tok := by
            have hw' := hw df; simp only [hvWH, readNatCell_nat] at hw'
            rw [hw']; rcases hpi.warp s df with h1 | h2
            · rw [h1, htokEq]
            · rw [htokEq] at h2; omega
          have hgeWH : newTail ≤ vWH := by simp [hvST] at hstNT; omega
          unfold coordNextWithCta at hpcC; simp only [Next.cursor] at hpcC
          exact fireStep _ _ _ hpcC rfl (fun _ _ _ hm => by simp [Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩; exact accessible_shared_same_cta rfl _ _)
            ⟨_, _, Fire.wait _ _ _ _ _ vWH (by simp [Machine.count?, hvWH]) hgeWH⟩
  -- Otherwise all `redAgent s` are `none` (`tok s = T`), so all senders and coords are also `none`!
  push_neg at hRedWait
  have hAllSenderNone : ∀ s d : Fin n,
      (∃ a' cfg', step (LW n T cap hcap R off hr cp) cfg (.agent a') cfg') ∨
      cfg.pc (senderAgent s d) = none := by
    intro s d
    rcases checkSender s d with hstep | ⟨hn, _, _⟩ | ⟨k, hkLt, _, hwr, _⟩
    · exact Or.inl hstep
    · exact Or.inr hn
    · exfalso
      have htokT : (toProtocolState cap R cfg).tok s = T := by
        simp [toProtocolState, hRedWait s, redTokOfCursor]
      have h1 := hpi.consumed s d; rw [htokT] at h1
      have h2 := hpi.shared (s, d); have h3 := hpi.tail (s, d); unfold count at hkLt; omega
  have hAllCoordNone : ∀ s d : Fin n,
      (∃ a' cfg', step (LW n T cap hcap R off hr cp) cfg (.agent a') cfg') ∨
      cfg.pc (coordAgent s d) = none := by
    intro s d
    rcases checkCoord s d with hstep | ⟨hn, _⟩ | ⟨cur, hcurLt, hpcC, hstCur, _⟩ |
        ⟨newTail, _, hntLt, hpcC, hstNT⟩
    · exact Or.inl hstep
    · exact Or.inr hn
    · exfalso
      have htokT : (toProtocolState cap R cfg).tok s = T := by
        simp [toProtocolState, hRedWait s, redTokOfCursor]
      have h1 := hpi.consumed s d; rw [htokT] at h1
      have hstEq : (toProtocolState cap R cfg).sharedTail (s, d) = cur := by
        simp only [toProtocolState, hpcC, coordNextWithCta, hcurLt, ↓reduceIte, Next.cursor, coordSharedTailOfCursor]
        exact hstCur
      unfold count at hcurLt; omega
    · exfalso
      have htokT : (toProtocolState cap R cfg).tok s = T := by
        simp [toProtocolState, hRedWait s, redTokOfCursor]
      have h1 := hpi.consumed s d; rw [htokT] at h1
      have hstEq : (toProtocolState cap R cfg).sharedTail (s, d) = newTail := by
        simp only [toProtocolState, hpcC, coordNextWithCta, Next.cursor, coordSharedTailOfCursor]
        exact hstNT
      unfold count at hntLt; omega
  by_cases hS : ∃ s d : Fin n, cfg.pc (senderAgent s d) ≠ none
  · obtain ⟨s, d, hne⟩ := hS
    rcases hAllSenderNone s d with hstep | hn
    · exact hstep
    · exact absurd hn hne
  push_neg at hS
  by_cases hC : ∃ s d : Fin n, cfg.pc (coordAgent s d) ≠ none
  · obtain ⟨s, d, hne⟩ := hC
    rcases hAllCoordNone s d with hstep | hn
    · exact hstep
    · exact absurd hn hne
  push_neg at hC
  exfalso; apply hnot
  refine ⟨fun a => ?_, by simp [hpend]⟩
  by_cases hs : (parametricCombineStart n a).isSome
  · rcases start_isSome_cases hs with ⟨s, d, rfl⟩ | ⟨s, d, rfl⟩ | ⟨s, rfl⟩
    · exact hS s d
    · exact hC s d
    · exact hRedWait s
  · exact inv.other_none a (by cases h : parametricCombineStart n a <;> simp_all)

private theorem run_append {P : Type} {l : Launch P} {s t u : Config P} {xs ys : Schedule}
    (h1 : Run l s xs t) (h2 : Run l t ys u) : Run l s (xs ++ ys) u := by
  induction h1 with
  | nil => exact h2
  | cons mv _ ih => exact .cons mv (ih h2)

private theorem execInv_canCompleteFromEveryPrefix (hAN : AfterNotifyS4 n T R σ₀)
    (hRL : RowLayoutS4 n T R off back σ₀) (hST : StartS4 n σ₀) :
    CanCompleteFromEveryPrefix (LW n T cap hcap R off hr cp) σ₀ := by
  have aux : ∀ (m : Nat) (sched : Schedule) (f : Config S4PC),
      Run (LW n T cap hcap R off hr cp) ((LW n T cap hcap R off hr cp).initial σ₀) sched f →
      totalRem n T cap R f ≤ m →
      ∃ rest g, Run (LW n T cap hcap R off hr cp) f rest g ∧ Complete g := by
    intro m
    induction m with
    | zero =>
      intro sched f hrun hle
      by_cases hc : Complete f
      · exact ⟨[], f, .nil _, hc⟩
      · have inv := execInv_run hAN hRL hST hrun
        obtain ⟨a, f', mv⟩ := execInv_progress hAN hRL hST inv hc
        have hlt := totalRem_step_lt hAN hRL hST inv mv; omega
    | succ k ih =>
      intro sched f hrun hle
      by_cases hc : Complete f
      · exact ⟨[], f, .nil _, hc⟩
      · have inv := execInv_run hAN hRL hST hrun
        obtain ⟨a, f', mv⟩ := execInv_progress hAN hRL hST inv hc
        have hlt := totalRem_step_lt hAN hRL hST inv mv
        have hrun' := run_append hrun (.cons mv (.nil _))
        obtain ⟨rest, g, hrest, hfin⟩ := ih (sched ++ [.agent a]) f' hrun' (by omega)
        exact ⟨.agent a :: rest, g, .cons mv hrest, hfin⟩
  intro sched f hrun
  exact aux (totalRem n T cap R f) sched f hrun (le_refl _)

/-- Kernel-proved `CanCompleteFromEveryPrefix` for `parametricCombineS4Launch` under the explicit
premises `AfterNotifyS4`, `RowLayoutS4`, and `StartS4` (`AfterNotifyS4` is discharged by `#2640`
for the protocol model, not here): every reachable finite prefix admits a finite deadlock-free
continuation to completion. -/
theorem parametricCombineS4_canCompleteFromEveryPrefix (n T cap : Nat) (hcap : 0 < cap)
    (R : MoERouting n T) (off : Fin n → Fin n → Nat)
    (back : Fin n → RankTensor n (Fin T × Unit)) (σ₀ : DistState)
    (hAN : AfterNotifyS4 n T R σ₀) (hRL : RowLayoutS4 n T R off back σ₀) (hST : StartS4 n σ₀) :
    CanCompleteFromEveryPrefix (parametricCombineS4Launch n T cap hcap R off) σ₀ := by
  rw [parametricCombineS4Launch,
    ← parametricCombineS4TwoFlagLaunchWith_false n T cap hcap R off false true]
  exact execInv_canCompleteFromEveryPrefix hAN hRL hST

/-! ## Section 6: N-Agent Histories & Happens-Before Invariant (`DRF`, `Safe`, `Completes`, `ImplementsAll`) -/

private def SimpleDirectHB (l : Launch S4PC) (h : History) (p : Addr) (i j : Nat) : Prop :=
  ∃ x y, h[i]? = some x ∧ h[j]? = some y ∧ i < j ∧
    ((∃ a, x.program? = some a ∧ y.program? = some a) ∨
     (∃ a b c m, x.event? = some a ∧ y.event? = some b ∧ a.2.releaseOf? = some (c, m) ∧
       ReadsFrom h i j c ∧ SyncEdge l.reach p a b))

private abbrev SimpleHB (l : Launch S4PC) (h : History) (p : Addr) :=
  Relation.TransGen (SimpleDirectHB l h p)

private theorem simpleDirectHB_to_hb {l : Launch S4PC} {h : History} {p : Addr} {i j : Nat}
    (e : SimpleDirectHB l h p i j) : HB l h p i j := by
  obtain ⟨x, y, hx, hy, lt, hpo | ⟨a, b, c, m, hax, hby, hrel, hrf, hedge⟩⟩ := e
  · exact .single ⟨x, y, hx, hy, lt, Or.inl hpo⟩
  · exact SyncEdge.hb_of_readsFrom hedge (by simp [hx, hax]) (by simp [hy, hby]) hrel hrf

private theorem simpleHB_to_hb {l : Launch S4PC} {h : History} {p : Addr} {i j : Nat}
    (e : SimpleHB l h p i j) : HB l h p i j := by
  induction e with
  | single d => exact simpleDirectHB_to_hb d
  | tail _ d ih => exact HB.trans ih (simpleDirectHB_to_hb d)

private theorem simpleDirectHB_append {l : Launch S4PC} {h : History} {p : Addr} {i j : Nat}
    (e : SimpleDirectHB l h p i j) (occ : Occurrence) : SimpleDirectHB l (h ++ [occ]) p i j := by
  obtain ⟨x, y, hx, hy, lt, body⟩ := e
  have hix : i < h.length := (List.getElem?_eq_some_iff.mp hx).1
  have hjy : j < h.length := (List.getElem?_eq_some_iff.mp hy).1
  refine ⟨x, y, by rw [List.getElem?_append_left hix]; exact hx,
    by rw [List.getElem?_append_left hjy]; exact hy, lt, ?_⟩
  rcases body with hpo | ⟨a, b, c, m, hax, hby, hrel, ⟨hlt, hext, hnb⟩, hedge⟩
  · exact Or.inl hpo
  · refine Or.inr ⟨a, b, c, m, hax, hby, hrel, ⟨hlt, fun k z hik hkj hkz => ?_, hnb⟩, hedge⟩
    rw [List.getElem?_append_left (Nat.lt_trans hkj hjy)] at hkz
    exact hext k z hik hkj hkz

private theorem simpleHB_append {l : Launch S4PC} {h : History} {p : Addr} {i j : Nat}
    (e : SimpleHB l h p i j) (occ : Occurrence) : SimpleHB l (h ++ [occ]) p i j :=
  Relation.TransGen.mono (fun _ _ d => simpleDirectHB_append d occ) e

private theorem getElem?_snoc_cases {h : History} {occ z : Occurrence} {k : Nat}
    (hkz : (h ++ [occ])[k]? = some z) :
    (k < h.length ∧ h[k]? = some z) ∨ (k = h.length ∧ z = occ) := by
  by_cases hlt : k < h.length
  · exact Or.inl ⟨hlt, by rwa [List.getElem?_append_left hlt] at hkz⟩
  · have hbound := (List.getElem?_eq_some_iff.mp hkz).1
    simp at hbound
    have heq : k = h.length := by omega
    subst heq; simp at hkz
    exact Or.inr ⟨rfl, hkz.symm⟩

private def NoWriteAfter (h : History) (i : Nat) (q : Addr) : Prop :=
  ∀ k z, i < k → k < h.length → h[k]? = some z → ∀ kd m, z.access q kd m → kd.writes = false

private theorem noWriteAfter_append {h : History} {i : Nat} {q : Addr} {occ : Occurrence}
    (hnw : NoWriteAfter h i q) (hocc : ∀ kd m, occ.access q kd m → kd.writes = false) :
    NoWriteAfter (h ++ [occ]) i q := by
  intro k z hik hk hkz kd m hacc
  rcases getElem?_snoc_cases hkz with ⟨hlt, hkz'⟩ | ⟨_, rfl⟩
  · exact hnw k z hik hlt hkz' kd m hacc
  · exact hocc kd m hacc

private theorem noWriteAfter_self (h : History) (occ : Occurrence) (q : Addr) :
    NoWriteAfter (h ++ [occ]) h.length q := by
  intro k _ hik hk; simp at hk; omega

private theorem simpleHB_po {l : Launch S4PC} {h : History} {p : Addr} {i : Nat} {a : Agent}
    {x y : Occurrence} (hi : i < h.length) (hx : h[i]? = some x)
    (hxa : x.program? = some a) (hya : y.program? = some a) :
    SimpleHB l (h ++ [y]) p i h.length :=
  .single ⟨x, y, by rw [List.getElem?_append_left hi]; exact hx, by simp, hi, Or.inl ⟨a, hxa, hya⟩⟩

private theorem simpleHB_sync {l : Launch S4PC} {h : History} {p q : Addr} {i : Nat}
    {a b : Agent} {mRel : Mode} {evRel evAcq : Event} {x y : Occurrence}
    (hi : i < h.length) (hx : h[i]? = some x)
    (hxe : x.event? = some (a, evRel)) (hye : y.event? = some (b, evAcq))
    (hrel : evRel.releaseOf? = some (.word q, mRel))
    (hnw : NoWriteAfter h i q)
    (hedge : SyncEdge l.reach p (a, evRel) (b, evAcq)) :
    SimpleHB l (h ++ [y]) p i h.length := by
  refine .single ⟨x, y, by rw [List.getElem?_append_left hi]; exact hx, by simp, hi,
    Or.inr ⟨(a, evRel), (b, evAcq), .word q, mRel, hxe, hye, hrel, ?_, hedge⟩⟩
  refine ⟨hi, fun k z hik hkj hkz => ?_, by simp [Counter.IsBarrier]⟩
  rw [List.getElem?_append_left hkj] at hkz
  intro kd m hacc hw
  have hf := hnw k z hik hkj hkz kd m hacc
  rw [hf] at hw; cases hw

/-- Number of ring-slot loads performed by `redAgent s` on channel `(s, d)`. -/
private def redRCount (n T cap : Nat) (R : MoERouting n T) (s d : Fin n) : Option (Cursor S4PC) → Nat
  | none => pos R s d T
  | some (.ready (.red (.loadSH t d' _ _))) =>
    if ht : t < T then pos R s d t + (if d.val < d' ∧ d ∈ R.dest s ⟨t, ht⟩ then 1 else 0)
    else pos R s d T
  | some (.ready (.red (.waitST t d' _ _ _))) =>
    if ht : t < T then pos R s d t + (if d.val < d' ∧ d ∈ R.dest s ⟨t, ht⟩ then 1 else 0)
    else pos R s d T
  | some (.ready (.red (.loadSlot t d' _ _ _))) =>
    if ht : t < T then pos R s d t + (if d.val < d' ∧ d ∈ R.dest s ⟨t, ht⟩ then 1 else 0)
    else pos R s d T
  | some (.ready (.red (.storeOut t _ _))) => pos R s d (t + 1)
  | some (.ready (.red (.storeWH t _ _))) => pos R s d (t + 1)
  | some (.waiting ⟨_, .access .load p _, _⟩ _ kcont) =>
    if p.region.name = "send_head" then
      let t := p.offset / n; let d' := p.offset % n
      if ht : t < T then pos R s d t + (if d.val < d' ∧ d ∈ R.dest s ⟨t, ht⟩ then 1 else 0)
      else pos R s d T
    else
      let d' := p.offset / cap
      let t := match kcont [none] with | .red (.loadSH t _ _ _) => t | .red (.storeOut t _ _) => t | _ => 0
      if ht : t < T then pos R s d t + (if d.val < d' ∧ d ∈ R.dest s ⟨t, ht⟩ then 1 else 0)
      else pos R s d T
  | some (.waiting ⟨_, .wait _ _ _ _, _⟩ _ kcont) =>
    match kcont [none] with
    | .red (.loadSlot t d' _ _ _) =>
      if ht : t < T then pos R s d t + (if d.val < d' ∧ d ∈ R.dest s ⟨t, ht⟩ then 1 else 0)
      else pos R s d T
    | _ => 0
  | some (.waiting ⟨_, .access .store p _, _⟩ _ kcont) =>
    if p.region.name = "recv_x" then pos R s d (p.offset + 1)
    else match kcont [none] with
         | .red (.storeWH t _ _) => pos R s d (t + 1)
         | .red (.loadSH t' _ _ _) => pos R s d t'
         | _ => 0
  | _ => 0

/-- Channel position whose `warp_channel_head_idx` store `redAgent s` has already emitted. -/
private def redWHPos (n T : Nat) (R : MoERouting n T) (s d : Fin n) : Option (Cursor S4PC) → Nat
  | some (.ready (.red (.storeWH t d' _))) =>
    if d.val < d' then pos R s d (t + 1) else pos R s d t
  | some (.waiting ⟨_, .access .store p _, _⟩ _ kcont) =>
    if p.region.name = "warp_channel_head_idx" then
      let t := match kcont [none] with
        | .red (.storeWH t _ _) => t | .red (.loadSH t' _ _ _) => t' - 1 | _ => 0
      if d.val < p.offset then pos R s d (t + 1) else pos R s d t
    else pos R s d (redTokOfCursor n T (some (.waiting ⟨redAgent s, .access .store p .plain, .noValue⟩ [] kcont)))
  | cur => pos R s d (redTokOfCursor n T cur)

/-- Five-way classification of every memory access in the repaired S4 launch. -/
private inductive AccessClass (n cap : Nat) (occ : Occurrence) (p : Addr) (kd : AccessKind) (m : Mode) : Prop where
  | readOnly (hreg : p.region.name = "x" ∨ p.region.name = "send_head") (hnw : kd.writes = false)
  | sysSync (hreg : p.region.name = "channel_tail_idx" ∨ p.region.name = "channel_head_idx")
      (o : MemOrder) (hm : m = .atomic .sys o)
  | ctaSync (s : Fin n) (hreg : p.region.name = "shared_channel_tail_idx" ∨ p.region.name = "warp_channel_head_idx")
      (hsp : p.space = .shared (recvCta s.val)) (hcta : occ.owner.cta? = some (recvCta s.val))
      (o : MemOrder) (hm : m = .atomic .cta o)
  | recvOut (s : Fin n) (hreg : p.region.name = "recv_x") (hsp : p.space = .global s.val)
      (hprog : occ.program? = some (redAgent s))
  | slot (s d : Fin n) (sl : Fin cap) (hp : p = channelSlot cap s.val d.val sl.val) (hm : m = .plain)
      (hprog : occ.program? = some (senderAgent s d) ∨ occ.program? = some (redAgent s))

/-- Well-typed access classification for every occurrence in the repaired S4 launch. -/
private def AccessWellTyped (n cap : Nat) (occ : Occurrence) : Prop :=
  ∀ p kd m, occ.access p kd m → AccessClass n cap occ p kd m

private def coordPendingTail? : Option (Cursor S4PC) → Option Nat
  | some (.ready (.coord (.pubShared _ nt))) => some nt
  | some (.waiting ⟨_, .access .store p _, .store v⟩ _ _) =>
    if p.region.name = "shared_channel_tail_idx" then some (readNatCell v) else none
  | _ => none

private def coordPendingHead? : Option (Cursor S4PC) → Option Nat
  | some (.ready (.coord (.pubHead nt))) => some nt
  | some (.waiting ⟨_, .access .store p _, .store v⟩ _ _) =>
    if p.region.name = "channel_head_idx" then some (readNatCell v) else none
  | _ => none

private def redPendingLoadSlot? (cap : Nat) : Option (Cursor S4PC) → Option (Nat × Nat)
  | some (.ready (.red (.loadSlot _ d _ _ e))) => some (d, e.toNat % cap)
  | some (.waiting ⟨_, .access .load p _, _⟩ _ _) =>
    if p.region.name = "channel_x_buffers" then some (p.offset / cap, p.offset % cap) else none
  | _ => none

private def senderPendingSlot? : Option (Cursor S4PC) → Option Nat
  | some (.ready (.sender k .loadX)) => some k
  | some (.ready (.sender k (.storeSlot _))) => some k
  | some (.waiting _ _ kcont) =>
    match kcont [none] with
    | .sender k (.storeSlot _) => some k
    | .sender k .pubTail => some k
    | _ => none
  | _ => none

/-- Full N-agent history and happens-before invariant for the repaired launch (`hr = false`). -/
private structure HBInv (n T cap : Nat) (hcap : 0 < cap) (R : MoERouting n T)
    (off : Fin n → Fin n → Nat) (cfg : Config S4PC) : Prop where
  wellTyped : ∀ (k : Nat) (occ : Occurrence), cfg.history[k]? = some occ → AccessWellTyped n cap occ
  slotOrd : ∀ (s d : Fin n) (sl : Fin cap) (i j : Nat) (x y : Occurrence) kd1 kd2 m1 m2,
    i < j → cfg.history[i]? = some x → cfg.history[j]? = some y →
    x.access (channelSlot cap s.val d.val sl.val) kd1 m1 →
    y.access (channelSlot cap s.val d.val sl.val) kd2 m2 →
    SimpleHB (parametricCombineS4Launch n T cap hcap R off) cfg.history
      (channelSlot cap s.val d.val sl.val) i j
  noReadBefore : ∀ (s d : Fin n) (sl : Fin cap),
    redRCount n T cap R s d (cfg.pc (redAgent s)) ≤ sl.val →
    ∀ (k : Nat) (x : Occurrence) kd mo, cfg.history[k]? = some x → x.program? = some (redAgent s) →
      ¬ x.access (channelSlot cap s.val d.val sl.val) kd mo
  tailHB : ∀ s d : Fin n,
    0 < readNatCell (cfg.mem.cell (channelTail s.val d.val)) →
    ∃ i < cfg.history.length, ∃ x : Occurrence, cfg.history[i]? = some x ∧
      x.event? = some (senderAgent s d, .access .store (channelTail s.val d.val) (.atomic .sys .release)) ∧
      NoWriteAfter cfg.history i (channelTail s.val d.val) ∧
      ∀ sl : Fin cap,
        (∀ w, readNatCell (cfg.mem.cell (channelTail s.val d.val)) ≤ w →
          w < (toProtocolState cap R cfg).written (s, d) → w % cap ≠ sl.val) →
        ∀ (k : Nat) (y : Occurrence) kd mo, cfg.history[k]? = some y → y.program? = some (senderAgent s d) →
          y.access (channelSlot cap s.val d.val sl.val) kd mo →
          SimpleHB (parametricCombineS4Launch n T cap hcap R off) cfg.history
            (channelSlot cap s.val d.val sl.val) k i
  coordTailHB : ∀ (s d : Fin n) (newTail : Nat),
    coordPendingTail? (cfg.pc (coordAgent s d)) = some newTail →
    ∃ i < cfg.history.length, ∃ x : Occurrence, cfg.history[i]? = some x ∧
      x.program? = some (coordAgent s d) ∧
      ∀ sl : Fin cap,
        (∀ w, newTail ≤ w → w < (toProtocolState cap R cfg).written (s, d) → w % cap ≠ sl.val) →
        ∀ (k : Nat) (y : Occurrence) kd mo, cfg.history[k]? = some y → y.program? = some (senderAgent s d) →
          y.access (channelSlot cap s.val d.val sl.val) kd mo →
          SimpleHB (parametricCombineS4Launch n T cap hcap R off) cfg.history
            (channelSlot cap s.val d.val sl.val) k i
  sharedTailHB : ∀ s d : Fin n,
    0 < readNatCell (cfg.mem.cell (sharedTail s.val d.val)) →
    ∃ i < cfg.history.length, ∃ x : Occurrence, cfg.history[i]? = some x ∧
      x.event? = some (coordAgent s d, .access .store (sharedTail s.val d.val) (.atomic .cta .release)) ∧
      NoWriteAfter cfg.history i (sharedTail s.val d.val) ∧
      ∀ sl : Fin cap,
        (∀ w, readNatCell (cfg.mem.cell (sharedTail s.val d.val)) ≤ w →
          w < (toProtocolState cap R cfg).written (s, d) → w % cap ≠ sl.val) →
        ∀ (k : Nat) (y : Occurrence) kd mo, cfg.history[k]? = some y → y.program? = some (senderAgent s d) →
          y.access (channelSlot cap s.val d.val sl.val) kd mo →
          SimpleHB (parametricCombineS4Launch n T cap hcap R off) cfg.history
            (channelSlot cap s.val d.val sl.val) k i
  redWaitHB : ∀ (s d : Fin n) (m : Nat),
    redPendingLoadSlot? cap (cfg.pc (redAgent s)) = some (d.val, m) →
    ∃ i < cfg.history.length, ∃ x : Occurrence, cfg.history[i]? = some x ∧
      x.program? = some (redAgent s) ∧
      ∀ (k : Nat) (y : Occurrence) kd mo, cfg.history[k]? = some y → y.program? = some (senderAgent s d) →
        y.access (channelSlot cap s.val d.val m) kd mo →
        SimpleHB (parametricCombineS4Launch n T cap hcap R off) cfg.history
          (channelSlot cap s.val d.val m) k i
  warpHeadHB : ∀ s d : Fin n,
    0 < redWHPos n T R s d (cfg.pc (redAgent s)) →
    ∃ i < cfg.history.length, ∃ x : Occurrence, cfg.history[i]? = some x ∧
      x.event? = some (redAgent s, .access .store (warpHead s.val d.val) (.atomic .cta .release)) ∧
      NoWriteAfter cfg.history i (warpHead s.val d.val) ∧
      ∀ sl : Fin cap,
        (∀ r, redWHPos n T R s d (cfg.pc (redAgent s)) ≤ r →
          r < redRCount n T cap R s d (cfg.pc (redAgent s)) → r % cap ≠ sl.val) →
        ∀ (k : Nat) (y : Occurrence) kd mo, cfg.history[k]? = some y → y.program? = some (redAgent s) →
          y.access (channelSlot cap s.val d.val sl.val) kd mo →
          SimpleHB (parametricCombineS4Launch n T cap hcap R off) cfg.history
            (channelSlot cap s.val d.val sl.val) k i
  coordHeadHB : ∀ (s d : Fin n) (newTail : Nat),
    coordPendingHead? (cfg.pc (coordAgent s d)) = some newTail →
    ∃ i < cfg.history.length, ∃ x : Occurrence, cfg.history[i]? = some x ∧
      x.program? = some (coordAgent s d) ∧
      ∀ sl : Fin cap,
        (∀ r, newTail ≤ r → r < redRCount n T cap R s d (cfg.pc (redAgent s)) → r % cap ≠ sl.val) →
        ∀ (k : Nat) (y : Occurrence) kd mo, cfg.history[k]? = some y → y.program? = some (redAgent s) →
          y.access (channelSlot cap s.val d.val sl.val) kd mo →
          SimpleHB (parametricCombineS4Launch n T cap hcap R off) cfg.history
            (channelSlot cap s.val d.val sl.val) k i
  headHB : ∀ s d : Fin n,
    0 < readNatCell (cfg.mem.cell (channelHead s.val d.val)) →
    ∃ i < cfg.history.length, ∃ x : Occurrence, cfg.history[i]? = some x ∧
      x.event? = some (coordAgent s d, .access .store (channelHead s.val d.val) (.atomic .sys .release)) ∧
      NoWriteAfter cfg.history i (channelHead s.val d.val) ∧
      ∀ sl : Fin cap,
        (∀ r, readNatCell (cfg.mem.cell (channelHead s.val d.val)) ≤ r →
          r < redRCount n T cap R s d (cfg.pc (redAgent s)) → r % cap ≠ sl.val) →
        ∀ (k : Nat) (y : Occurrence) kd mo, cfg.history[k]? = some y → y.program? = some (redAgent s) →
          y.access (channelSlot cap s.val d.val sl.val) kd mo →
          SimpleHB (parametricCombineS4Launch n T cap hcap R off) cfg.history
            (channelSlot cap s.val d.val sl.val) k i
  senderWaitHB : ∀ (s d : Fin n) (k : Nat),
    cap ≤ k →
    senderPendingSlot? (cfg.pc (senderAgent s d)) = some k →
    ∃ i < cfg.history.length, ∃ x : Occurrence, cfg.history[i]? = some x ∧
      x.program? = some (senderAgent s d) ∧
      ∀ (j : Nat) (y : Occurrence) kd mo, cfg.history[j]? = some y → y.program? = some (redAgent s) →
        y.access (channelSlot cap s.val d.val (k % cap)) kd mo →
        SimpleHB (parametricCombineS4Launch n T cap hcap R off) cfg.history
          (channelSlot cap s.val d.val (k % cap)) j i

private theorem hbInv_initial (hAN : AfterNotifyS4 n T R σ₀) (hST : StartS4 n σ₀) :
    HBInv n T cap hcap R off ((parametricCombineS4Launch n T cap hcap R off).initial σ₀) where
  wellTyped _ _ h := by simp [Launch.initial] at h
  slotOrd _ _ _ _ _ _ _ _ _ _ _ _ h := by simp [Launch.initial] at h
  noReadBefore _ _ _ _ _ _ _ _ h := by simp [Launch.initial] at h
  tailHB s d h := by simp [Launch.initial, hAN.tail s d] at h
  coordTailHB s d _ h := by
    simp [Launch.initial, parametricCombineS4LaunchWith, coordPendingTail?] at h
  sharedTailHB s d h := by simp [Launch.initial, hST.sharedTail s d] at h
  redWaitHB s _ _ h := by
    simp [Launch.initial, parametricCombineS4LaunchWith, redPendingLoadSlot?] at h
  warpHeadHB s d h := by
    simp [Launch.initial, parametricCombineS4LaunchWith, redWHPos, redTokOfCursor, pos] at h
  coordHeadHB s d _ h := by
    simp [Launch.initial, parametricCombineS4LaunchWith, coordPendingHead?] at h
  headHB s d h := by simp [Launch.initial, hAN.head s d] at h
  senderWaitHB s d _ _ h := by
    simp [Launch.initial, parametricCombineS4LaunchWith, senderPendingSlot?] at h

private theorem slotOrd_append_noAccess {l : Launch S4PC} {h : History} {p : Addr} {occ : Occurrence}
    (H : ∀ i j x y kd1 kd2 m1 m2, i < j → h[i]? = some x → h[j]? = some y →
      x.access p kd1 m1 → y.access p kd2 m2 → SimpleHB l h p i j)
    (hno : ∀ kd m, ¬ occ.access p kd m) :
    ∀ i j x y kd1 kd2 m1 m2, i < j → (h ++ [occ])[i]? = some x → (h ++ [occ])[j]? = some y →
      x.access p kd1 m1 → y.access p kd2 m2 → SimpleHB l (h ++ [occ]) p i j := by
  intro i j x y kd1 kd2 m1 m2 hlt hix hjy hx hy
  rcases getElem?_snoc_cases hix with ⟨_, hix'⟩ | ⟨_, rfl⟩
  · rcases getElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
    · exact simpleHB_append (H i j x y kd1 kd2 m1 m2 hlt hix' hjy' hx hy) occ
    · exact absurd hy (hno kd2 m2)
  · exact absurd hx (hno kd1 m1)

private theorem slotOrd_append_extend {l : Launch S4PC} {h : History} {p : Addr} {occ : Occurrence}
    (H : ∀ i j x y kd1 kd2 m1 m2, i < j → h[i]? = some x → h[j]? = some y →
      x.access p kd1 m1 → y.access p kd2 m2 → SimpleHB l h p i j)
    (hext : ∀ k x kd m, h[k]? = some x → x.access p kd m → SimpleHB l (h ++ [occ]) p k h.length) :
    ∀ i j x y kd1 kd2 m1 m2, i < j → (h ++ [occ])[i]? = some x → (h ++ [occ])[j]? = some y →
      x.access p kd1 m1 → y.access p kd2 m2 → SimpleHB l (h ++ [occ]) p i j := by
  intro i j x y kd1 kd2 m1 m2 hlt hix hjy hx hy
  rcases getElem?_snoc_cases hix with ⟨_, hix'⟩ | ⟨rfl, _⟩
  · rcases getElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨rfl, _⟩
    · exact simpleHB_append (H i j x y kd1 kd2 m1 m2 hlt hix' hjy' hx hy) occ
    · exact hext i x kd1 m1 hix' hx
  · rcases getElem?_snoc_cases hjy with ⟨hj, _⟩ | ⟨rfl, _⟩ <;> omega

private theorem wellTyped_snoc {h : History} {occ : Occurrence}
    (H : ∀ (k : Nat) x, h[k]? = some x → AccessWellTyped n cap x) (hocc : AccessWellTyped n cap occ) :
    ∀ (k : Nat) x, (h ++ [occ])[k]? = some x → AccessWellTyped n cap x := by
  intro k x hkx
  rcases getElem?_snoc_cases hkx with ⟨_, hkx'⟩ | ⟨_, rfl⟩
  · exact H k x hkx'
  · exact hocc

/-- Helper: neutral append preserving all 11 fields of `HBInv`. -/
private theorem hbInv_append_neutral {cfg cfg' : Config S4PC} {occ : Occurrence}
    (H : HBInv n T cap hcap R off cfg)
    (hhist : cfg'.history = cfg.history ++ [occ])
    (hwt : AccessWellTyped n cap occ)
    (hnoSlot : ∀ (s d : Fin n) (sl : Fin cap) kd mo, ¬ occ.access (channelSlot cap s.val d.val sl.val) kd mo)
    (hnoSync : ∀ (s d : Fin n) kd mo,
      (occ.access (channelTail s.val d.val) kd mo → kd.writes = false) ∧
      (occ.access (sharedTail s.val d.val) kd mo → kd.writes = false) ∧
      (occ.access (warpHead s.val d.val) kd mo → kd.writes = false) ∧
      (occ.access (channelHead s.val d.val) kd mo → kd.writes = false))
    (hwrEq : ∀ s d : Fin n, (toProtocolState cap R cfg').written (s, d) = (toProtocolState cap R cfg).written (s, d))
    (hrcEq : ∀ s d : Fin n, redRCount n T cap R s d (cfg'.pc (redAgent s)) = redRCount n T cap R s d (cfg.pc (redAgent s)))
    (hwhEq : ∀ s d : Fin n, redWHPos n T R s d (cfg'.pc (redAgent s)) = redWHPos n T R s d (cfg.pc (redAgent s)))
    (hmEq : ∀ s d : Fin n,
      cfg'.mem.cell (channelTail s.val d.val) = cfg.mem.cell (channelTail s.val d.val) ∧
      cfg'.mem.cell (sharedTail s.val d.val) = cfg.mem.cell (sharedTail s.val d.val) ∧
      cfg'.mem.cell (channelHead s.val d.val) = cfg.mem.cell (channelHead s.val d.val))
    (hct : ∀ (s d : Fin n) nt, coordPendingTail? (cfg'.pc (coordAgent s d)) = some nt →
      coordPendingTail? (cfg.pc (coordAgent s d)) = some nt)
    (hrw : ∀ (s d : Fin n) m, redPendingLoadSlot? cap (cfg'.pc (redAgent s)) = some (d.val, m) →
      redPendingLoadSlot? cap (cfg.pc (redAgent s)) = some (d.val, m))
    (hch : ∀ (s d : Fin n) nt, coordPendingHead? (cfg'.pc (coordAgent s d)) = some nt →
      coordPendingHead? (cfg.pc (coordAgent s d)) = some nt)
    (hsw : ∀ (s d : Fin n) k, senderPendingSlot? (cfg'.pc (senderAgent s d)) = some k →
      senderPendingSlot? (cfg.pc (senderAgent s d)) = some k) :
    HBInv n T cap hcap R off cfg' := by
  refine {
    wellTyped := hhist ▸ wellTyped_snoc H.wellTyped hwt
    slotOrd := fun s d sl => hhist ▸ slotOrd_append_noAccess (H.slotOrd s d sl) (hnoSlot s d sl)
    noReadBefore := fun s d sl hle k x kd mo hkx hp hacc => by
      rw [hhist] at hkx
      rcases getElem?_snoc_cases hkx with ⟨_, hkx'⟩ | ⟨_, rfl⟩
      · exact H.noReadBefore s d sl (hrcEq s d ▸ hle) k x kd mo hkx' hp hacc
      · exact hnoSlot s d sl kd mo hacc
    tailHB := fun s d hpos => by
      rw [(hmEq s d).1] at hpos ⊢; rw [hhist]
      obtain ⟨i, hi, x, hix, hev, hnw, hhb⟩ := H.tailHB s d hpos
      refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hev,
        noWriteAfter_append hnw (fun kd mo ha => (hnoSync s d kd mo).1 ha),
        fun sl hcond k y kd mo hky hp hacc => ?_⟩
      rcases getElem?_snoc_cases hky with ⟨_, hky'⟩ | ⟨_, rfl⟩
      · exact simpleHB_append (hhb sl (by simpa [hwrEq s d] using hcond) k y kd mo hky' hp hacc) occ
      · exact absurd hacc (hnoSlot s d sl kd mo)
    coordTailHB := fun s d nt hpc => by
      rw [hhist]
      obtain ⟨i, hi, x, hix, hp, hhb⟩ := H.coordTailHB s d nt (hct s d nt hpc)
      refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hp,
        fun sl hcond k y kd mo hky hp' hacc => ?_⟩
      rcases getElem?_snoc_cases hky with ⟨_, hky'⟩ | ⟨_, rfl⟩
      · exact simpleHB_append (hhb sl (by simpa [hwrEq s d] using hcond) k y kd mo hky' hp' hacc) occ
      · exact absurd hacc (hnoSlot s d sl kd mo)
    sharedTailHB := fun s d hpos => by
      rw [(hmEq s d).2.1] at hpos ⊢; rw [hhist]
      obtain ⟨i, hi, x, hix, hev, hnw, hhb⟩ := H.sharedTailHB s d hpos
      refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hev,
        noWriteAfter_append hnw (fun kd mo ha => (hnoSync s d kd mo).2.1 ha),
        fun sl hcond k y kd mo hky hp hacc => ?_⟩
      rcases getElem?_snoc_cases hky with ⟨_, hky'⟩ | ⟨_, rfl⟩
      · exact simpleHB_append (hhb sl (by simpa [hwrEq s d] using hcond) k y kd mo hky' hp hacc) occ
      · exact absurd hacc (hnoSlot s d sl kd mo)
    redWaitHB := fun s d m hpc => by
      rw [hhist]
      obtain ⟨i, hi, x, hix, hp, hhb⟩ := H.redWaitHB s d m (hrw s d m hpc)
      refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hp,
        fun k y kd mo hky hp' hacc => ?_⟩
      rcases getElem?_snoc_cases hky with ⟨_, hky'⟩ | ⟨_, rfl⟩
      · exact simpleHB_append (hhb k y kd mo hky' hp' hacc) occ
      · exfalso
        cases hwt (channelSlot cap s.val d.val m) kd mo hacc with
        | readOnly h1 _ => simp [channelSlot] at h1
        | sysSync h1 _ _ => simp [channelSlot] at h1
        | ctaSync _ h1 _ _ _ _ => simp [channelSlot] at h1
        | recvOut _ h1 _ _ => simp [channelSlot] at h1
        | slot s' d' sl' heq _ _ => exact hnoSlot s' d' sl' kd mo (heq ▸ hacc)
    warpHeadHB := fun s d hpos => by
      rw [hwhEq s d] at hpos ⊢; rw [hhist]
      obtain ⟨i, hi, x, hix, hev, hnw, hhb⟩ := H.warpHeadHB s d hpos
      refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hev,
        noWriteAfter_append hnw (fun kd mo ha => (hnoSync s d kd mo).2.2.1 ha),
        fun sl hcond k y kd mo hky hp hacc => ?_⟩
      rcases getElem?_snoc_cases hky with ⟨_, hky'⟩ | ⟨_, rfl⟩
      · exact simpleHB_append (hhb sl (by simpa [hrcEq s d] using hcond) k y kd mo hky' hp hacc) occ
      · exact absurd hacc (hnoSlot s d sl kd mo)
    coordHeadHB := fun s d nt hpc => by
      rw [hhist]
      obtain ⟨i, hi, x, hix, hp, hhb⟩ := H.coordHeadHB s d nt (hch s d nt hpc)
      refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hp,
        fun sl hcond k y kd mo hky hp' hacc => ?_⟩
      rcases getElem?_snoc_cases hky with ⟨_, hky'⟩ | ⟨_, rfl⟩
      · exact simpleHB_append (hhb sl (by simpa [hrcEq s d] using hcond) k y kd mo hky' hp' hacc) occ
      · exact absurd hacc (hnoSlot s d sl kd mo)
    headHB := fun s d hpos => by
      rw [(hmEq s d).2.2] at hpos ⊢; rw [hhist]
      obtain ⟨i, hi, x, hix, hev, hnw, hhb⟩ := H.headHB s d hpos
      refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hev,
        noWriteAfter_append hnw (fun kd mo ha => (hnoSync s d kd mo).2.2.2 ha),
        fun sl hcond k y kd mo hky hp hacc => ?_⟩
      rcases getElem?_snoc_cases hky with ⟨_, hky'⟩ | ⟨_, rfl⟩
      · exact simpleHB_append (hhb sl (by simpa [hrcEq s d] using hcond) k y kd mo hky' hp hacc) occ
      · exact absurd hacc (hnoSlot s d sl kd mo)
    senderWaitHB := fun s d k hcapk hpc => by
      rw [hhist]
      obtain ⟨i, hi, x, hix, hp, hhb⟩ := H.senderWaitHB s d k hcapk (hsw s d k hpc)
      refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hp,
        fun j y kd mo hjy hp' hacc => ?_⟩
      rcases getElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
      · exact simpleHB_append (hhb j y kd mo hjy' hp' hacc) occ
      · exact absurd hacc (hnoSlot s d ⟨k % cap, Nat.mod_lt _ hcap⟩ kd mo)
  }

private theorem syncEdge_sys {p q : Addr} {a b : Agent} {bound : Nat} :
    SyncEdge .global p
      (a, .access .store q (.atomic .sys .release))
      (b, .wait (.word q) .ge bound (.atomic .sys .acquire)) :=
  ⟨.word q, .atomic .sys .release, .atomic .sys .acquire, rfl, rfl,
    ⟨rfl, rfl, trivial, trivial⟩⟩

private theorem syncEdge_cta {p q : Addr} {a b : Agent} {c : Cta} {bound : Nat}
    (ha : a.cta? = some c) (hb : b.cta? = some c) :
    SyncEdge .global p
      (a, .access .store q (.atomic .cta .release))
      (b, .wait (.word q) .ge bound (.atomic .cta .acquire)) :=
  ⟨.word q, .atomic .cta .release, .atomic .cta .acquire, rfl, rfl,
    ⟨rfl, rfl, ⟨by simp [ha], ha.trans hb.symm⟩, ⟨by simp [ha], ha.trans hb.symm⟩⟩⟩

private theorem slot_ne_mod {cap a b : Nat} (hcap : 0 < cap) (hab : a < b) (hba : b < a + cap) :
    a % cap ≠ b % cap :=
  fun h => slot_ne cap hcap hab hba (Fin.ext h)

private theorem channelSlot_eq_inv {cap s1 d1 m1 s2 d2 m2 : Nat}
    (hm1 : m1 < cap) (hm2 : m2 < cap)
    (heq : channelSlot cap s1 d1 m1 = channelSlot cap s2 d2 m2) :
    s1 = s2 ∧ d1 = d2 ∧ m1 = m2 := by
  have hsp : Space.global s1 = Space.global s2 := congrArg Addr.space heq
  have hoff : d1 * cap + m1 = d2 * cap + m2 := congrArg Addr.offset heq
  cases hsp
  have hcap : 0 < cap := Nat.lt_of_le_of_lt (Nat.zero_le m1) hm1
  have hdiv : d1 = d2 := by
    have h1 : (d1 * cap + m1) / cap = d1 := by
      rw [Nat.mul_comm, Nat.mul_add_div hcap, Nat.div_eq_of_lt hm1, Nat.add_zero]
    have h2 : (d2 * cap + m2) / cap = d2 := by
      rw [Nat.mul_comm, Nat.mul_add_div hcap, Nat.div_eq_of_lt hm2, Nat.add_zero]
    rw [← h1, hoff, h2]
  subst hdiv
  exact ⟨rfl, rfl, by omega⟩

private theorem redRCount_le_stST (hAN : AfterNotifyS4 n T R σ₀)
    (hRL : RowLayoutS4 n T R off back σ₀) (hST : StartS4 n σ₀)
    {cfg : Config S4PC} (inv : ExecInv n T cap hcap R off back hr cp σ₀ cfg) (s d : Fin n) :
    redRCount n T cap R s d (cfg.pc (redAgent s)) ≤ (toProtocolState cap R cfg).sharedTail (s, d) := by
  have hpi := execInv_paramInv hAN hRL hST inv
  have hcons := hpi.consumed s d
  have hmemST := coord_memST_le_stST (cap := cap) (inv.coord s d)
  rcases inv.red s with ⟨hnone, _⟩ | ⟨ph, hpc, hph⟩
  · have htok : (toProtocolState cap R cfg).tok s = T := by simp [toProtocolState, hnone, redTokOfCursor]
    rw [htok] at hcons; simpa [redRCount, hnone] using hcons
  · rcases hpc with hpc | ⟨hpc, hlt⟩
    · cases ph with
      | loadSH t d' acc sh =>
        have htok : (toProtocolState cap R cfg).tok s = t := by simp [toProtocolState, hpc, redTokOfCursor]
        rw [htok] at hcons
        simp only [redRCount, hpc]
        by_cases ht : t < T
        · simp only [ht, ↓reduceDIte]
          split_ifs with hcond
          · have hlt' := (hph.2.2.2 ht).2.2.1 d hcond.1 hcond.2; omega
          · omega
        · have hteq : t = T := by omega
          simp [ht, hteq] at hcons ⊢; exact hcons
      | waitST t d' acc sh e =>
        obtain ⟨_, ht, hd', _, _, _, hltST, _⟩ := hph
        have htok : (toProtocolState cap R cfg).tok s = t := by simp [toProtocolState, hpc, redTokOfCursor]
        rw [htok] at hcons
        simp only [redRCount, hpc, ht, ↓reduceDIte]
        split_ifs with hcond
        · have hlt' := hltST d hcond.1 hcond.2; omega
        · omega
      | loadSlot t d' acc sh e =>
        obtain ⟨_, ht, hd', _, _, _, hltST, _⟩ := hph
        have htok : (toProtocolState cap R cfg).tok s = t := by simp [toProtocolState, hpc, redTokOfCursor]
        rw [htok] at hcons
        simp only [redRCount, hpc, ht, ↓reduceDIte]
        split_ifs with hcond
        · have hlt' := hltST d (Nat.le_of_lt hcond.1) hcond.2; omega
        · omega
      | storeOut t acc sh =>
        obtain ⟨_, ht, _, _⟩ := hph
        have hacc : (toProtocolState cap R cfg).acc s = some (fun _ => acc) := by
          simp [toProtocolState, hpc, redAccOfCursor]
        obtain ⟨t', ht', hready, _⟩ := hpi.acc s _ hacc
        have htok : (toProtocolState cap R cfg).tok s = t := by simp [toProtocolState, hpc, redTokOfCursor]
        rw [htok] at ht' hcons
        have hteq : t' = ⟨t, ht⟩ := Fin.ext ht'.symm
        subst hteq
        simp only [redRCount, hpc]
        rw [pos_succ R s d ⟨t, ht⟩]
        split_ifs with hd
        · have := hready d hd; omega
        · omega
      | storeWH t d' sh =>
        have htok : (toProtocolState cap R cfg).tok s = t + 1 := by simp [toProtocolState, hpc, redTokOfCursor]
        rw [htok] at hcons; simpa [redRCount, hpc] using hcons
    · cases ph with
      | loadSH t d' acc sh =>
        have ht : t < T := hlt
        obtain ⟨hd', _, hltST, _⟩ := hph.2.2.2 ht
        have hdiv : (t * n + d') / n = t := by
          rw [Nat.mul_comm, Nat.mul_add_div (Nat.lt_of_le_of_lt (Nat.zero_le d') hd'),
            Nat.div_eq_of_lt hd', Nat.add_zero]
        have hmod : (t * n + d') % n = d' := by
          rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hd']
        have htok : (toProtocolState cap R cfg).tok s = t := by
          simp [toProtocolState, hpc, redNextWithCta, ht, Next.cursor, redTokOfCursor, sendHeadAddr, hdiv]
        rw [htok] at hcons
        simp only [redRCount, hpc, redNextWithCta, ht, ↓reduceIte, Next.cursor, sendHeadAddr, hdiv, hmod,
          ↓reduceDIte]
        split_ifs with hcond
        · have hlt' := hltST d hcond.1 hcond.2; omega
        · omega
      | waitST t d' acc sh e =>
        obtain ⟨_, ht, hd', _, _, _, hltST, _⟩ := hph
        have htok : (toProtocolState cap R cfg).tok s = t := by
          simp [toProtocolState, hpc, redNextWithCta, Next.cursor, redTokOfCursor]
        rw [htok] at hcons
        simp only [redRCount, hpc, redNextWithCta, Next.cursor, ht, ↓reduceDIte]
        split_ifs with hcond
        · have hlt' := hltST d hcond.1 hcond.2; omega
        · omega
      | loadSlot t d' acc sh e =>
        obtain ⟨_, ht, hd', _, _, _, hltST, _⟩ := hph
        have hdiv : (d' * cap + e.toNat % cap) / cap = d' := by
          rw [Nat.mul_comm, Nat.mul_add_div hcap, Nat.div_eq_of_lt (Nat.mod_lt _ hcap), Nat.add_zero]
        have htok : (toProtocolState cap R cfg).tok s = t := by
          simp only [toProtocolState, hpc, redNextWithCta, Next.cursor, redTokOfCursor, channelSlot,
            String.reduceEq, ↓reduceIte, redAdvancePeer]
          split_ifs <;> rfl
        rw [htok] at hcons
        by_cases hn : d' + 1 < n
        · simp only [redRCount, hpc, redNextWithCta, Next.cursor, channelSlot, String.reduceEq, ↓reduceIte,
            hdiv, redAdvancePeer, hn, ht, ↓reduceDIte]
          split_ifs with hcond
          · have hlt' := hltST d (Nat.le_of_lt hcond.1) hcond.2; omega
          · omega
        · simp only [redRCount, hpc, redNextWithCta, Next.cursor, channelSlot, String.reduceEq, ↓reduceIte,
            hdiv, redAdvancePeer, hn, ht, ↓reduceDIte]
          split_ifs with hcond
          · have hlt' := hltST d (Nat.le_of_lt hcond.1) hcond.2; omega
          · omega
      | storeOut t acc sh =>
        obtain ⟨_, ht, _, _⟩ := hph
        have hacc : (toProtocolState cap R cfg).acc s = some (fun _ => acc) := by
          simp [toProtocolState, hpc, redNextWithCta, Next.cursor, redAccOfCursor, recvOut]
        obtain ⟨t', ht', hready, _⟩ := hpi.acc s _ hacc
        have htok : (toProtocolState cap R cfg).tok s = t := by
          simp [toProtocolState, hpc, redNextWithCta, Next.cursor, redTokOfCursor, recvOut]
        rw [htok] at ht' hcons
        have hteq : t' = ⟨t, ht⟩ := Fin.ext ht'.symm
        subst hteq
        simp only [redRCount, hpc, redNextWithCta, Next.cursor, recvOut, ↓reduceIte]
        rw [pos_succ R s d ⟨t, ht⟩]
        split_ifs with hd
        · have := hready d hd; omega
        · omega
      | storeWH t d' sh =>
        have htok : (toProtocolState cap R cfg).tok s = t + 1 := by
          simp only [toProtocolState, hpc, redNextWithCta, Next.cursor, redTokOfCursor, warpHead,
            String.reduceEq, ↓reduceIte]
          split_ifs <;> rfl
        rw [htok] at hcons
        simp only [redRCount, hpc, redNextWithCta, Next.cursor, warpHead, String.reduceEq, ↓reduceIte]
        split_ifs <;> simpa using hcons

private theorem redWHPos_le_redRCount {cfg : Config S4PC}
    (inv : ExecInv n T cap hcap R off back hr cp σ₀ cfg) (s d : Fin n) :
    redWHPos n T R s d (cfg.pc (redAgent s)) ≤ redRCount n T cap R s d (cfg.pc (redAgent s)) := by
  rcases inv.red s with ⟨hnone, _⟩ | ⟨ph, hpc, hph⟩
  · simp [redWHPos, redRCount, redTokOfCursor, hnone]
  · rcases hpc with hpc | ⟨hpc, hlt⟩
    · cases ph with
      | loadSH t d' _ _ =>
        simp only [redWHPos, redRCount, redTokOfCursor, hpc]
        by_cases ht : t < T
        · simp [ht]
        · have hteq : t = T := by omega
          simp [ht, hteq]
      | waitST t _ _ _ _ =>
        obtain ⟨_, ht, _⟩ := hph; simp [redWHPos, redRCount, redTokOfCursor, hpc, ht]
      | loadSlot t _ _ _ _ =>
        obtain ⟨_, ht, _⟩ := hph; simp [redWHPos, redRCount, redTokOfCursor, hpc, ht]
      | storeOut t _ _ =>
        simp only [redWHPos, redRCount, redTokOfCursor, hpc]; exact pos_mono R s d (Nat.le_succ t)
      | storeWH t d' _ =>
        simp only [redWHPos, redRCount, hpc]
        split_ifs
        · exact le_rfl
        · exact pos_mono R s d (Nat.le_succ t)
    · cases ph with
      | loadSH t d' _ _ =>
        have ht : t < T := hlt
        obtain ⟨hd', _⟩ := hph.2.2.2 ht
        have hdiv : (t * n + d') / n = t := by
          rw [Nat.mul_comm, Nat.mul_add_div (Nat.lt_of_le_of_lt (Nat.zero_le d') hd'),
            Nat.div_eq_of_lt hd', Nat.add_zero]
        simp [redWHPos, redRCount, redTokOfCursor, hpc, redNextWithCta, ht, Next.cursor, sendHeadAddr, hdiv]
      | waitST t _ _ _ _ =>
        obtain ⟨_, ht, _⟩ := hph
        simp [redWHPos, redRCount, redTokOfCursor, hpc, redNextWithCta, Next.cursor, ht]
      | loadSlot t d' _ _ e =>
        obtain ⟨_, ht, _⟩ := hph
        have hdiv : (d' * cap + e.toNat % cap) / cap = d' := by
          rw [Nat.mul_comm, Nat.mul_add_div hcap, Nat.div_eq_of_lt (Nat.mod_lt _ hcap), Nat.add_zero]
        simp only [redWHPos, redRCount, redTokOfCursor, hpc, redNextWithCta, Next.cursor, channelSlot,
          String.reduceEq, ↓reduceIte, redAdvancePeer, hdiv]
        split_ifs <;> simp [ht]
      | storeOut t _ _ =>
        simp only [redWHPos, redRCount, redTokOfCursor, hpc, redNextWithCta, Next.cursor, recvOut,
          String.reduceEq, ↓reduceIte]
        exact pos_mono R s d (Nat.le_succ t)
      | storeWH t d' _ =>
        simp only [redWHPos, redRCount, hpc, redNextWithCta, Next.cursor, warpHead, String.reduceEq, ↓reduceIte]
        split_ifs <;> first | exact le_rfl | exact pos_mono R s d (Nat.le_succ t)

private theorem red_memWH_eq_redWHPos (hAN : AfterNotifyS4 n T R σ₀)
    (hRL : RowLayoutS4 n T R off back σ₀) (hST : StartS4 n σ₀)
    {cfg : Config S4PC} (inv : ExecInv n T cap hcap R off back hr cp σ₀ cfg)
    {s d : Fin n} (hlt : pos R s d ((toProtocolState cap R cfg).tok s) < count R s d) :
    readNatCell (cfg.mem.cell (warpHead s.val d.val)) = redWHPos n T R s d (cfg.pc (redAgent s)) := by
  have hpi := execInv_paramInv hAN hRL hST inv
  have hwhPos : (toProtocolState cap R cfg).warpHead (s, d) =
      pos R s d ((toProtocolState cap R cfg).tok s) := by
    rcases hpi.warp s d with h1 | h2
    · exact h1
    · omega
  rcases inv.red s with ⟨hnone, hw⟩ | ⟨ph, hpc, hph⟩
  · rw [hw d, hwhPos]; simp [toProtocolState, hnone, redWHPos]
  · cases ph with
    | loadSH _ _ _ _ =>
      rw [hph.2.2.1 d, hwhPos]
      rcases hpc with hpc | ⟨hpc, ht⟩
      · simp [toProtocolState, hpc, redWHPos]
      · simp [toProtocolState, hpc, redNextWithCta, ht, Next.cursor, redWHPos, sendHeadAddr]
    | waitST _ _ _ _ _ =>
      rw [hph.1 d, hwhPos]
      rcases hpc with hpc | ⟨hpc, _⟩
      · simp [toProtocolState, hpc, redWHPos]
      · simp [toProtocolState, hpc, redNextWithCta, Next.cursor, redWHPos]
    | loadSlot _ _ _ _ _ =>
      rw [hph.1 d, hwhPos]
      rcases hpc with hpc | ⟨hpc, _⟩
      · simp [toProtocolState, hpc, redWHPos]
      · simp [toProtocolState, hpc, redNextWithCta, Next.cursor, redWHPos, channelSlot]
    | storeOut _ _ _ =>
      rw [hph.1 d, hwhPos]
      rcases hpc with hpc | ⟨hpc, _⟩
      · simp [toProtocolState, hpc, redWHPos]
      · simp [toProtocolState, hpc, redNextWithCta, Next.cursor, redWHPos, redTokOfCursor, recvOut, String.reduceEq]
    | storeWH t' d' sh' =>
      obtain ⟨ht', hd', hsh', hlt', hge'⟩ := hph
      have hpc' : cfg.pc (redAgent s) = some (.ready (.red (.storeWH t' d' sh'))) ∨
          cfg.pc (redAgent s) = (redNextWithCta n T cap s (.storeWH t' d' sh') cp).cursor :=
        hpc.imp id And.left
      obtain ⟨htok, hwh⟩ := red_storeWH_tok_wh (R := R) hpc' hlt'
      have hwhDef : redWHPos n T R s d (cfg.pc (redAgent s)) =
          if d.val < d' then pos R s d (t' + 1) else pos R s d t' := by
        rcases hpc' with hpc' | hpc'
        · simp [redWHPos, hpc']
        · simp only [redWHPos, hpc', redNextWithCta, Next.cursor, warpHead, ↓reduceIte]
          split_ifs <;> simp
      rw [hwhDef]
      by_cases hdd : d.val < d'
      · simp only [hdd, ↓reduceIte]
        rw [hlt' d hdd, ← hwh d, hwhPos, htok]
      · simp only [hdd, ↓reduceIte]
        rcases hge' d (by omega) with h1 | h2
        · exact h1
        · have hm : pos R s d t' ≤ pos R s d (t' + 1) := pos_mono R s d (Nat.le_succ t')
          rw [htok] at hlt; omega

/-- `HBInv` preservation across every S4 `step` of `parametricCombineS4Launch`. -/
private theorem hbInv_step (hAN : AfterNotifyS4 n T R σ₀)
    (hRL : RowLayoutS4 n T R off back σ₀) (hST : StartS4 n σ₀)
    {cfg cfg' : Config S4PC} {c : Choice}
    (inv : ExecInv n T cap hcap R off back false false σ₀ cfg)
    (H : HBInv n T cap hcap R off cfg)
    (hstep : step (parametricCombineS4Launch n T cap hcap R off) cfg c cfg') :
    HBInv n T cap hcap R off cfg' := by
  have hpi := execInv_paramInv hAN hRL hST inv
  cases hstep with
  | @segment a pc seg mem atPC code _ _ success =>
    have hseg := execInv_segment inv atPC code success
    have hmemEq : mem = cfg.mem := by
      rw [code] at success
      simp [LW, parametricCombineS4LaunchWith, parametricCombineProgram, idleSegment] at success
      exact success.symm
    have hreadEmpty : seg.reads cfg.mem = ∅ := by rw [code]; rfl
    have hwriteEmpty : seg.writes cfg.mem = ∅ := by rw [code]; rfl
    apply hbInv_append_neutral H rfl
    · intro p kd m hacc; cases kd <;> cases m <;> simp [Occurrence.access, hreadEmpty, hwriteEmpty] at hacc
    · intro s d sl kd mo hacc; cases kd <;> cases mo <;> simp [Occurrence.access, hreadEmpty, hwriteEmpty] at hacc
    · intro s d kd mo
      exact ⟨fun h => by cases kd <;> cases mo <;> simp [Occurrence.access, hreadEmpty, hwriteEmpty] at h,
             fun h => by cases kd <;> cases mo <;> simp [Occurrence.access, hreadEmpty, hwriteEmpty] at h,
             fun h => by cases kd <;> cases mo <;> simp [Occurrence.access, hreadEmpty, hwriteEmpty] at h,
             fun h => by cases kd <;> cases mo <;> simp [Occurrence.access, hreadEmpty, hwriteEmpty] at h⟩
    · intro s d; exact congrArg (fun st => st.written (s, d)) hseg.1
    · intro s d
      by_cases ha : redAgent s = a
      · subst ha
        rcases inv.red s with ⟨hnone, _⟩ | ⟨ph, hpc, hph⟩
        · rw [atPC] at hnone; cases hnone
        · rcases hpc with hpc | ⟨hpc, _⟩
          · rw [atPC] at hpc; cases hpc
            simp only [Function.update_self, parametricCombineS4Launch, parametricCombineS4LaunchWith,
              program_next_red, atPC]
            unfold redNext
            cases ph with
            | loadSH tok d' acc sh =>
              by_cases ht : tok < T
              · obtain ⟨hd', _⟩ := hph.2.2.2 ht
                have hdiv : (tok * n + d') / n = tok := by
                  rw [Nat.mul_comm, Nat.mul_add_div (Nat.lt_of_le_of_lt (Nat.zero_le d') hd'),
                    Nat.div_eq_of_lt hd', Nat.add_zero]
                have hmod : (tok * n + d') % n = d' := by
                  rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hd']
                simp [ht, Next.cursor, redRCount, sendHeadAddr, hdiv, hmod]
              · simp [ht, Next.cursor, redRCount]
            | waitST _ _ _ _ _ => simp [Next.cursor, redRCount]
            | loadSlot tok d' acc sh e =>
              have hdiv : (d' * cap + e.toNat % cap) / cap = d' := by
                rw [Nat.mul_comm, Nat.mul_add_div hcap, Nat.div_eq_of_lt (Nat.mod_lt _ hcap), Nat.add_zero]
              simp only [Next.cursor, redRCount, channelSlot, String.reduceEq, ↓reduceIte, hdiv, redAdvancePeer]
              split_ifs <;> rfl
            | storeOut _ _ _ => simp [Next.cursor, redRCount, recvOut]
            | storeWH _ _ _ =>
              simp only [Next.cursor, redRCount, warpHead, String.reduceEq, ↓reduceIte]
              split_ifs <;> rfl
          · exact absurd (hpc.symm.trans atPC) (next_cursor_ne_ready _ _)
      · simp [Function.update_of_ne ha]
    · intro s d
      by_cases ha : redAgent s = a
      · subst ha
        rcases inv.red s with ⟨hnone, _⟩ | ⟨ph, hpc, hph⟩
        · rw [atPC] at hnone; cases hnone
        · rcases hpc with hpc | ⟨hpc, _⟩
          · rw [atPC] at hpc; cases hpc
            simp only [Function.update_self, parametricCombineS4Launch, parametricCombineS4LaunchWith,
              program_next_red, atPC]
            unfold redNext
            cases ph with
            | loadSH tok d' acc sh =>
              by_cases ht : tok < T
              · obtain ⟨hd', _⟩ := hph.2.2.2 ht
                have hdiv : (tok * n + d') / n = tok := by
                  rw [Nat.mul_comm, Nat.mul_add_div (Nat.lt_of_le_of_lt (Nat.zero_le d') hd'),
                    Nat.div_eq_of_lt hd', Nat.add_zero]
                simp [ht, Next.cursor, redWHPos, redTokOfCursor, sendHeadAddr, hdiv]
              · have hteq : tok = T := by omega
                simp [ht, Next.cursor, redWHPos, redTokOfCursor, hteq]
            | waitST _ _ _ _ _ => simp [Next.cursor, redWHPos, redTokOfCursor]
            | loadSlot _ _ _ _ _ =>
              simp only [Next.cursor, redWHPos, redTokOfCursor, channelSlot, String.reduceEq, ↓reduceIte, redAdvancePeer]
              split_ifs <;> rfl
            | storeOut _ _ _ => simp [Next.cursor, redWHPos, redTokOfCursor, recvOut]
            | storeWH _ _ _ =>
              simp only [Next.cursor, redWHPos, warpHead, String.reduceEq, ↓reduceIte]
              split_ifs <;> simp
          · exact absurd (hpc.symm.trans atPC) (next_cursor_ne_ready _ _)
      · simp [Function.update_of_ne ha]
    · intro s d; simp [hmemEq]
    · intro s d nt hpc'
      by_cases ha : coordAgent s d = a
      · subst ha
        simp only [Function.update_self] at hpc'
        rcases inv.coord s d with ⟨hnone, _⟩ | ⟨ph, hpc, _⟩
        · rw [atPC] at hnone; cases hnone
        · rcases hpc with hpc | ⟨hpc, _⟩
          · rw [atPC] at hpc; cases hpc
            simp only [parametricCombineS4Launch, parametricCombineS4LaunchWith, program_next_coord] at hpc'
            unfold coordNext at hpc'
            cases ph with
            | waitTail cur =>
              by_cases hlt : cur < count R s d <;> simp [hlt, Next.cursor, coordPendingTail?] at hpc'
            | pubShared cur newTail =>
              simp only [Next.cursor, coordPendingTail?, sharedTail, ↓reduceIte, readNatCell_nat,
                Option.some.injEq] at hpc'
              subst hpc'; simp [atPC, coordPendingTail?]
            | waitWarpHead _ => simp [Next.cursor, coordPendingTail?] at hpc'
            | pubHead _ => simp [Next.cursor, coordPendingTail?, channelHead] at hpc'
          · exact absurd (hpc.symm.trans atPC) (next_cursor_ne_ready _ _)
      · simpa [Function.update_of_ne ha] using hpc'
    · intro s d m hpc'
      by_cases ha : redAgent s = a
      · subst ha
        simp only [Function.update_self] at hpc'
        rcases inv.red s with ⟨hnone, _⟩ | ⟨ph, hpc, _⟩
        · rw [atPC] at hnone; cases hnone
        · rcases hpc with hpc | ⟨hpc, _⟩
          · rw [atPC] at hpc; cases hpc
            simp only [parametricCombineS4Launch, parametricCombineS4LaunchWith, program_next_red] at hpc'
            unfold redNext at hpc'
            cases ph with
            | loadSH tok _ _ _ =>
              by_cases ht : tok < T <;> simp [ht, Next.cursor, redPendingLoadSlot?, sendHeadAddr] at hpc'
            | waitST _ _ _ _ _ => simp [Next.cursor, redPendingLoadSlot?] at hpc'
            | loadSlot tok d' acc sh e =>
              have hdiv : (d' * cap + e.toNat % cap) / cap = d' := by
                rw [Nat.mul_comm, Nat.mul_add_div hcap, Nat.div_eq_of_lt (Nat.mod_lt _ hcap), Nat.add_zero]
              have hmod : (d' * cap + e.toNat % cap) % cap = e.toNat % cap := by
                rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt (Nat.mod_lt _ hcap)]
              simp only [Next.cursor, redPendingLoadSlot?, channelSlot, ↓reduceIte, hdiv, hmod,
                Option.some.injEq, Prod.mk.injEq] at hpc'
              obtain ⟨rfl, rfl⟩ := hpc'
              simp [atPC, redPendingLoadSlot?]
            | storeOut _ _ _ => simp [Next.cursor, redPendingLoadSlot?, recvOut] at hpc'
            | storeWH _ _ _ => simp [Next.cursor, redPendingLoadSlot?, warpHead] at hpc'
          · exact absurd (hpc.symm.trans atPC) (next_cursor_ne_ready _ _)
      · simpa [Function.update_of_ne ha] using hpc'
    · intro s d nt hpc'
      by_cases ha : coordAgent s d = a
      · subst ha
        simp only [Function.update_self] at hpc'
        rcases inv.coord s d with ⟨hnone, _⟩ | ⟨ph, hpc, _⟩
        · rw [atPC] at hnone; cases hnone
        · rcases hpc with hpc | ⟨hpc, _⟩
          · rw [atPC] at hpc; cases hpc
            simp only [parametricCombineS4Launch, parametricCombineS4LaunchWith, program_next_coord] at hpc'
            unfold coordNext at hpc'
            cases ph with
            | waitTail cur =>
              by_cases hlt : cur < count R s d <;> simp [hlt, Next.cursor, coordPendingHead?] at hpc'
            | pubShared _ _ => simp [Next.cursor, coordPendingHead?, sharedTail] at hpc'
            | waitWarpHead _ => simp [Next.cursor, coordPendingHead?] at hpc'
            | pubHead newTail =>
              simp only [Next.cursor, coordPendingHead?, channelHead, ↓reduceIte, readNatCell_nat,
                Option.some.injEq] at hpc'
              subst hpc'; simp [atPC, coordPendingHead?]
          · exact absurd (hpc.symm.trans atPC) (next_cursor_ne_ready _ _)
      · simpa [Function.update_of_ne ha] using hpc'
    · intro s d k hpc'
      by_cases ha : senderAgent s d = a
      · subst ha
        simp only [Function.update_self] at hpc'
        rcases inv.sender s d with ⟨hnone, _⟩ | ⟨k', ph, hpc, _, _⟩
        · rw [atPC] at hnone; cases hnone
        · rcases hpc with hpc | ⟨hpc, _⟩
          · rw [atPC] at hpc; cases hpc
            simp only [parametricCombineS4Launch, parametricCombineS4LaunchWith, program_next_sender] at hpc'
            unfold senderNext at hpc'
            split_ifs at hpc'
            · cases ph with
              | waitRoom => simp [Next.cursor, senderPendingSlot?] at hpc'
              | loadX =>
                simp only [Next.cursor, senderPendingSlot?, Option.some.injEq] at hpc'
                subst hpc'; simp [atPC, senderPendingSlot?]
              | storeSlot _ =>
                simp only [Next.cursor, senderPendingSlot?, Option.some.injEq] at hpc'
                subst hpc'; simp [atPC, senderPendingSlot?]
              | pubTail => simp [Next.cursor, senderPendingSlot?] at hpc'
            · simp [Next.cursor, senderPendingSlot?] at hpc'
          · exact absurd (hpc.symm.trans atPC) (next_cursor_ne_ready _ _)
      · simpa [Function.update_of_ne ha] using hpc'
  | @fire a h t kcont _ _ atPC _ hgroup =>
    have hstartSome : (parametricCombineStart n a).isSome := by
      by_contra hn
      have hnone : parametricCombineStart n a = none := by
        cases hs : parametricCombineStart n a <;> simp_all
      rw [inv.other_none a hnone] at atPC; cases atPC
    -- Compact helper: preserve `tailHB` for unchanged channel `(s', d')`
    have keepTail : ∀ {cfg' : Config S4PC} {occ : Occurrence} (s' d' : Fin n),
        cfg'.history = cfg.history ++ [occ] →
        cfg'.mem.cell (channelTail s'.val d'.val) = cfg.mem.cell (channelTail s'.val d'.val) →
        (∀ kd mo, occ.access (channelTail s'.val d'.val) kd mo → kd.writes = false) →
        (∀ sl : Fin cap,
          (∀ w, readNatCell (cfg.mem.cell (channelTail s'.val d'.val)) ≤ w →
            w < (toProtocolState cap R cfg').written (s', d') → w % cap ≠ sl.val) →
          (∀ w, readNatCell (cfg.mem.cell (channelTail s'.val d'.val)) ≤ w →
            w < (toProtocolState cap R cfg).written (s', d') → w % cap ≠ sl.val) ∧
          (∀ kd mo, occ.program? = some (senderAgent s' d') →
            ¬ occ.access (channelSlot cap s'.val d'.val sl.val) kd mo)) →
        0 < readNatCell (cfg'.mem.cell (channelTail s'.val d'.val)) →
        ∃ i < cfg'.history.length, ∃ x, cfg'.history[i]? = some x ∧
          x.event? = some (senderAgent s' d', .access .store (channelTail s'.val d'.val) (.atomic .sys .release)) ∧
          NoWriteAfter cfg'.history i (channelTail s'.val d'.val) ∧
          ∀ sl : Fin cap,
            (∀ w, readNatCell (cfg'.mem.cell (channelTail s'.val d'.val)) ≤ w →
              w < (toProtocolState cap R cfg').written (s', d') → w % cap ≠ sl.val) →
            ∀ k y kd mo, cfg'.history[k]? = some y → y.program? = some (senderAgent s' d') →
              y.access (channelSlot cap s'.val d'.val sl.val) kd mo →
              SimpleHB (parametricCombineS4Launch n T cap hcap R off) cfg'.history
                (channelSlot cap s'.val d'.val sl.val) k i := by
      intro cfg' occ s' d' hhist hm hnw hslot hpos
      rw [hm] at hpos ⊢; rw [hhist]
      obtain ⟨i, hi, x, hix, hev, hnwa, hhb⟩ := H.tailHB s' d' hpos
      refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hev,
        noWriteAfter_append hnwa hnw, fun sl hcond k y kd mo hky hp hacc => ?_⟩
      obtain ⟨hcond0, hno⟩ := hslot sl hcond
      rcases getElem?_snoc_cases hky with ⟨_, hky'⟩ | ⟨_, rfl⟩
      · exact simpleHB_append (hhb sl hcond0 k y kd mo hky' hp hacc) occ
      · exact absurd hacc (hno kd mo hp)
    have keepCoordTail : ∀ {cfg' : Config S4PC} {occ : Occurrence} (s' d' : Fin n) (nt : Nat),
        cfg'.history = cfg.history ++ [occ] →
        coordPendingTail? (cfg.pc (coordAgent s' d')) = some nt →
        (∀ sl : Fin cap,
          (∀ w, nt ≤ w → w < (toProtocolState cap R cfg').written (s', d') → w % cap ≠ sl.val) →
          (∀ w, nt ≤ w → w < (toProtocolState cap R cfg).written (s', d') → w % cap ≠ sl.val) ∧
          (∀ kd mo, occ.program? = some (senderAgent s' d') →
            ¬ occ.access (channelSlot cap s'.val d'.val sl.val) kd mo)) →
        ∃ i < cfg'.history.length, ∃ x, cfg'.history[i]? = some x ∧
          x.program? = some (coordAgent s' d') ∧
          ∀ sl : Fin cap,
            (∀ w, nt ≤ w → w < (toProtocolState cap R cfg').written (s', d') → w % cap ≠ sl.val) →
            ∀ k y kd mo, cfg'.history[k]? = some y → y.program? = some (senderAgent s' d') →
              y.access (channelSlot cap s'.val d'.val sl.val) kd mo →
              SimpleHB (parametricCombineS4Launch n T cap hcap R off) cfg'.history
                (channelSlot cap s'.val d'.val sl.val) k i := by
      intro cfg' occ s' d' nt hhist hpc hslot
      rw [hhist]
      obtain ⟨i, hi, x, hix, hp, hhb⟩ := H.coordTailHB s' d' nt hpc
      refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hp,
        fun sl hcond k y kd mo hky hp' hacc => ?_⟩
      obtain ⟨hcond0, hno⟩ := hslot sl hcond
      rcases getElem?_snoc_cases hky with ⟨_, hky'⟩ | ⟨_, rfl⟩
      · exact simpleHB_append (hhb sl hcond0 k y kd mo hky' hp' hacc) occ
      · exact absurd hacc (hno kd mo hp')
    have keepSharedTail : ∀ {cfg' : Config S4PC} {occ : Occurrence} (s' d' : Fin n),
        cfg'.history = cfg.history ++ [occ] →
        cfg'.mem.cell (sharedTail s'.val d'.val) = cfg.mem.cell (sharedTail s'.val d'.val) →
        (∀ kd mo, occ.access (sharedTail s'.val d'.val) kd mo → kd.writes = false) →
        (∀ sl : Fin cap,
          (∀ w, readNatCell (cfg.mem.cell (sharedTail s'.val d'.val)) ≤ w →
            w < (toProtocolState cap R cfg').written (s', d') → w % cap ≠ sl.val) →
          (∀ w, readNatCell (cfg.mem.cell (sharedTail s'.val d'.val)) ≤ w →
            w < (toProtocolState cap R cfg).written (s', d') → w % cap ≠ sl.val) ∧
          (∀ kd mo, occ.program? = some (senderAgent s' d') →
            ¬ occ.access (channelSlot cap s'.val d'.val sl.val) kd mo)) →
        0 < readNatCell (cfg'.mem.cell (sharedTail s'.val d'.val)) →
        ∃ i < cfg'.history.length, ∃ x, cfg'.history[i]? = some x ∧
          x.event? = some (coordAgent s' d', .access .store (sharedTail s'.val d'.val) (.atomic .cta .release)) ∧
          NoWriteAfter cfg'.history i (sharedTail s'.val d'.val) ∧
          ∀ sl : Fin cap,
            (∀ w, readNatCell (cfg'.mem.cell (sharedTail s'.val d'.val)) ≤ w →
              w < (toProtocolState cap R cfg').written (s', d') → w % cap ≠ sl.val) →
            ∀ k y kd mo, cfg'.history[k]? = some y → y.program? = some (senderAgent s' d') →
              y.access (channelSlot cap s'.val d'.val sl.val) kd mo →
              SimpleHB (parametricCombineS4Launch n T cap hcap R off) cfg'.history
                (channelSlot cap s'.val d'.val sl.val) k i := by
      intro cfg' occ s' d' hhist hm hnw hslot hpos
      rw [hm] at hpos ⊢; rw [hhist]
      obtain ⟨i, hi, x, hix, hev, hnwa, hhb⟩ := H.sharedTailHB s' d' hpos
      refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hev,
        noWriteAfter_append hnwa hnw, fun sl hcond k y kd mo hky hp hacc => ?_⟩
      obtain ⟨hcond0, hno⟩ := hslot sl hcond
      rcases getElem?_snoc_cases hky with ⟨_, hky'⟩ | ⟨_, rfl⟩
      · exact simpleHB_append (hhb sl hcond0 k y kd mo hky' hp hacc) occ
      · exact absurd hacc (hno kd mo hp)
    have keepRedWait : ∀ {cfg' : Config S4PC} {occ : Occurrence} (s' d' : Fin n) (m : Nat),
        cfg'.history = cfg.history ++ [occ] →
        redPendingLoadSlot? cap (cfg.pc (redAgent s')) = some (d'.val, m) →
        (∀ kd mo, occ.program? = some (senderAgent s' d') →
          ¬ occ.access (channelSlot cap s'.val d'.val m) kd mo) →
        ∃ i < cfg'.history.length, ∃ x, cfg'.history[i]? = some x ∧
          x.program? = some (redAgent s') ∧
          ∀ k y kd mo, cfg'.history[k]? = some y → y.program? = some (senderAgent s' d') →
            y.access (channelSlot cap s'.val d'.val m) kd mo →
            SimpleHB (parametricCombineS4Launch n T cap hcap R off) cfg'.history
              (channelSlot cap s'.val d'.val m) k i := by
      intro cfg' occ s' d' m hhist hpc hno
      rw [hhist]
      obtain ⟨i, hi, x, hix, hp, hhb⟩ := H.redWaitHB s' d' m hpc
      refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hp,
        fun k y kd mo hky hp' hacc => ?_⟩
      rcases getElem?_snoc_cases hky with ⟨_, hky'⟩ | ⟨_, rfl⟩
      · exact simpleHB_append (hhb k y kd mo hky' hp' hacc) occ
      · exact absurd hacc (hno kd mo hp')
    have keepWarpHead : ∀ {cfg' : Config S4PC} {occ : Occurrence} (s' d' : Fin n),
        cfg'.history = cfg.history ++ [occ] →
        redWHPos n T R s' d' (cfg'.pc (redAgent s')) = redWHPos n T R s' d' (cfg.pc (redAgent s')) →
        (∀ kd mo, occ.access (warpHead s'.val d'.val) kd mo → kd.writes = false) →
        (∀ sl : Fin cap,
          (∀ r, redWHPos n T R s' d' (cfg.pc (redAgent s')) ≤ r →
            r < redRCount n T cap R s' d' (cfg'.pc (redAgent s')) → r % cap ≠ sl.val) →
          (∀ r, redWHPos n T R s' d' (cfg.pc (redAgent s')) ≤ r →
            r < redRCount n T cap R s' d' (cfg.pc (redAgent s')) → r % cap ≠ sl.val) ∧
          (∀ kd mo, occ.program? = some (redAgent s') →
            ¬ occ.access (channelSlot cap s'.val d'.val sl.val) kd mo)) →
        0 < redWHPos n T R s' d' (cfg'.pc (redAgent s')) →
        ∃ i < cfg'.history.length, ∃ x, cfg'.history[i]? = some x ∧
          x.event? = some (redAgent s', .access .store (warpHead s'.val d'.val) (.atomic .cta .release)) ∧
          NoWriteAfter cfg'.history i (warpHead s'.val d'.val) ∧
          ∀ sl : Fin cap,
            (∀ r, redWHPos n T R s' d' (cfg'.pc (redAgent s')) ≤ r →
              r < redRCount n T cap R s' d' (cfg'.pc (redAgent s')) → r % cap ≠ sl.val) →
            ∀ k y kd mo, cfg'.history[k]? = some y → y.program? = some (redAgent s') →
              y.access (channelSlot cap s'.val d'.val sl.val) kd mo →
              SimpleHB (parametricCombineS4Launch n T cap hcap R off) cfg'.history
                (channelSlot cap s'.val d'.val sl.val) k i := by
      intro cfg' occ s' d' hhist hwh hnw hslot hpos
      rw [hwh] at hpos ⊢; rw [hhist]
      obtain ⟨i, hi, x, hix, hev, hnwa, hhb⟩ := H.warpHeadHB s' d' hpos
      refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hev,
        noWriteAfter_append hnwa hnw, fun sl hcond k y kd mo hky hp hacc => ?_⟩
      obtain ⟨hcond0, hno⟩ := hslot sl hcond
      rcases getElem?_snoc_cases hky with ⟨_, hky'⟩ | ⟨_, rfl⟩
      · exact simpleHB_append (hhb sl hcond0 k y kd mo hky' hp hacc) occ
      · exact absurd hacc (hno kd mo hp)
    have keepCoordHead : ∀ {cfg' : Config S4PC} {occ : Occurrence} (s' d' : Fin n) (nt : Nat),
        cfg'.history = cfg.history ++ [occ] →
        coordPendingHead? (cfg.pc (coordAgent s' d')) = some nt →
        (∀ sl : Fin cap,
          (∀ r, nt ≤ r → r < redRCount n T cap R s' d' (cfg'.pc (redAgent s')) → r % cap ≠ sl.val) →
          (∀ r, nt ≤ r → r < redRCount n T cap R s' d' (cfg.pc (redAgent s')) → r % cap ≠ sl.val) ∧
          (∀ kd mo, occ.program? = some (redAgent s') →
            ¬ occ.access (channelSlot cap s'.val d'.val sl.val) kd mo)) →
        ∃ i < cfg'.history.length, ∃ x, cfg'.history[i]? = some x ∧
          x.program? = some (coordAgent s' d') ∧
          ∀ sl : Fin cap,
            (∀ r, nt ≤ r → r < redRCount n T cap R s' d' (cfg'.pc (redAgent s')) → r % cap ≠ sl.val) →
            ∀ k y kd mo, cfg'.history[k]? = some y → y.program? = some (redAgent s') →
              y.access (channelSlot cap s'.val d'.val sl.val) kd mo →
              SimpleHB (parametricCombineS4Launch n T cap hcap R off) cfg'.history
                (channelSlot cap s'.val d'.val sl.val) k i := by
      intro cfg' occ s' d' nt hhist hpc hslot
      rw [hhist]
      obtain ⟨i, hi, x, hix, hp, hhb⟩ := H.coordHeadHB s' d' nt hpc
      refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hp,
        fun sl hcond k y kd mo hky hp' hacc => ?_⟩
      obtain ⟨hcond0, hno⟩ := hslot sl hcond
      rcases getElem?_snoc_cases hky with ⟨_, hky'⟩ | ⟨_, rfl⟩
      · exact simpleHB_append (hhb sl hcond0 k y kd mo hky' hp' hacc) occ
      · exact absurd hacc (hno kd mo hp')
    have keepHead : ∀ {cfg' : Config S4PC} {occ : Occurrence} (s' d' : Fin n),
        cfg'.history = cfg.history ++ [occ] →
        cfg'.mem.cell (channelHead s'.val d'.val) = cfg.mem.cell (channelHead s'.val d'.val) →
        (∀ kd mo, occ.access (channelHead s'.val d'.val) kd mo → kd.writes = false) →
        (∀ sl : Fin cap,
          (∀ r, readNatCell (cfg.mem.cell (channelHead s'.val d'.val)) ≤ r →
            r < redRCount n T cap R s' d' (cfg'.pc (redAgent s')) → r % cap ≠ sl.val) →
          (∀ r, readNatCell (cfg.mem.cell (channelHead s'.val d'.val)) ≤ r →
            r < redRCount n T cap R s' d' (cfg.pc (redAgent s')) → r % cap ≠ sl.val) ∧
          (∀ kd mo, occ.program? = some (redAgent s') →
            ¬ occ.access (channelSlot cap s'.val d'.val sl.val) kd mo)) →
        0 < readNatCell (cfg'.mem.cell (channelHead s'.val d'.val)) →
        ∃ i < cfg'.history.length, ∃ x, cfg'.history[i]? = some x ∧
          x.event? = some (coordAgent s' d', .access .store (channelHead s'.val d'.val) (.atomic .sys .release)) ∧
          NoWriteAfter cfg'.history i (channelHead s'.val d'.val) ∧
          ∀ sl : Fin cap,
            (∀ r, readNatCell (cfg'.mem.cell (channelHead s'.val d'.val)) ≤ r →
              r < redRCount n T cap R s' d' (cfg'.pc (redAgent s')) → r % cap ≠ sl.val) →
            ∀ k y kd mo, cfg'.history[k]? = some y → y.program? = some (redAgent s') →
              y.access (channelSlot cap s'.val d'.val sl.val) kd mo →
              SimpleHB (parametricCombineS4Launch n T cap hcap R off) cfg'.history
                (channelSlot cap s'.val d'.val sl.val) k i := by
      intro cfg' occ s' d' hhist hm hnw hslot hpos
      rw [hm] at hpos ⊢; rw [hhist]
      obtain ⟨i, hi, x, hix, hev, hnwa, hhb⟩ := H.headHB s' d' hpos
      refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hev,
        noWriteAfter_append hnwa hnw, fun sl hcond k y kd mo hky hp hacc => ?_⟩
      obtain ⟨hcond0, hno⟩ := hslot sl hcond
      rcases getElem?_snoc_cases hky with ⟨_, hky'⟩ | ⟨_, rfl⟩
      · exact simpleHB_append (hhb sl hcond0 k y kd mo hky' hp hacc) occ
      · exact absurd hacc (hno kd mo hp)
    have keepSenderWait : ∀ {cfg' : Config S4PC} {occ : Occurrence} (s' d' : Fin n) (k' : Nat),
        cfg'.history = cfg.history ++ [occ] →
        cap ≤ k' →
        senderPendingSlot? (cfg.pc (senderAgent s' d')) = some k' →
        (∀ kd mo, occ.program? = some (redAgent s') →
          ¬ occ.access (channelSlot cap s'.val d'.val (k' % cap)) kd mo) →
        ∃ i < cfg'.history.length, ∃ x, cfg'.history[i]? = some x ∧
          x.program? = some (senderAgent s' d') ∧
          ∀ j y kd mo, cfg'.history[j]? = some y → y.program? = some (redAgent s') →
            y.access (channelSlot cap s'.val d'.val (k' % cap)) kd mo →
            SimpleHB (parametricCombineS4Launch n T cap hcap R off) cfg'.history
              (channelSlot cap s'.val d'.val (k' % cap)) j i := by
      intro cfg' occ s' d' k' hhist hcapk hpc hno
      rw [hhist]
      obtain ⟨i, hi, x, hix, hp, hhb⟩ := H.senderWaitHB s' d' k' hcapk hpc
      refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hp,
        fun j y kd mo hjy hp' hacc => ?_⟩
      rcases getElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
      · exact simpleHB_append (hhb j y kd mo hjy' hp' hacc) occ
      · exact absurd hacc (hno kd mo hp')
    rcases start_isSome_cases hstartSome with ⟨s, d, rfl⟩ | ⟨s, d, rfl⟩ | ⟨s, rfl⟩
    · -- Sender fire cases
      rcases inv.sender s d with ⟨hnone, _⟩ | ⟨k, ph, hpc, hk, hph⟩
      · rw [atPC] at hnone; cases hnone
      · rcases hpc with hpc | ⟨hpc, hlt⟩
        · rw [atPC] at hpc; cases hpc
        · rw [atPC] at hpc; unfold senderNext at hpc; simp only [hlt, ↓reduceIte] at hpc
          cases ph with
          | waitRoom =>
            simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            obtain ⟨rfl, rfl, rfl⟩ := hpc
            obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
            cases hfire with
            | wait _ _ _ _ _ old hread henab =>
              dsimp only at *
              have hmemH : readNatCell (cfg.mem.cell (channelHead s.val d.val)) = old := by
                simp only [Machine.count?, Config.toMachine] at hread
                obtain ⟨v0, hv0⟩ := inv.mem_head s d
                rw [hv0] at hread ⊢; simp at hread; subst hread; rfl
              let em : Emission := ⟨senderAgent s d,
                .wait (.word (channelHead s.val d.val)) .ge (k + 1 - cap) (.atomic .sys .acquire), .noValue⟩
              let occ : Occurrence := .issued (senderAgent s d) em
              let cfg' : Config S4PC := {
                mem := cfg.mem, history := cfg.history ++ [occ], pending := cfg.pending,
                pc := Function.update cfg.pc (senderAgent s d) (some (.ready (.sender k .loadX))) }
              have hwtOcc : AccessWellTyped n cap occ := by
                intro p kd mo ha; simp only [occ, em, Occurrence.access, Event.accesses,
                  List.mem_singleton, Prod.mk.injEq] at ha
                obtain ⟨_, rfl, rfl⟩ := ha
                exact .sysSync (Or.inr rfl) .acquire rfl
              have hnoSlot : ∀ (s' d' : Fin n) (sl : Fin cap) kd mo,
                  ¬ occ.access (channelSlot cap s'.val d'.val sl.val) kd mo := by
                intro s' d' sl kd mo ha; simp [occ, em, Occurrence.access, Event.accesses, channelSlot, channelHead] at ha
              have hnoWrite : ∀ q kd mo, occ.access q kd mo → kd.writes = false := by
                intro q kd mo ha; simp only [occ, em, Occurrence.access, Event.accesses,
                  List.mem_singleton, Prod.mk.injEq] at ha; obtain ⟨rfl, _, _⟩ := ha; rfl
              have hwrEq : ∀ s' d' : Fin n, (toProtocolState cap R cfg').written (s', d') =
                  (toProtocolState cap R cfg).written (s', d') := by
                intro s' d'
                by_cases hsd : (s', d') = (s, d)
                · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd.symm; simp [toProtocolState, cfg', atPC, senderWrittenOfCursor]
                · have hne : senderAgent s' d' ≠ senderAgent s d :=
                    fun e => hsd (by obtain ⟨rfl, rfl⟩ := senderAgent_inj e; rfl)
                  simp [toProtocolState, cfg', Function.update_of_ne hne]
              have hredEq : ∀ s' : Fin n, cfg'.pc (redAgent s') = cfg.pc (redAgent s') :=
                fun s' => by simp [cfg', Function.update_of_ne (sender_ne_red s d s').symm]
              have hcoordEq : ∀ s' d' : Fin n, cfg'.pc (coordAgent s' d') = cfg.pc (coordAgent s' d') :=
                fun s' d' => by simp [cfg', Function.update_of_ne (sender_ne_coord s d s' d').symm]
              change HBInv n T cap hcap R off cfg'
              refine {
                wellTyped := wellTyped_snoc H.wellTyped hwtOcc
                slotOrd := fun s' d' sl => slotOrd_append_noAccess (H.slotOrd s' d' sl) (hnoSlot s' d' sl)
                noReadBefore := fun s' d' sl hle j x kd mo hjx hp ha => by
                  rw [hredEq] at hle
                  rcases getElem?_snoc_cases hjx with ⟨_, hjx'⟩ | ⟨_, rfl⟩
                  · exact H.noReadBefore s' d' sl hle j x kd mo hjx' hp ha
                  · exact hnoSlot s' d' sl kd mo ha
                tailHB := fun s' d' => keepTail (cfg' := cfg') s' d' rfl rfl (hnoWrite _)
                  (fun sl hc => ⟨by simpa [hwrEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩)
                coordTailHB := fun s' d' nt hpc' => keepCoordTail (cfg' := cfg') s' d' nt rfl
                  (by rwa [hcoordEq] at hpc')
                  (fun sl hc => ⟨by simpa [hwrEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩)
                sharedTailHB := fun s' d' => keepSharedTail (cfg' := cfg') s' d' rfl rfl (hnoWrite _)
                  (fun sl hc => ⟨by simpa [hwrEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩)
                redWaitHB := fun s' d' m hpc' => keepRedWait (cfg' := cfg') s' d' m rfl
                  (by rwa [hredEq] at hpc')
                  (fun kd mo _ ha => by simp [occ, em, Occurrence.access, Event.accesses, channelSlot, channelHead] at ha)
                warpHeadHB := fun s' d' => keepWarpHead (cfg' := cfg') s' d' rfl (by rw [hredEq])
                  (hnoWrite _) (fun sl hc => ⟨by simpa [hredEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩)
                coordHeadHB := fun s' d' nt hpc' => keepCoordHead (cfg' := cfg') s' d' nt rfl
                  (by rwa [hcoordEq] at hpc')
                  (fun sl hc => ⟨by simpa [hredEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩)
                headHB := fun s' d' => keepHead (cfg' := cfg') s' d' rfl rfl (hnoWrite _)
                  (fun sl hc => ⟨by simpa [hredEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩)
                senderWaitHB := fun s' d' k' hcapk hpc' => by
                  by_cases hsd : (s', d') = (s, d)
                  · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd.symm
                    simp only [cfg', Function.update_self, senderPendingSlot?, Option.some.injEq] at hpc'
                    subst hpc'
                    have hpos : 0 < readNatCell (cfg.mem.cell (channelHead s.val d.val)) := by
                      rw [hmemH]; simp [Cmp.holds] at henab; omega
                    obtain ⟨i, hi, x, hix, hev, hnw, hhb⟩ := H.headHB s d hpos
                    refine ⟨cfg.history.length, by simp [cfg'], occ, by simp [cfg'], rfl, fun j y kd mo hjy hp ha => ?_⟩
                    rcases getElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                    · have hguard : ∀ r, readNatCell (cfg.mem.cell (channelHead s.val d.val)) ≤ r →
                          r < redRCount n T cap R s d (cfg.pc (redAgent s)) → r % cap ≠ k % cap := by
                        intro r hr1 hr2
                        have hrST := redRCount_le_stST hAN hRL hST inv s d
                        have hsh := hpi.shared (s, d)
                        have htl : (toProtocolState cap R cfg).tail (s, d) = k := hph.2
                        simp [Cmp.holds] at henab
                        exact slot_ne_mod hcap (by omega) (by omega)
                      have h1 := simpleHB_append (hhb ⟨k % cap, Nat.mod_lt _ hcap⟩ hguard j y kd mo hjy' hp ha) occ
                      have h2 : SimpleHB (parametricCombineS4Launch n T cap hcap R off)
                          (cfg.history ++ [occ]) (channelSlot cap s.val d.val (k % cap)) i cfg.history.length :=
                        simpleHB_sync hi hix hev rfl rfl hnw syncEdge_sys
                      exact Relation.TransGen.trans h1 h2
                    · exact absurd ha (hnoSlot s d ⟨k % cap, Nat.mod_lt _ hcap⟩ kd mo)
                  · have hne : senderAgent s' d' ≠ senderAgent s d :=
                      fun e => hsd (by obtain ⟨rfl, rfl⟩ := senderAgent_inj e; rfl)
                    exact keepSenderWait (cfg' := cfg') s' d' k' rfl hcapk
                      (by simpa [cfg', Function.update_of_ne hne] using hpc')
                      (fun kd mo _ => hnoSlot s' d' ⟨k' % cap, Nat.mod_lt _ hcap⟩ kd mo)
              }
          | loadX =>
            simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            obtain ⟨rfl, rfl, rfl⟩ := hpc
            obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
            cases hfire with
            | load =>
              dsimp only at *
              let em : Emission := ⟨senderAgent s d, .access .load (xAddr d.val (off d s + k)) .plain, .noValue⟩
              let occ : Occurrence := .issued (senderAgent s d) em
              let cfg' : Config S4PC := {
                mem := cfg.mem, history := cfg.history ++ [occ], pending := cfg.pending,
                pc := Function.update cfg.pc (senderAgent s d)
                  (some (.ready (.sender k (.storeSlot (cfg.mem.cell (xAddr d.val (off d s + k))))))) }
              change HBInv n T cap hcap R off cfg'
              apply hbInv_append_neutral (cfg' := cfg') H rfl
              · intro p kd mo ha; simp only [occ, em, Occurrence.access, Event.accesses,
                  List.mem_singleton, Prod.mk.injEq] at ha
                obtain ⟨rfl, rfl, _⟩ := ha; exact .readOnly (Or.inl rfl) rfl
              · intro s' d' sl kd mo ha; simp [occ, em, Occurrence.access, Event.accesses, channelSlot, xAddr] at ha
              · intro s' d' kd mo
                refine ⟨fun ha => ?_, fun ha => ?_, fun ha => ?_, fun ha => ?_⟩ <;>
                  (simp only [occ, em, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha;
                   obtain ⟨rfl, _, _⟩ := ha; rfl)
              · intro s' d'
                by_cases hsd : (s', d') = (s, d)
                · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd.symm; simp [toProtocolState, cfg', atPC, senderWrittenOfCursor]
                · have hne : senderAgent s' d' ≠ senderAgent s d :=
                    fun e => hsd (by obtain ⟨rfl, rfl⟩ := senderAgent_inj e; rfl)
                  simp [toProtocolState, cfg', Function.update_of_ne hne]
              · intro s' d'; simp [cfg', Function.update_of_ne (sender_ne_red s d s').symm]
              · intro s' d'; simp [cfg', Function.update_of_ne (sender_ne_red s d s').symm]
              · intro _ _; exact ⟨rfl, rfl, rfl⟩
              · intro s' d' nt h; simpa [cfg', Function.update_of_ne (sender_ne_coord s d s' d').symm] using h
              · intro s' d' m h; simpa [cfg', Function.update_of_ne (sender_ne_red s d s').symm] using h
              · intro s' d' nt h; simpa [cfg', Function.update_of_ne (sender_ne_coord s d s' d').symm] using h
              · intro s' d' k' h
                by_cases hsd : (s', d') = (s, d)
                · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd.symm
                  simp only [cfg', Function.update_self, senderPendingSlot?, Option.some.injEq] at h
                  subst h; simp [atPC, senderPendingSlot?]
                · have hne : senderAgent s' d' ≠ senderAgent s d :=
                    fun e => hsd (by obtain ⟨rfl, rfl⟩ := senderAgent_inj e; rfl)
                  simpa [cfg', Function.update_of_ne hne] using h
          | storeSlot val =>
            simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            obtain ⟨rfl, rfl, rfl⟩ := hpc
            obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
            cases hfire with
            | store =>
              dsimp only at *
              let sl0 : Fin cap := ⟨k % cap, Nat.mod_lt _ hcap⟩
              let em : Emission := ⟨senderAgent s d, .access .store (channelSlot cap s.val d.val sl0.val) .plain, .store val⟩
              let occ : Occurrence := .issued (senderAgent s d) em
              let mem1 : DistState := cfg.mem.putCell (channelSlot cap s.val d.val sl0.val) val
              let cfg' : Config S4PC := {
                mem := mem1, history := cfg.history ++ [occ], pending := cfg.pending,
                pc := Function.update cfg.pc (senderAgent s d) (some (.ready (.sender k .pubTail))) }
              have hwtOcc : AccessWellTyped n cap occ := by
                intro p kd mo ha; simp only [occ, em, Occurrence.access, Event.accesses,
                  List.mem_singleton, Prod.mk.injEq] at ha
                obtain ⟨_, rfl, rfl⟩ := ha
                exact .slot s d sl0 rfl rfl (Or.inl rfl)
              have hnoWrite : ∀ q, q.region.name ≠ "channel_x_buffers" → ∀ kd mo, occ.access q kd mo → kd.writes = false := by
                intro q hne kd mo ha; simp only [occ, em, Occurrence.access, Event.accesses,
                  List.mem_singleton, Prod.mk.injEq] at ha
                obtain ⟨_, rfl, _⟩ := ha; exact absurd rfl hne
              have hwrOld : (toProtocolState cap R cfg).written (s, d) = k := hph.2.1
              have htlOld : (toProtocolState cap R cfg).tail (s, d) = k := hph.2.2.1
              have hwrNew : ∀ s' d' : Fin n, (toProtocolState cap R cfg').written (s', d') =
                  if (s', d') = (s, d) then k + 1 else (toProtocolState cap R cfg).written (s', d') := by
                intro s' d'
                by_cases hsd : (s', d') = (s, d)
                · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd.symm
                  simp [toProtocolState, cfg', senderWrittenOfCursor]
                · have hne : senderAgent s' d' ≠ senderAgent s d :=
                    fun e => hsd (by obtain ⟨rfl, rfl⟩ := senderAgent_inj e; rfl)
                  simp [toProtocolState, cfg', hsd, Function.update_of_ne hne]
              have hredEq : ∀ s' : Fin n, cfg'.pc (redAgent s') = cfg.pc (redAgent s') :=
                fun s' => by simp [cfg', Function.update_of_ne (sender_ne_red s d s').symm]
              have hcoordEq : ∀ s' d' : Fin n, cfg'.pc (coordAgent s' d') = cfg.pc (coordAgent s' d') :=
                fun s' d' => by simp [cfg', Function.update_of_ne (sender_ne_coord s d s' d').symm]
              have hoccSlot : ∀ (s' d' : Fin n) (sl : Fin cap) kd mo,
                  occ.access (channelSlot cap s'.val d'.val sl.val) kd mo →
                  s' = s ∧ d' = d ∧ sl = sl0 := by
                intro s' d' sl kd mo ha
                simp only [occ, em, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
                obtain ⟨_, heq, _⟩ := ha
                obtain ⟨hs', hd', hm'⟩ := channelSlot_eq_inv sl.isLt sl0.isLt heq
                exact ⟨Fin.ext hs', Fin.ext hd', Fin.ext hm'⟩
              have hmemOther : ∀ q, q.region.name ≠ "channel_x_buffers" → mem1.cell q = cfg.mem.cell q :=
                fun q hne => putCell_ne_region cfg.mem val (fun h => hne (congrArg _ h))
              change HBInv n T cap hcap R off cfg'
              refine {
                wellTyped := wellTyped_snoc H.wellTyped hwtOcc
                slotOrd := fun s' d' sl => by
                  by_cases htarget : s' = s ∧ d' = d ∧ sl = sl0
                  · obtain rfl := htarget.1.symm; obtain rfl := htarget.2.1.symm; obtain rfl := htarget.2.2.symm
                    refine slotOrd_append_extend (H.slotOrd s d sl0) (fun j y kd mo hjy hy => ?_)
                    have hjlt : j < cfg.history.length := (List.getElem?_eq_some_iff.mp hjy).1
                    cases H.wellTyped j y hjy _ _ _ hy with
                    | readOnly h1 _ => simp [channelSlot] at h1
                    | sysSync h1 _ _ => simp [channelSlot] at h1
                    | ctaSync _ h1 _ _ _ _ => simp [channelSlot] at h1
                    | recvOut _ h1 _ _ => simp [channelSlot] at h1
                    | slot s1 d1 sl1 heq _ hp =>
                      obtain ⟨hs1, hd1, _⟩ := channelSlot_eq_inv sl0.isLt sl1.isLt heq
                      have hseq : s1 = s := Fin.ext hs1.symm
                      have hdeq : d1 = d := Fin.ext hd1.symm
                      obtain rfl := hseq.symm; obtain rfl := hdeq.symm
                      rcases hp with hpS | hpR
                      · exact simpleHB_po hjlt hjy hpS rfl
                      · by_cases hcapk : cap ≤ k
                        · have hpend : senderPendingSlot? (cfg.pc (senderAgent s d)) = some k := by
                            simp [atPC, senderPendingSlot?]
                          obtain ⟨i, hi, x, hix, hpx, hhb⟩ := H.senderWaitHB s d k hcapk hpend
                          have h1 := simpleHB_append (hhb j y kd mo hjy hpR hy) occ
                          exact Relation.TransGen.trans h1 (simpleHB_po hi hix hpx (y := occ) rfl)
                        · exfalso
                          have hrc := redRCount_le_stST hAN hRL hST inv s d
                          have hsh := hpi.shared (s, d)
                          have hmod : sl0.val = k := Nat.mod_eq_of_lt (by omega)
                          exact H.noReadBefore s d sl0 (by omega) j y kd mo hjy hpR hy
                  · refine slotOrd_append_noAccess (H.slotOrd s' d' sl) (fun kd mo ha => htarget (hoccSlot s' d' sl kd mo ha))
                noReadBefore := fun s' d' sl hle j x kd mo hjx hp ha => by
                  rw [hredEq] at hle
                  rcases getElem?_snoc_cases hjx with ⟨_, hjx'⟩ | ⟨_, rfl⟩
                  · exact H.noReadBefore s' d' sl hle j x kd mo hjx' hp ha
                  · simp [occ, Occurrence.program?] at hp; exact sender_ne_red s d s' hp
                tailHB := fun s' d' => keepTail (cfg' := cfg') s' d' rfl
                  (hmemOther _ (by simp [channelTail]))
                  (hnoWrite _ (by simp [channelTail]))
                  (fun sl hc => by
                    rw [hwrNew] at hc
                    by_cases hsd : (s', d') = (s, d)
                    · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd.symm
                      simp only [↓reduceIte] at hc
                      have hne : k % cap ≠ sl.val := hc k (by rw [← htlOld]; exact le_rfl) (Nat.lt_succ_self k)
                      exact ⟨fun w h1 h2 => hc w h1 (by omega),
                        fun kd mo _ ha => hne (congrArg Fin.val (hoccSlot s d sl kd mo ha).2.2).symm⟩
                    · simp only [hsd, ↓reduceIte] at hc
                      exact ⟨hc, fun kd mo _ ha => hsd (by obtain ⟨rfl, rfl, _⟩ := hoccSlot s' d' sl kd mo ha; rfl)⟩)
                coordTailHB := fun s' d' nt hpc' => keepCoordTail (cfg' := cfg') s' d' nt rfl
                  (by rwa [hcoordEq] at hpc')
                  (fun sl hc => by
                    rw [hwrNew] at hc
                    by_cases hsd : (s', d') = (s, d)
                    · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd.symm
                      simp only [↓reduceIte] at hc
                      have hntLe : nt ≤ k := by
                        rw [hcoordEq] at hpc'
                        have hstEq : (toProtocolState cap R cfg).sharedTail (s, d) = nt := by
                          rcases inv.coord s d with ⟨hnone, _⟩ | ⟨phC, hpcC, _⟩
                          · rw [hnone] at hpc'; simp [coordPendingTail?] at hpc'
                          · rcases hpcC with hpcC | ⟨hpcC, _⟩
                            · rw [hpcC] at hpc'; cases phC <;> simp [coordPendingTail?] at hpc'
                              subst hpc'; simp [toProtocolState, hpcC, coordSharedTailOfCursor]
                            · rw [hpcC] at hpc'; unfold coordNextWithCta at hpc'
                              cases phC with
                              | waitTail cur =>
                                by_cases hlt : cur < count R s d <;> simp [hlt, Next.cursor, coordPendingTail?] at hpc'
                              | pubShared cur newTail =>
                                simp [Next.cursor, coordPendingTail?, sharedTail] at hpc'
                                subst hpc'
                                simp [toProtocolState, hpcC, coordNextWithCta, Next.cursor, coordSharedTailOfCursor, sharedTail]
                              | waitWarpHead _ => simp [Next.cursor, coordPendingTail?] at hpc'
                              | pubHead _ => simp [Next.cursor, coordPendingTail?, channelHead] at hpc'
                        have hsh := hpi.shared (s, d); omega
                      have hne : k % cap ≠ sl.val := hc k hntLe (Nat.lt_succ_self k)
                      exact ⟨fun w h1 h2 => hc w h1 (by omega),
                        fun kd mo _ ha => hne (congrArg Fin.val (hoccSlot s d sl kd mo ha).2.2).symm⟩
                    · simp only [hsd, ↓reduceIte] at hc
                      exact ⟨hc, fun kd mo _ ha => hsd (by obtain ⟨rfl, rfl, _⟩ := hoccSlot s' d' sl kd mo ha; rfl)⟩)
                sharedTailHB := fun s' d' => keepSharedTail (cfg' := cfg') s' d' rfl
                  (hmemOther _ (by simp [sharedTail]))
                  (hnoWrite _ (by simp [sharedTail]))
                  (fun sl hc => by
                    rw [hwrNew] at hc
                    by_cases hsd : (s', d') = (s, d)
                    · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd.symm
                      simp only [↓reduceIte] at hc
                      have hmST := coord_memST_le_stST (cap := cap) (inv.coord s d)
                      have hsh := hpi.shared (s, d)
                      have hne : k % cap ≠ sl.val := hc k (by omega) (Nat.lt_succ_self k)
                      exact ⟨fun w h1 h2 => hc w h1 (by omega),
                        fun kd mo _ ha => hne (congrArg Fin.val (hoccSlot s d sl kd mo ha).2.2).symm⟩
                    · simp only [hsd, ↓reduceIte] at hc
                      exact ⟨hc, fun kd mo _ ha => hsd (by obtain ⟨rfl, rfl, _⟩ := hoccSlot s' d' sl kd mo ha; rfl)⟩)
                redWaitHB := fun s' d' m hpc' => keepRedWait (cfg' := cfg') s' d' m rfl
                  (by rwa [hredEq] at hpc')
                  (fun kd mo hp ha => by
                    simp only [occ, Occurrence.program?, Option.some.injEq] at hp
                    obtain ⟨rfl, rfl⟩ := senderAgent_inj hp
                    rw [hredEq] at hpc'
                    simp only [occ, em, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
                    obtain ⟨_, heq, _⟩ := ha
                    have hmd : m = sl0.val := by
                      have hoff : d.val * cap + m = d.val * cap + sl0.val := congrArg Addr.offset heq
                      omega
                    -- Extract `redAgent s` is in `loadSlot t d ... e` with `pos R s d t < k < pos R s d t + cap`
                    rcases inv.red s with ⟨hnone, _⟩ | ⟨phR, hpcR, hphR⟩
                    · rw [hnone] at hpc'; simp [redPendingLoadSlot?] at hpc'
                    · have hls : ∃ t acc sh e,
                          (cfg.pc (redAgent s) = some (.ready (.red (.loadSlot t d.val acc sh e))) ∨
                           cfg.pc (redAgent s) = (redNextWithCta n T cap s (.loadSlot t d.val acc sh e)).cursor) ∧
                          m = e.toNat % cap ∧
                          (∃ ht : t < T, e = k27SendHead R s ⟨t, ht⟩ d ∧ 0 ≤ e ∧
                            pos R s d t < readNatCell (cfg.mem.cell (sharedTail s.val d.val))) := by
                        rcases hpcR with hpcR | ⟨hpcR, hltR⟩
                        · rw [hpcR] at hpc'
                          cases phR with
                          | loadSlot t d1 acc sh e =>
                            simp only [redPendingLoadSlot?, Option.some.injEq, Prod.mk.injEq] at hpc'
                            obtain ⟨hd1, rfl⟩ := hpc'
                            subst hd1
                            obtain ⟨_, ht, hd', he, hnn, _, hltST, _⟩ := hphR
                            have hde : (⟨d.val, hd'⟩ : Fin n) = d := Fin.ext rfl
                            rw [hde] at he
                            have hdMem : d ∈ R.dest s ⟨t, ht⟩ := (k27SendHead_nonneg R s ⟨t, ht⟩ d).mp (he ▸ hnn)
                            exact ⟨t, acc, sh, e, Or.inl hpcR, rfl, ht, he, hnn, hltST d (le_refl _) hdMem⟩
                          | loadSH _ _ _ _ | waitST _ _ _ _ _ | storeOut _ _ _ | storeWH _ _ _ =>
                            simp [redPendingLoadSlot?] at hpc'
                        · rw [hpcR] at hpc'
                          cases phR with
                          | loadSlot t d1 acc sh e =>
                            have hdiv : (d1 * cap + e.toNat % cap) / cap = d1 := by
                              rw [Nat.mul_comm, Nat.mul_add_div hcap, Nat.div_eq_of_lt (Nat.mod_lt _ hcap), Nat.add_zero]
                            have hmod : (d1 * cap + e.toNat % cap) % cap = e.toNat % cap := by
                              rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt (Nat.mod_lt _ hcap)]
                            simp only [redNextWithCta, Next.cursor, redPendingLoadSlot?, channelSlot, ↓reduceIte,
                              hdiv, hmod, Option.some.injEq, Prod.mk.injEq] at hpc'
                            obtain ⟨hd1, rfl⟩ := hpc'
                            subst hd1
                            obtain ⟨_, ht, hd', he, hnn, _, hltST, _⟩ := hphR
                            have hde : (⟨d.val, hd'⟩ : Fin n) = d := Fin.ext rfl
                            rw [hde] at he
                            have hdMem : d ∈ R.dest s ⟨t, ht⟩ := (k27SendHead_nonneg R s ⟨t, ht⟩ d).mp (he ▸ hnn)
                            exact ⟨t, acc, sh, e, Or.inr hpcR, rfl, ht, he, hnn, hltST d (le_refl _) hdMem⟩
                          | loadSH t _ _ _ => simp [redNextWithCta, hltR, Next.cursor, redPendingLoadSlot?, sendHeadAddr] at hpc'
                          | waitST _ _ _ _ _ => simp [redNextWithCta, Next.cursor, redPendingLoadSlot?] at hpc'
                          | storeOut _ _ _ => simp [redNextWithCta, Next.cursor, redPendingLoadSlot?, recvOut] at hpc'
                          | storeWH _ _ _ => simp [redNextWithCta, Next.cursor, redPendingLoadSlot?, warpHead] at hpc'
                      obtain ⟨t, acc, sh, e, hpcLS, hmEq, ht, he, hnn, hposLT⟩ := hls
                      have hdMem : d ∈ R.dest s ⟨t, ht⟩ := (k27SendHead_nonneg R s ⟨t, ht⟩ d).mp (he ▸ hnn)
                      have heNat : e.toNat = pos R s d t := by rw [he]; exact k27SendHead_toNat R s ⟨t, ht⟩ d hdMem
                      have hmST := coord_memST_le_stST (cap := cap) (inv.coord s d)
                      have hsh := hpi.shared (s, d)
                      have hmH := coord_memH_le_stH (cap := cap) (inv.coord s d)
                      have htokEq : (toProtocolState cap R cfg).tok s = t := by
                        rcases hpcLS with h1 | h1
                        · simp [toProtocolState, h1, redTokOfCursor]
                        · simp only [toProtocolState, h1, redNextWithCta, Next.cursor, redTokOfCursor, channelSlot,
                            String.reduceEq, ↓reduceIte, redAdvancePeer]
                          split_ifs <;> rfl
                      have hposCnt : pos R s d t < count R s d := by
                        have h1 := pos_succ R s d ⟨t, ht⟩
                        have h2 := pos_le_count R s d (t + 1)
                        simp only [hdMem, ↓reduceIte] at h1; omega
                      have hhdLe : (toProtocolState cap R cfg).head (s, d) ≤ pos R s d t := by
                        rcases hpi.head s d with h1 | h2
                        · rwa [htokEq] at h1
                        · rw [htokEq] at h2; omega
                      have hroom : k + 1 ≤ readNatCell (cfg.mem.cell (channelHead s.val d.val)) + cap := hph.2.2.2.1
                      have hneq := slot_ne_mod hcap (a := pos R s d t) (b := k) (by omega) (by omega)
                      rw [hmEq, heNat] at hmd
                      exact hneq hmd)
                warpHeadHB := fun s' d' => keepWarpHead (cfg' := cfg') s' d' rfl (by rw [hredEq])
                  (hnoWrite _ (by simp [warpHead]))
                  (fun sl hc => ⟨by simpa [hredEq] using hc,
                    fun _ _ hp => by simp [occ, Occurrence.program?] at hp; exact absurd hp (sender_ne_red s d s')⟩)
                coordHeadHB := fun s' d' nt hpc' => keepCoordHead (cfg' := cfg') s' d' nt rfl
                  (by rwa [hcoordEq] at hpc')
                  (fun sl hc => ⟨by simpa [hredEq] using hc,
                    fun _ _ hp => by simp [occ, Occurrence.program?] at hp; exact absurd hp (sender_ne_red s d s')⟩)
                headHB := fun s' d' => keepHead (cfg' := cfg') s' d' rfl
                  (hmemOther _ (by simp [channelHead]))
                  (hnoWrite _ (by simp [channelHead]))
                  (fun sl hc => ⟨by simpa [hredEq] using hc,
                    fun _ _ hp => by simp [occ, Occurrence.program?] at hp; exact absurd hp (sender_ne_red s d s')⟩)
                senderWaitHB := fun s' d' k' hcapk hpc' => by
                  by_cases hsd : (s', d') = (s, d)
                  · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd.symm
                    simp [cfg', senderPendingSlot?] at hpc'
                  · have hne : senderAgent s' d' ≠ senderAgent s d :=
                      fun e => hsd (by obtain ⟨rfl, rfl⟩ := senderAgent_inj e; rfl)
                    exact keepSenderWait (cfg' := cfg') s' d' k' rfl hcapk
                      (by simpa [cfg', Function.update_of_ne hne] using hpc')
                      (fun _ _ hp => by simp [occ, Occurrence.program?] at hp; exact absurd hp (sender_ne_red s d s'))
              }
          | pubTail =>
            simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            obtain ⟨rfl, rfl, rfl⟩ := hpc
            obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
            cases hfire with
            | store =>
              dsimp only at *
              let em : Emission := ⟨senderAgent s d, .access .store (channelTail s.val d.val) (.atomic .sys .release),
                .store (.of .nat (k + 1))⟩
              let occ : Occurrence := .issued (senderAgent s d) em
              let mem1 : DistState := cfg.mem.putCell (channelTail s.val d.val) (.of .nat (k + 1))
              let cfg' : Config S4PC := {
                mem := mem1, history := cfg.history ++ [occ], pending := cfg.pending,
                pc := Function.update cfg.pc (senderAgent s d) (some (.ready (.sender (k + 1) .waitRoom))) }
              have hwtOcc : AccessWellTyped n cap occ := by
                intro p kd mo ha; simp only [occ, em, Occurrence.access, Event.accesses,
                  List.mem_singleton, Prod.mk.injEq] at ha
                obtain ⟨_, rfl, rfl⟩ := ha; exact .sysSync (Or.inl rfl) .release rfl
              have hnoSlot : ∀ (s' d' : Fin n) (sl : Fin cap) kd mo,
                  ¬ occ.access (channelSlot cap s'.val d'.val sl.val) kd mo := by
                intro s' d' sl kd mo ha; simp [occ, em, Occurrence.access, Event.accesses, channelSlot, channelTail] at ha
              have hnoWrite : ∀ q, q ≠ channelTail s.val d.val → ∀ kd mo, occ.access q kd mo → kd.writes = false := by
                intro q hne kd mo ha; simp only [occ, em, Occurrence.access, Event.accesses,
                  List.mem_singleton, Prod.mk.injEq] at ha; obtain ⟨_, rfl, _⟩ := ha; exact absurd rfl hne
              have hwrEq : ∀ s' d' : Fin n, (toProtocolState cap R cfg').written (s', d') =
                  (toProtocolState cap R cfg).written (s', d') := by
                intro s' d'
                by_cases hsd : (s', d') = (s, d)
                · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd.symm; simp [toProtocolState, cfg', atPC, senderWrittenOfCursor]
                · have hne : senderAgent s' d' ≠ senderAgent s d :=
                    fun e => hsd (by obtain ⟨rfl, rfl⟩ := senderAgent_inj e; rfl)
                  simp [toProtocolState, cfg', Function.update_of_ne hne]
              have hredEq : ∀ s' : Fin n, cfg'.pc (redAgent s') = cfg.pc (redAgent s') :=
                fun s' => by simp [cfg', Function.update_of_ne (sender_ne_red s d s').symm]
              have hcoordEq : ∀ s' d' : Fin n, cfg'.pc (coordAgent s' d') = cfg.pc (coordAgent s' d') :=
                fun s' d' => by simp [cfg', Function.update_of_ne (sender_ne_coord s d s' d').symm]
              have hmemOther : ∀ q, q ≠ channelTail s.val d.val → mem1.cell q = cfg.mem.cell q :=
                fun q hne => DistState.cell_putCell_ne cfg.mem hne _
              change HBInv n T cap hcap R off cfg'
              refine {
                wellTyped := wellTyped_snoc H.wellTyped hwtOcc
                slotOrd := fun s' d' sl => slotOrd_append_noAccess (H.slotOrd s' d' sl) (hnoSlot s' d' sl)
                noReadBefore := fun s' d' sl hle j x kd mo hjx hp ha => by
                  rw [hredEq] at hle
                  rcases getElem?_snoc_cases hjx with ⟨_, hjx'⟩ | ⟨_, rfl⟩
                  · exact H.noReadBefore s' d' sl hle j x kd mo hjx' hp ha
                  · exact hnoSlot s' d' sl kd mo ha
                tailHB := fun s' d' hpos => by
                  by_cases hsd : (s', d') = (s, d)
                  · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd.symm
                    refine ⟨cfg.history.length, by simp [cfg'], occ, by simp [cfg'], rfl, noWriteAfter_self _ _ _,
                      fun sl _ j y kd mo hjy hp ha => ?_⟩
                    rcases getElem?_snoc_cases hjy with ⟨hjlt, hjy'⟩ | ⟨_, rfl⟩
                    · exact simpleHB_po hjlt hjy' hp rfl
                    · exact absurd ha (hnoSlot s d sl kd mo)
                  · have hneAddr : channelTail s'.val d'.val ≠ channelTail s.val d.val := by
                      intro he; apply hsd; simp [channelTail] at he
                      exact Prod.ext (Fin.ext he.1) (Fin.ext he.2)
                    exact keepTail (cfg' := cfg') s' d' rfl (hmemOther _ hneAddr) (hnoWrite _ hneAddr)
                      (fun sl hc => ⟨by simpa [hwrEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩) hpos
                coordTailHB := fun s' d' nt hpc' => keepCoordTail (cfg' := cfg') s' d' nt rfl
                  (by rwa [hcoordEq] at hpc')
                  (fun sl hc => ⟨by simpa [hwrEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩)
                sharedTailHB := fun s' d' => keepSharedTail (cfg' := cfg') s' d' rfl
                  (hmemOther _ (by intro h; simp [sharedTail, channelTail] at h))
                  (hnoWrite _ (by intro h; simp [sharedTail, channelTail] at h))
                  (fun sl hc => ⟨by simpa [hwrEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩)
                redWaitHB := fun s' d' m hpc' => keepRedWait (cfg' := cfg') s' d' m rfl
                  (by rwa [hredEq] at hpc')
                  (fun kd mo _ ha => by simp [occ, em, Occurrence.access, Event.accesses, channelSlot, channelTail] at ha)
                warpHeadHB := fun s' d' => keepWarpHead (cfg' := cfg') s' d' rfl (by rw [hredEq])
                  (hnoWrite _ (by intro h; simp [warpHead, channelTail] at h))
                  (fun sl hc => ⟨by simpa [hredEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩)
                coordHeadHB := fun s' d' nt hpc' => keepCoordHead (cfg' := cfg') s' d' nt rfl
                  (by rwa [hcoordEq] at hpc')
                  (fun sl hc => ⟨by simpa [hredEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩)
                headHB := fun s' d' => keepHead (cfg' := cfg') s' d' rfl
                  (hmemOther _ (by intro h; simp [channelHead, channelTail] at h))
                  (hnoWrite _ (by intro h; simp [channelHead, channelTail] at h))
                  (fun sl hc => ⟨by simpa [hredEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩)
                senderWaitHB := fun s' d' k' hcapk hpc' => by
                  by_cases hsd : (s', d') = (s, d)
                  · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd.symm; simp [cfg', senderPendingSlot?] at hpc'
                  · have hne : senderAgent s' d' ≠ senderAgent s d :=
                      fun e => hsd (by obtain ⟨rfl, rfl⟩ := senderAgent_inj e; rfl)
                    exact keepSenderWait (cfg' := cfg') s' d' k' rfl hcapk
                      (by simpa [cfg', Function.update_of_ne hne] using hpc')
                      (fun kd mo _ => hnoSlot s' d' ⟨k' % cap, Nat.mod_lt _ hcap⟩ kd mo)
              }
    · -- Coordinator fire cases
      rcases inv.coord s d with ⟨hnone, _⟩ | ⟨ph, hpc, hph⟩
      · rw [atPC] at hnone; cases hnone
      · rcases hpc with hpc | ⟨hpc, hlt⟩
        · rw [atPC] at hpc; cases hpc
        · rw [atPC] at hpc; unfold coordNextWithCta at hpc
          cases ph with
          | waitTail cur =>
            simp only [hlt, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            obtain ⟨rfl, rfl, rfl⟩ := hpc
            obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
            cases hfire with
            | wait _ _ _ _ _ old hread henab =>
              dsimp only at *
              have hmemT : readNatCell (cfg.mem.cell (channelTail s.val d.val)) = old := by
                simp only [Machine.count?, Config.toMachine] at hread
                obtain ⟨v0, hv0⟩ := inv.mem_tail s d
                rw [hv0] at hread ⊢; simp at hread; subst hread; rfl
              let em : Emission := ⟨coordAgent s d,
                .wait (.word (channelTail s.val d.val)) .ge (cur + 1) (.atomic .sys .acquire), .noValue⟩
              let occ : Occurrence := .issued (coordAgent s d) em
              let cfg' : Config S4PC := {
                mem := cfg.mem, history := cfg.history ++ [occ], pending := cfg.pending,
                pc := Function.update cfg.pc (coordAgent s d) (some (.ready (.coord (.pubShared cur old)))) }
              have hwtOcc : AccessWellTyped n cap occ := by
                intro p kd mo ha; simp only [occ, em, Occurrence.access, Event.accesses,
                  List.mem_singleton, Prod.mk.injEq] at ha
                obtain ⟨_, rfl, rfl⟩ := ha; exact .sysSync (Or.inl rfl) .acquire rfl
              have hnoSlot : ∀ (s' d' : Fin n) (sl : Fin cap) kd mo,
                  ¬ occ.access (channelSlot cap s'.val d'.val sl.val) kd mo := by
                intro s' d' sl kd mo ha; simp [occ, em, Occurrence.access, Event.accesses, channelSlot, channelTail] at ha
              have hnoWrite : ∀ q kd mo, occ.access q kd mo → kd.writes = false := by
                intro q kd mo ha; simp only [occ, em, Occurrence.access, Event.accesses,
                  List.mem_singleton, Prod.mk.injEq] at ha; obtain ⟨rfl, _, _⟩ := ha; rfl
              have hwrEq : ∀ s' d' : Fin n, (toProtocolState cap R cfg').written (s', d') =
                  (toProtocolState cap R cfg).written (s', d') :=
                fun s' d' => by simp [toProtocolState, cfg', Function.update_of_ne (sender_ne_coord s' d' s d)]
              have hredEq : ∀ s' : Fin n, cfg'.pc (redAgent s') = cfg.pc (redAgent s') :=
                fun s' => by simp [cfg', Function.update_of_ne (coord_ne_red s d s').symm]
              have hsendEq : ∀ s' d' : Fin n, cfg'.pc (senderAgent s' d') = cfg.pc (senderAgent s' d') :=
                fun s' d' => by simp [cfg', Function.update_of_ne (sender_ne_coord s' d' s d)]
              change HBInv n T cap hcap R off cfg'
              refine {
                wellTyped := wellTyped_snoc H.wellTyped hwtOcc
                slotOrd := fun s' d' sl => slotOrd_append_noAccess (H.slotOrd s' d' sl) (hnoSlot s' d' sl)
                noReadBefore := fun s' d' sl hle j x kd mo hjx hp ha => by
                  rw [hredEq] at hle
                  rcases getElem?_snoc_cases hjx with ⟨_, hjx'⟩ | ⟨_, rfl⟩
                  · exact H.noReadBefore s' d' sl hle j x kd mo hjx' hp ha
                  · exact hnoSlot s' d' sl kd mo ha
                tailHB := fun s' d' => keepTail (cfg' := cfg') s' d' rfl rfl (hnoWrite _)
                  (fun sl hc => ⟨by simpa [hwrEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩)
                coordTailHB := fun s' d' nt hpc' => by
                  by_cases hsd : (s', d') = (s, d)
                  · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd.symm
                    simp only [cfg', Function.update_self, coordPendingTail?, Option.some.injEq] at hpc'
                    subst hpc'
                    have hpos : 0 < readNatCell (cfg.mem.cell (channelTail s.val d.val)) := by
                      rw [hmemT]; simp [Cmp.holds] at henab; omega
                    obtain ⟨i, hi, x, hix, hev, hnw, hhb⟩ := H.tailHB s d hpos
                    refine ⟨cfg.history.length, by simp [cfg'], occ, by simp [cfg'], rfl,
                      fun sl hcond j y kd mo hjy hp ha => ?_⟩
                    rcases getElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                    · have h1 := simpleHB_append (hhb sl (by simpa [hmemT, hwrEq] using hcond) j y kd mo hjy' hp ha) occ
                      have h2 : SimpleHB (parametricCombineS4Launch n T cap hcap R off)
                          (cfg.history ++ [occ]) (channelSlot cap s.val d.val sl.val) i cfg.history.length :=
                        simpleHB_sync hi hix hev rfl rfl hnw syncEdge_sys
                      exact Relation.TransGen.trans h1 h2
                    · exact absurd ha (hnoSlot s d sl kd mo)
                  · have hne : coordAgent s' d' ≠ coordAgent s d :=
                      fun e => hsd (by obtain ⟨rfl, rfl⟩ := coordAgent_inj e; rfl)
                    exact keepCoordTail (cfg' := cfg') s' d' nt rfl
                      (by simpa [cfg', Function.update_of_ne hne] using hpc')
                      (fun sl hc => ⟨by simpa [hwrEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩)
                sharedTailHB := fun s' d' => keepSharedTail (cfg' := cfg') s' d' rfl rfl (hnoWrite _)
                  (fun sl hc => ⟨by simpa [hwrEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩)
                redWaitHB := fun s' d' m hpc' => keepRedWait (cfg' := cfg') s' d' m rfl
                  (by rwa [hredEq] at hpc')
                  (fun kd mo _ ha => by simp [occ, em, Occurrence.access, Event.accesses, channelSlot, channelTail] at ha)
                warpHeadHB := fun s' d' => keepWarpHead (cfg' := cfg') s' d' rfl (by rw [hredEq])
                  (hnoWrite _) (fun sl hc => ⟨by simpa [hredEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩)
                coordHeadHB := fun s' d' nt hpc' => by
                  by_cases hsd : (s', d') = (s, d)
                  · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd.symm; simp [cfg', coordPendingHead?] at hpc'
                  · have hne : coordAgent s' d' ≠ coordAgent s d :=
                      fun e => hsd (by obtain ⟨rfl, rfl⟩ := coordAgent_inj e; rfl)
                    exact keepCoordHead (cfg' := cfg') s' d' nt rfl
                      (by simpa [cfg', Function.update_of_ne hne] using hpc')
                      (fun sl hc => ⟨by simpa [hredEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩)
                headHB := fun s' d' => keepHead (cfg' := cfg') s' d' rfl rfl (hnoWrite _)
                  (fun sl hc => ⟨by simpa [hredEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩)
                senderWaitHB := fun s' d' k' hcapk hpc' => keepSenderWait (cfg' := cfg') s' d' k' rfl hcapk
                  (by rwa [hsendEq] at hpc')
                  (fun kd mo _ => hnoSlot s' d' ⟨k' % cap, Nat.mod_lt _ hcap⟩ kd mo)
              }
          | pubShared cur newTail =>
            simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            obtain ⟨rfl, rfl, rfl⟩ := hpc
            obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
            cases hfire with
            | store =>
              dsimp only at *
              let em : Emission := ⟨coordAgent s d, .access .store (sharedTail s.val d.val) (.atomic .cta .release),
                .store (.of .nat newTail)⟩
              let occ : Occurrence := .issued (coordAgent s d) em
              let mem1 : DistState := cfg.mem.putCell (sharedTail s.val d.val) (.of .nat newTail)
              let nextPC : S4PC := if newTail < count R s d then .coord (.waitWarpHead newTail) else .coord (.waitTail newTail)
              let cfg' : Config S4PC := {
                mem := mem1, history := cfg.history ++ [occ], pending := cfg.pending,
                pc := Function.update cfg.pc (coordAgent s d) (some (.ready nextPC)) }
              have hwtOcc : AccessWellTyped n cap occ := by
                intro p kd mo ha; simp only [occ, em, Occurrence.access, Event.accesses,
                  List.mem_singleton, Prod.mk.injEq] at ha
                obtain ⟨_, rfl, rfl⟩ := ha
                exact .ctaSync s (Or.inl rfl) rfl rfl .release rfl
              have hnoSlot : ∀ (s' d' : Fin n) (sl : Fin cap) kd mo,
                  ¬ occ.access (channelSlot cap s'.val d'.val sl.val) kd mo := by
                intro s' d' sl kd mo ha; simp [occ, em, Occurrence.access, Event.accesses, channelSlot, sharedTail] at ha
              have hnoWrite : ∀ q, q ≠ sharedTail s.val d.val → ∀ kd mo, occ.access q kd mo → kd.writes = false := by
                intro q hne kd mo ha; simp only [occ, em, Occurrence.access, Event.accesses,
                  List.mem_singleton, Prod.mk.injEq] at ha; obtain ⟨_, rfl, _⟩ := ha; exact absurd rfl hne
              have hwrEq : ∀ s' d' : Fin n, (toProtocolState cap R cfg').written (s', d') =
                  (toProtocolState cap R cfg).written (s', d') :=
                fun s' d' => by simp [toProtocolState, cfg', Function.update_of_ne (sender_ne_coord s' d' s d)]
              have hredEq : ∀ s' : Fin n, cfg'.pc (redAgent s') = cfg.pc (redAgent s') :=
                fun s' => by simp [cfg', Function.update_of_ne (coord_ne_red s d s').symm]
              have hsendEq : ∀ s' d' : Fin n, cfg'.pc (senderAgent s' d') = cfg.pc (senderAgent s' d') :=
                fun s' d' => by simp [cfg', Function.update_of_ne (sender_ne_coord s' d' s d)]
              have hmemOther : ∀ q, q ≠ sharedTail s.val d.val → mem1.cell q = cfg.mem.cell q :=
                fun q hne => DistState.cell_putCell_ne cfg.mem hne _
              change HBInv n T cap hcap R off cfg'
              refine {
                wellTyped := wellTyped_snoc H.wellTyped hwtOcc
                slotOrd := fun s' d' sl => slotOrd_append_noAccess (H.slotOrd s' d' sl) (hnoSlot s' d' sl)
                noReadBefore := fun s' d' sl hle j x kd mo hjx hp ha => by
                  rw [hredEq] at hle
                  rcases getElem?_snoc_cases hjx with ⟨_, hjx'⟩ | ⟨_, rfl⟩
                  · exact H.noReadBefore s' d' sl hle j x kd mo hjx' hp ha
                  · exact hnoSlot s' d' sl kd mo ha
                tailHB := fun s' d' => keepTail (cfg' := cfg') s' d' rfl
                  (hmemOther _ (by intro h; simp [channelTail, sharedTail] at h))
                  (hnoWrite _ (by intro h; simp [channelTail, sharedTail] at h))
                  (fun sl hc => ⟨by simpa [hwrEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩)
                coordTailHB := fun s' d' nt hpc' => by
                  by_cases hsd : (s', d') = (s, d)
                  · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd.symm
                    simp only [cfg', Function.update_self, nextPC] at hpc'
                    split_ifs at hpc' <;> simp [coordPendingTail?] at hpc'
                  · have hne : coordAgent s' d' ≠ coordAgent s d :=
                      fun e => hsd (by obtain ⟨rfl, rfl⟩ := coordAgent_inj e; rfl)
                    exact keepCoordTail (cfg' := cfg') s' d' nt rfl
                      (by simpa [cfg', Function.update_of_ne hne] using hpc')
                      (fun sl hc => ⟨by simpa [hwrEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩)
                sharedTailHB := fun s' d' hpos => by
                  by_cases hsd : (s', d') = (s, d)
                  · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd.symm
                    have hpend : coordPendingTail? (cfg.pc (coordAgent s d)) = some newTail := by
                      simp [atPC, coordPendingTail?, sharedTail]
                    obtain ⟨i, hi, x, hix, hpx, hhb⟩ := H.coordTailHB s d newTail hpend
                    refine ⟨cfg.history.length, by simp [cfg'], occ, by simp [cfg'], rfl, noWriteAfter_self _ _ _,
                      fun sl hcond j y kd mo hjy hp ha => ?_⟩
                    rcases getElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                    · have hcond' : ∀ w, newTail ≤ w → w < (toProtocolState cap R cfg).written (s, d) → w % cap ≠ sl.val := by
                        simpa [cfg', mem1, DistState.cell_putCell, readNatCell_nat, hwrEq] using hcond
                      have h1 := simpleHB_append (hhb sl hcond' j y kd mo hjy' hp ha) occ
                      exact Relation.TransGen.trans h1 (simpleHB_po hi hix hpx (y := occ) rfl)
                    · exact absurd ha (hnoSlot s d sl kd mo)
                  · have hneAddr : sharedTail s'.val d'.val ≠ sharedTail s.val d.val := by
                      intro he; apply hsd; simp [sharedTail, recvCta] at he
                      exact Prod.ext (Fin.ext he.1) (Fin.ext he.2)
                    exact keepSharedTail (cfg' := cfg') s' d' rfl (hmemOther _ hneAddr) (hnoWrite _ hneAddr)
                      (fun sl hc => ⟨by simpa [hwrEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩) hpos
                redWaitHB := fun s' d' m hpc' => keepRedWait (cfg' := cfg') s' d' m rfl
                  (by rwa [hredEq] at hpc')
                  (fun kd mo _ ha => by simp [occ, em, Occurrence.access, Event.accesses, channelSlot, sharedTail] at ha)
                warpHeadHB := fun s' d' => keepWarpHead (cfg' := cfg') s' d' rfl (by rw [hredEq])
                  (hnoWrite _ (by intro h; simp [warpHead, sharedTail] at h))
                  (fun sl hc => ⟨by simpa [hredEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩)
                coordHeadHB := fun s' d' nt hpc' => by
                  by_cases hsd : (s', d') = (s, d)
                  · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd.symm
                    simp only [cfg', Function.update_self, nextPC] at hpc'
                    split_ifs at hpc' <;> simp [coordPendingHead?] at hpc'
                  · have hne : coordAgent s' d' ≠ coordAgent s d :=
                      fun e => hsd (by obtain ⟨rfl, rfl⟩ := coordAgent_inj e; rfl)
                    exact keepCoordHead (cfg' := cfg') s' d' nt rfl
                      (by simpa [cfg', Function.update_of_ne hne] using hpc')
                      (fun sl hc => ⟨by simpa [hredEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩)
                headHB := fun s' d' => keepHead (cfg' := cfg') s' d' rfl
                  (hmemOther _ (by intro h; simp [channelHead, sharedTail] at h))
                  (hnoWrite _ (by intro h; simp [channelHead, sharedTail] at h))
                  (fun sl hc => ⟨by simpa [hredEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩)
                senderWaitHB := fun s' d' k' hcapk hpc' => keepSenderWait (cfg' := cfg') s' d' k' rfl hcapk
                  (by rwa [hsendEq] at hpc')
                  (fun kd mo _ => hnoSlot s' d' ⟨k' % cap, Nat.mod_lt _ hcap⟩ kd mo)
              }
          | waitWarpHead newTail =>
            simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            obtain ⟨rfl, rfl, rfl⟩ := hpc
            obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
            cases hfire with
            | wait _ _ _ _ _ old hread henab =>
              dsimp only at *
              have hmemWH : readNatCell (cfg.mem.cell (warpHead s.val d.val)) = old := by
                simp only [Machine.count?, Config.toMachine] at hread
                obtain ⟨v0, hv0⟩ := inv.mem_wh s d
                rw [hv0] at hread ⊢; simp at hread; subst hread; rfl
              let em : Emission := ⟨coordAgent s d,
                .wait (.word (warpHead s.val d.val)) .ge newTail (.atomic .cta .acquire), .noValue⟩
              let occ : Occurrence := .issued (coordAgent s d) em
              let cfg' : Config S4PC := {
                mem := cfg.mem, history := cfg.history ++ [occ], pending := cfg.pending,
                pc := Function.update cfg.pc (coordAgent s d) (some (.ready (.coord (.pubHead newTail)))) }
              have hwtOcc : AccessWellTyped n cap occ := by
                intro p kd mo ha; simp only [occ, em, Occurrence.access, Event.accesses,
                  List.mem_singleton, Prod.mk.injEq] at ha
                obtain ⟨_, rfl, rfl⟩ := ha
                exact .ctaSync s (Or.inr rfl) rfl rfl .acquire rfl
              have hnoSlot : ∀ (s' d' : Fin n) (sl : Fin cap) kd mo,
                  ¬ occ.access (channelSlot cap s'.val d'.val sl.val) kd mo := by
                intro s' d' sl kd mo ha; simp [occ, em, Occurrence.access, Event.accesses, channelSlot, warpHead] at ha
              have hnoWrite : ∀ q kd mo, occ.access q kd mo → kd.writes = false := by
                intro q kd mo ha; simp only [occ, em, Occurrence.access, Event.accesses,
                  List.mem_singleton, Prod.mk.injEq] at ha; obtain ⟨rfl, _, _⟩ := ha; rfl
              have hwrEq : ∀ s' d' : Fin n, (toProtocolState cap R cfg').written (s', d') =
                  (toProtocolState cap R cfg).written (s', d') :=
                fun s' d' => by simp [toProtocolState, cfg', Function.update_of_ne (sender_ne_coord s' d' s d)]
              have hredEq : ∀ s' : Fin n, cfg'.pc (redAgent s') = cfg.pc (redAgent s') :=
                fun s' => by simp [cfg', Function.update_of_ne (coord_ne_red s d s').symm]
              have hsendEq : ∀ s' d' : Fin n, cfg'.pc (senderAgent s' d') = cfg.pc (senderAgent s' d') :=
                fun s' d' => by simp [cfg', Function.update_of_ne (sender_ne_coord s' d' s d)]
              change HBInv n T cap hcap R off cfg'
              refine {
                wellTyped := wellTyped_snoc H.wellTyped hwtOcc
                slotOrd := fun s' d' sl => slotOrd_append_noAccess (H.slotOrd s' d' sl) (hnoSlot s' d' sl)
                noReadBefore := fun s' d' sl hle j x kd mo hjx hp ha => by
                  rw [hredEq] at hle
                  rcases getElem?_snoc_cases hjx with ⟨_, hjx'⟩ | ⟨_, rfl⟩
                  · exact H.noReadBefore s' d' sl hle j x kd mo hjx' hp ha
                  · exact hnoSlot s' d' sl kd mo ha
                tailHB := fun s' d' => keepTail (cfg' := cfg') s' d' rfl rfl (hnoWrite _)
                  (fun sl hc => ⟨by simpa [hwrEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩)
                coordTailHB := fun s' d' nt hpc' => by
                  by_cases hsd : (s', d') = (s, d)
                  · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd.symm; simp [cfg', coordPendingTail?] at hpc'
                  · have hne : coordAgent s' d' ≠ coordAgent s d :=
                      fun e => hsd (by obtain ⟨rfl, rfl⟩ := coordAgent_inj e; rfl)
                    exact keepCoordTail (cfg' := cfg') s' d' nt rfl
                      (by simpa [cfg', Function.update_of_ne hne] using hpc')
                      (fun sl hc => ⟨by simpa [hwrEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩)
                sharedTailHB := fun s' d' => keepSharedTail (cfg' := cfg') s' d' rfl rfl (hnoWrite _)
                  (fun sl hc => ⟨by simpa [hwrEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩)
                redWaitHB := fun s' d' m hpc' => keepRedWait (cfg' := cfg') s' d' m rfl
                  (by rwa [hredEq] at hpc')
                  (fun kd mo _ ha => by simp [occ, em, Occurrence.access, Event.accesses, channelSlot, warpHead] at ha)
                warpHeadHB := fun s' d' => keepWarpHead (cfg' := cfg') s' d' rfl (by rw [hredEq])
                  (hnoWrite _) (fun sl hc => ⟨by simpa [hredEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩)
                coordHeadHB := fun s' d' nt hpc' => by
                  by_cases hsd : (s', d') = (s, d)
                  · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd.symm
                    simp only [cfg', Function.update_self, coordPendingHead?, Option.some.injEq] at hpc'
                    subst hpc'
                    have hstEq : (toProtocolState cap R cfg).sharedTail (s, d) = newTail := by
                      simp only [toProtocolState, atPC, coordSharedTailOfCursor, sharedTail, warpHead]
                      exact hph.2.2.1
                    have hcons := hpi.consumed s d
                    have hposLt : pos R s d ((toProtocolState cap R cfg).tok s) < count R s d := by
                      have := hph.2.1; omega
                    have hwhEq := red_memWH_eq_redWHPos hAN hRL hST inv hposLt
                    have hwhLe := redWHPos_le_redRCount inv s d
                    have hrcLe := redRCount_le_stST hAN hRL hST inv s d
                    simp [Cmp.holds] at henab
                    have hwhVal : redWHPos n T R s d (cfg.pc (redAgent s)) = newTail := by omega
                    have hrcVal : redRCount n T cap R s d (cfg.pc (redAgent s)) = newTail := by omega
                    obtain ⟨i, hi, x, hix, hev, hnw, hhb⟩ := H.warpHeadHB s d (by have := hph.1; omega)
                    refine ⟨cfg.history.length, by simp [cfg'], occ, by simp [cfg'], rfl,
                      fun sl _ j y kd mo hjy hp ha => ?_⟩
                    rcases getElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                    · have h1 := simpleHB_append (hhb sl (fun r hr1 hr2 => by omega) j y kd mo hjy' hp ha) occ
                      have h2 : SimpleHB (parametricCombineS4Launch n T cap hcap R off)
                          (cfg.history ++ [occ]) (channelSlot cap s.val d.val sl.val) i cfg.history.length :=
                        simpleHB_sync hi hix hev rfl rfl hnw (syncEdge_cta rfl rfl)
                      exact Relation.TransGen.trans h1 h2
                    · exact absurd ha (hnoSlot s d sl kd mo)
                  · have hne : coordAgent s' d' ≠ coordAgent s d :=
                      fun e => hsd (by obtain ⟨rfl, rfl⟩ := coordAgent_inj e; rfl)
                    exact keepCoordHead (cfg' := cfg') s' d' nt rfl
                      (by simpa [cfg', Function.update_of_ne hne] using hpc')
                      (fun sl hc => ⟨by simpa [hredEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩)
                headHB := fun s' d' => keepHead (cfg' := cfg') s' d' rfl rfl (hnoWrite _)
                  (fun sl hc => ⟨by simpa [hredEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩)
                senderWaitHB := fun s' d' k' hcapk hpc' => keepSenderWait (cfg' := cfg') s' d' k' rfl hcapk
                  (by rwa [hsendEq] at hpc')
                  (fun kd mo _ => hnoSlot s' d' ⟨k' % cap, Nat.mod_lt _ hcap⟩ kd mo)
              }
          | pubHead newTail =>
            simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            obtain ⟨rfl, rfl, rfl⟩ := hpc
            obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
            cases hfire with
            | store =>
              dsimp only at *
              let em : Emission := ⟨coordAgent s d, .access .store (channelHead s.val d.val) (.atomic .sys .release),
                .store (.of .nat newTail)⟩
              let occ : Occurrence := .issued (coordAgent s d) em
              let mem1 : DistState := cfg.mem.putCell (channelHead s.val d.val) (.of .nat newTail)
              let cfg' : Config S4PC := {
                mem := mem1, history := cfg.history ++ [occ], pending := cfg.pending,
                pc := Function.update cfg.pc (coordAgent s d) (some (.ready (.coord (.waitTail newTail)))) }
              have hwtOcc : AccessWellTyped n cap occ := by
                intro p kd mo ha; simp only [occ, em, Occurrence.access, Event.accesses,
                  List.mem_singleton, Prod.mk.injEq] at ha
                obtain ⟨_, rfl, rfl⟩ := ha; exact .sysSync (Or.inr rfl) .release rfl
              have hnoSlot : ∀ (s' d' : Fin n) (sl : Fin cap) kd mo,
                  ¬ occ.access (channelSlot cap s'.val d'.val sl.val) kd mo := by
                intro s' d' sl kd mo ha; simp [occ, em, Occurrence.access, Event.accesses, channelSlot, channelHead] at ha
              have hnoWrite : ∀ q, q ≠ channelHead s.val d.val → ∀ kd mo, occ.access q kd mo → kd.writes = false := by
                intro q hne kd mo ha; simp only [occ, em, Occurrence.access, Event.accesses,
                  List.mem_singleton, Prod.mk.injEq] at ha; obtain ⟨_, rfl, _⟩ := ha; exact absurd rfl hne
              have hwrEq : ∀ s' d' : Fin n, (toProtocolState cap R cfg').written (s', d') =
                  (toProtocolState cap R cfg).written (s', d') :=
                fun s' d' => by simp [toProtocolState, cfg', Function.update_of_ne (sender_ne_coord s' d' s d)]
              have hredEq : ∀ s' : Fin n, cfg'.pc (redAgent s') = cfg.pc (redAgent s') :=
                fun s' => by simp [cfg', Function.update_of_ne (coord_ne_red s d s').symm]
              have hsendEq : ∀ s' d' : Fin n, cfg'.pc (senderAgent s' d') = cfg.pc (senderAgent s' d') :=
                fun s' d' => by simp [cfg', Function.update_of_ne (sender_ne_coord s' d' s d)]
              have hmemOther : ∀ q, q ≠ channelHead s.val d.val → mem1.cell q = cfg.mem.cell q :=
                fun q hne => DistState.cell_putCell_ne cfg.mem hne _
              change HBInv n T cap hcap R off cfg'
              refine {
                wellTyped := wellTyped_snoc H.wellTyped hwtOcc
                slotOrd := fun s' d' sl => slotOrd_append_noAccess (H.slotOrd s' d' sl) (hnoSlot s' d' sl)
                noReadBefore := fun s' d' sl hle j x kd mo hjx hp ha => by
                  rw [hredEq] at hle
                  rcases getElem?_snoc_cases hjx with ⟨_, hjx'⟩ | ⟨_, rfl⟩
                  · exact H.noReadBefore s' d' sl hle j x kd mo hjx' hp ha
                  · exact hnoSlot s' d' sl kd mo ha
                tailHB := fun s' d' => keepTail (cfg' := cfg') s' d' rfl
                  (hmemOther _ (by intro h; simp [channelTail, channelHead] at h))
                  (hnoWrite _ (by intro h; simp [channelTail, channelHead] at h))
                  (fun sl hc => ⟨by simpa [hwrEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩)
                coordTailHB := fun s' d' nt hpc' => by
                  by_cases hsd : (s', d') = (s, d)
                  · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd.symm; simp [cfg', coordPendingTail?] at hpc'
                  · have hne : coordAgent s' d' ≠ coordAgent s d :=
                      fun e => hsd (by obtain ⟨rfl, rfl⟩ := coordAgent_inj e; rfl)
                    exact keepCoordTail (cfg' := cfg') s' d' nt rfl
                      (by simpa [cfg', Function.update_of_ne hne] using hpc')
                      (fun sl hc => ⟨by simpa [hwrEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩)
                sharedTailHB := fun s' d' => keepSharedTail (cfg' := cfg') s' d' rfl
                  (hmemOther _ (by intro h; simp [sharedTail, channelHead] at h))
                  (hnoWrite _ (by intro h; simp [sharedTail, channelHead] at h))
                  (fun sl hc => ⟨by simpa [hwrEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩)
                redWaitHB := fun s' d' m hpc' => keepRedWait (cfg' := cfg') s' d' m rfl
                  (by rwa [hredEq] at hpc')
                  (fun kd mo _ ha => by simp [occ, em, Occurrence.access, Event.accesses, channelSlot, channelHead] at ha)
                warpHeadHB := fun s' d' => keepWarpHead (cfg' := cfg') s' d' rfl (by rw [hredEq])
                  (hnoWrite _ (by intro h; simp [warpHead, channelHead] at h))
                  (fun sl hc => ⟨by simpa [hredEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩)
                coordHeadHB := fun s' d' nt hpc' => by
                  by_cases hsd : (s', d') = (s, d)
                  · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd.symm; simp [cfg', coordPendingHead?] at hpc'
                  · have hne : coordAgent s' d' ≠ coordAgent s d :=
                      fun e => hsd (by obtain ⟨rfl, rfl⟩ := coordAgent_inj e; rfl)
                    exact keepCoordHead (cfg' := cfg') s' d' nt rfl
                      (by simpa [cfg', Function.update_of_ne hne] using hpc')
                      (fun sl hc => ⟨by simpa [hredEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩)
                headHB := fun s' d' hpos => by
                  by_cases hsd : (s', d') = (s, d)
                  · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd.symm
                    have hpend : coordPendingHead? (cfg.pc (coordAgent s d)) = some newTail := by
                      simp [atPC, coordPendingHead?, channelHead]
                    obtain ⟨i, hi, x, hix, hpx, hhb⟩ := H.coordHeadHB s d newTail hpend
                    refine ⟨cfg.history.length, by simp [cfg'], occ, by simp [cfg'], rfl, noWriteAfter_self _ _ _,
                      fun sl hcond j y kd mo hjy hp ha => ?_⟩
                    rcases getElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                    · have hcond' : ∀ r, newTail ≤ r → r < redRCount n T cap R s d (cfg.pc (redAgent s)) → r % cap ≠ sl.val := by
                        simpa [cfg', mem1, DistState.cell_putCell, readNatCell_nat, hredEq] using hcond
                      have h1 := simpleHB_append (hhb sl hcond' j y kd mo hjy' hp ha) occ
                      exact Relation.TransGen.trans h1 (simpleHB_po hi hix hpx (y := occ) rfl)
                    · exact absurd ha (hnoSlot s d sl kd mo)
                  · have hneAddr : channelHead s'.val d'.val ≠ channelHead s.val d.val := by
                      intro he; apply hsd; simp [channelHead] at he
                      exact Prod.ext (Fin.ext he.1) (Fin.ext he.2)
                    exact keepHead (cfg' := cfg') s' d' rfl (hmemOther _ hneAddr) (hnoWrite _ hneAddr)
                      (fun sl hc => ⟨by simpa [hredEq] using hc, fun kd mo _ => hnoSlot s' d' sl kd mo⟩) hpos
                senderWaitHB := fun s' d' k' hcapk hpc' => keepSenderWait (cfg' := cfg') s' d' k' rfl hcapk
                  (by rwa [hsendEq] at hpc')
                  (fun kd mo _ => hnoSlot s' d' ⟨k' % cap, Nat.mod_lt _ hcap⟩ kd mo)
              }
    · -- Reduction warp fire cases
      rcases inv.red s with ⟨hnone, _⟩ | ⟨ph, hpc, hph⟩
      · rw [atPC] at hnone; cases hnone
      · rcases hpc with hpc | ⟨hpc, hlt⟩
        · rw [atPC] at hpc; cases hpc
        · rw [atPC] at hpc; unfold redNextWithCta at hpc
          cases ph with
          | loadSH tok d' acc sh =>
            simp only [hlt, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            obtain ⟨rfl, rfl, rfl⟩ := hpc
            obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
            cases hfire with
            | load =>
              dsimp only at *
              obtain ⟨hd', _⟩ := hph.2.2.2 hlt
              let e := readIntCell (cfg.mem.cell (sendHeadAddr n s.val tok d'))
              have heEq : e = k27SendHead R s ⟨tok, hlt⟩ ⟨d', hd'⟩ := by
                simp only [e, inv.mem_sh s ⟨tok, hlt⟩ ⟨d', hd'⟩, readIntCell_int]
              let sh' := Function.update sh d' e
              let nextPC : S4PC := if 0 ≤ e then .red (.waitST tok d' acc sh' e) else .red (redAdvancePeer n tok d' acc sh')
              let em : Emission := ⟨redAgent s, .access .load (sendHeadAddr n s.val tok d') .plain, .noValue⟩
              let occ : Occurrence := .issued (redAgent s) em
              let cfg' : Config S4PC := {
                mem := cfg.mem, history := cfg.history ++ [occ], pending := cfg.pending,
                pc := Function.update cfg.pc (redAgent s) (some (.ready nextPC)) }
              have hdiv : (tok * n + d') / n = tok := by
                rw [Nat.mul_comm, Nat.mul_add_div (Nat.lt_of_le_of_lt (Nat.zero_le d') hd'),
                  Nat.div_eq_of_lt hd', Nat.add_zero]
              have hmod : (tok * n + d') % n = d' := by
                rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hd']
              change HBInv n T cap hcap R off cfg'
              apply hbInv_append_neutral (cfg' := cfg') H rfl
              · intro p kd mo ha; simp only [occ, em, Occurrence.access, Event.accesses,
                  List.mem_singleton, Prod.mk.injEq] at ha
                obtain ⟨rfl, rfl, _⟩ := ha; exact .readOnly (Or.inr rfl) rfl
              · intro s' d1 sl kd mo ha; simp [occ, em, Occurrence.access, Event.accesses, channelSlot, sendHeadAddr] at ha
              · intro s' d1 kd mo
                refine ⟨fun ha => ?_, fun ha => ?_, fun ha => ?_, fun ha => ?_⟩ <;>
                  (simp only [occ, em, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha;
                   obtain ⟨rfl, _, _⟩ := ha; rfl)
              · intro s' d1; simp [toProtocolState, cfg', Function.update_of_ne (sender_ne_red s' d1 s)]
              · intro s' d1
                by_cases hs : s' = s
                · obtain rfl := hs.symm
                  simp only [cfg', Function.update_self, atPC, redRCount, sendHeadAddr, ↓reduceIte,
                    hdiv, hmod, hlt, ↓reduceDIte, nextPC]
                  by_cases hnn : 0 ≤ e
                  · simp [hnn, redRCount, hlt]
                  · have hnotMem : (⟨d', hd'⟩ : Fin n) ∉ R.dest s ⟨tok, hlt⟩ :=
                      fun hm => hnn (heEq ▸ (k27SendHead_nonneg R s ⟨tok, hlt⟩ ⟨d', hd'⟩).mpr hm)
                    simp only [hnn, ↓reduceIte, redAdvancePeer]
                    by_cases hn : d' + 1 < n
                    · simp only [hn, ↓reduceIte, redRCount, hlt, ↓reduceDIte]
                      by_cases hde : d1.val = d'
                      · have h1 : d1 = ⟨d', hd'⟩ := Fin.ext hde
                        subst h1; simp [hnotMem]
                      · have hiff : d1.val < d' + 1 ↔ d1.val < d' := by omega
                        simp [hiff]
                    · simp only [hn, ↓reduceIte, redRCount]
                      rw [pos_succ R s d1 ⟨tok, hlt⟩]
                      by_cases hde : d1.val = d'
                      · have h1 : d1 = ⟨d', hd'⟩ := Fin.ext hde
                        subst h1; simp [hnotMem]
                      · have hlt1 : d1.val < d' := by have := d1.isLt; omega
                        simp [hlt1]
                · have hne : redAgent s' ≠ redAgent s := fun he => hs (redAgent_inj he)
                  simp [cfg', Function.update_of_ne hne]
              · intro s' d1
                by_cases hs : s' = s
                · subst hs
                  simp only [cfg', Function.update_self, atPC, redWHPos, redTokOfCursor, sendHeadAddr,
                    ↓reduceIte, hdiv, nextPC]
                  by_cases hnn : 0 ≤ e
                  · simp [hnn, redWHPos, redTokOfCursor]
                  · simp only [hnn, ↓reduceIte, redAdvancePeer]
                    split_ifs <;> simp [redWHPos, redTokOfCursor]
                · have hne : redAgent s' ≠ redAgent s := fun he => hs (redAgent_inj he)
                  simp [cfg', Function.update_of_ne hne]
              · intro _ _; exact ⟨rfl, rfl, rfl⟩
              · intro s' d1 nt h; simpa [cfg', Function.update_of_ne (coord_ne_red s' d1 s)] using h
              · intro s' d1 m h
                by_cases hs : s' = s
                · subst hs
                  simp only [cfg', Function.update_self, nextPC] at h
                  split_ifs at h
                  · simp [redPendingLoadSlot?] at h
                  · unfold redAdvancePeer at h; split_ifs at h <;> simp [redPendingLoadSlot?] at h
                · have hne : redAgent s' ≠ redAgent s := fun he => hs (redAgent_inj he)
                  simpa [cfg', Function.update_of_ne hne] using h
              · intro s' d1 nt h; simpa [cfg', Function.update_of_ne (coord_ne_red s' d1 s)] using h
              · intro s' d1 k' h; simpa [cfg', Function.update_of_ne (sender_ne_red s' d1 s)] using h
          | waitST tok d' acc sh e =>
            simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            obtain ⟨rfl, rfl, rfl⟩ := hpc
            obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
            cases hfire with
            | wait _ _ _ _ _ old hread henab =>
              dsimp only at *
              obtain ⟨_, ht, hd', he, hnn, _, _, _⟩ := hph
              let df : Fin n := ⟨d', hd'⟩
              have hdMem : df ∈ R.dest s ⟨tok, ht⟩ := (k27SendHead_nonneg R s ⟨tok, ht⟩ df).mp (he ▸ hnn)
              have heNat : e.toNat = pos R s df tok := by rw [he]; exact k27SendHead_toNat R s ⟨tok, ht⟩ df hdMem
              have hmemST : readNatCell (cfg.mem.cell (sharedTail s.val d')) = old := by
                simp only [Machine.count?, Config.toMachine] at hread
                obtain ⟨v0, hv0⟩ := inv.mem_st s df
                rw [hv0] at hread ⊢; simp at hread; subst hread; rfl
              let em : Emission := ⟨redAgent s,
                .wait (.word (sharedTail s.val d')) .ge (e.toNat + 1) (.atomic .cta .acquire), .noValue⟩
              let occ : Occurrence := .issued (redAgent s) em
              let cfg' : Config S4PC := {
                mem := cfg.mem, history := cfg.history ++ [occ], pending := cfg.pending,
                pc := Function.update cfg.pc (redAgent s) (some (.ready (.red (.loadSlot tok d' acc sh e)))) }
              have hwtOcc : AccessWellTyped n cap occ := by
                intro p kd mo ha; simp only [occ, em, Occurrence.access, Event.accesses,
                  List.mem_singleton, Prod.mk.injEq] at ha
                obtain ⟨_, rfl, rfl⟩ := ha
                exact .ctaSync s (Or.inl rfl) rfl rfl .acquire rfl
              have hnoSlot : ∀ (s' d1 : Fin n) (sl : Fin cap) kd mo,
                  ¬ occ.access (channelSlot cap s'.val d1.val sl.val) kd mo := by
                intro s' d1 sl kd mo ha; simp [occ, em, Occurrence.access, Event.accesses, channelSlot, sharedTail] at ha
              have hnoWrite : ∀ q kd mo, occ.access q kd mo → kd.writes = false := by
                intro q kd mo ha; simp only [occ, em, Occurrence.access, Event.accesses,
                  List.mem_singleton, Prod.mk.injEq] at ha; obtain ⟨rfl, _, _⟩ := ha; rfl
              have hwrEq : ∀ s' d1 : Fin n, (toProtocolState cap R cfg').written (s', d1) =
                  (toProtocolState cap R cfg).written (s', d1) :=
                fun s' d1 => by simp [toProtocolState, cfg', Function.update_of_ne (sender_ne_red s' d1 s)]
              have hrcEq : ∀ s' d1 : Fin n, redRCount n T cap R s' d1 (cfg'.pc (redAgent s')) =
                  redRCount n T cap R s' d1 (cfg.pc (redAgent s')) := by
                intro s' d1
                by_cases hs : s' = s
                · subst hs; simp [cfg', atPC, redRCount]
                · simp [cfg', Function.update_of_ne (fun h => hs (redAgent_inj h))]
              have hwhEq : ∀ s' d1 : Fin n, redWHPos n T R s' d1 (cfg'.pc (redAgent s')) =
                  redWHPos n T R s' d1 (cfg.pc (redAgent s')) := by
                intro s' d1
                by_cases hs : s' = s
                · subst hs; simp [cfg', atPC, redWHPos, redTokOfCursor]
                · simp [cfg', Function.update_of_ne (fun h => hs (redAgent_inj h))]
              have hcoordEq : ∀ s' d1 : Fin n, cfg'.pc (coordAgent s' d1) = cfg.pc (coordAgent s' d1) :=
                fun s' d1 => by simp [cfg', Function.update_of_ne (coord_ne_red s' d1 s)]
              have hsendEq : ∀ s' d1 : Fin n, cfg'.pc (senderAgent s' d1) = cfg.pc (senderAgent s' d1) :=
                fun s' d1 => by simp [cfg', Function.update_of_ne (sender_ne_red s' d1 s)]
              change HBInv n T cap hcap R off cfg'
              refine {
                wellTyped := wellTyped_snoc H.wellTyped hwtOcc
                slotOrd := fun s' d1 sl => slotOrd_append_noAccess (H.slotOrd s' d1 sl) (hnoSlot s' d1 sl)
                noReadBefore := fun s' d1 sl hle j x kd mo hjx hp ha => by
                  rw [hrcEq] at hle
                  rcases getElem?_snoc_cases hjx with ⟨_, hjx'⟩ | ⟨_, rfl⟩
                  · exact H.noReadBefore s' d1 sl hle j x kd mo hjx' hp ha
                  · exact hnoSlot s' d1 sl kd mo ha
                tailHB := fun s' d1 => keepTail (cfg' := cfg') s' d1 rfl rfl (hnoWrite _)
                  (fun sl hc => ⟨by simpa [hwrEq] using hc, fun kd mo _ => hnoSlot s' d1 sl kd mo⟩)
                coordTailHB := fun s' d1 nt hpc' => keepCoordTail (cfg' := cfg') s' d1 nt rfl
                  (by rwa [hcoordEq] at hpc')
                  (fun sl hc => ⟨by simpa [hwrEq] using hc, fun kd mo _ => hnoSlot s' d1 sl kd mo⟩)
                sharedTailHB := fun s' d1 => keepSharedTail (cfg' := cfg') s' d1 rfl rfl (hnoWrite _)
                  (fun sl hc => ⟨by simpa [hwrEq] using hc, fun kd mo _ => hnoSlot s' d1 sl kd mo⟩)
                redWaitHB := fun s' d1 m hpc' => by
                  by_cases hs : s' = s
                  · obtain rfl := hs.symm
                    simp only [cfg', Function.update_self, redPendingLoadSlot?, Option.some.injEq,
                      Prod.mk.injEq] at hpc'
                    obtain ⟨hd1, rfl⟩ := hpc'
                    have hde : d1 = df := Fin.ext hd1.symm
                    obtain rfl := hde.symm
                    have hpos : 0 < readNatCell (cfg.mem.cell (sharedTail s.val df.val)) := by
                      rw [hmemST]; simp [Cmp.holds] at henab; omega
                    obtain ⟨i, hi, x, hix, hev, hnw, hhb⟩ := H.sharedTailHB s df hpos
                    refine ⟨cfg.history.length, by simp [cfg'], occ, by simp [cfg'], rfl,
                      fun j y kd mo hjy hp ha => ?_⟩
                    rcases getElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                    · have hguard : ∀ w, readNatCell (cfg.mem.cell (sharedTail s.val df.val)) ≤ w →
                          w < (toProtocolState cap R cfg).written (s, df) → w % cap ≠ e.toNat % cap := by
                        intro w hw1 hw2
                        have hwin := hpi.window s df
                        have htok : (toProtocolState cap R cfg).tok s = tok := by
                          simp [toProtocolState, atPC, redTokOfCursor]
                        rw [htok] at hwin
                        rw [hmemST] at hw1
                        simp [Cmp.holds] at henab
                        rw [heNat]
                        exact (slot_ne_mod hcap (a := pos R s df tok) (b := w) (by omega) (by omega)).symm
                      have h1 := simpleHB_append (hhb ⟨e.toNat % cap, Nat.mod_lt _ hcap⟩ hguard j y kd mo hjy' hp ha) occ
                      have h2 : SimpleHB (parametricCombineS4Launch n T cap hcap R off)
                          (cfg.history ++ [occ]) (channelSlot cap s.val df.val (e.toNat % cap)) i cfg.history.length :=
                        simpleHB_sync hi hix hev rfl rfl hnw (syncEdge_cta rfl rfl)
                      exact Relation.TransGen.trans h1 h2
                    · exact absurd ha (hnoSlot s df ⟨e.toNat % cap, Nat.mod_lt _ hcap⟩ kd mo)
                  · exact keepRedWait (cfg' := cfg') s' d1 m rfl
                      (by simpa [cfg', Function.update_of_ne (fun h => hs (redAgent_inj h))] using hpc')
                      (fun kd mo _ ha => by simp [occ, em, Occurrence.access, Event.accesses, channelSlot, sharedTail] at ha)
                warpHeadHB := fun s' d1 => keepWarpHead (cfg' := cfg') s' d1 rfl (hwhEq s' d1)
                  (hnoWrite _) (fun sl hc => ⟨by simpa [hrcEq] using hc, fun kd mo _ => hnoSlot s' d1 sl kd mo⟩)
                coordHeadHB := fun s' d1 nt hpc' => keepCoordHead (cfg' := cfg') s' d1 nt rfl
                  (by rwa [hcoordEq] at hpc')
                  (fun sl hc => ⟨by simpa [hrcEq] using hc, fun kd mo _ => hnoSlot s' d1 sl kd mo⟩)
                headHB := fun s' d1 => keepHead (cfg' := cfg') s' d1 rfl rfl (hnoWrite _)
                  (fun sl hc => ⟨by simpa [hrcEq] using hc, fun kd mo _ => hnoSlot s' d1 sl kd mo⟩)
                senderWaitHB := fun s' d1 k' hcapk hpc' => keepSenderWait (cfg' := cfg') s' d1 k' rfl hcapk
                  (by rwa [hsendEq] at hpc')
                  (fun kd mo _ => hnoSlot s' d1 ⟨k' % cap, Nat.mod_lt _ hcap⟩ kd mo)
              }
          | loadSlot tok d' acc sh e =>
            simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            obtain ⟨rfl, rfl, rfl⟩ := hpc
            obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
            cases hfire with
            | load =>
              dsimp only at *
              obtain ⟨_, ht, hd', he, hnn, _, hltST, _⟩ := hph
              let df : Fin n := ⟨d', hd'⟩
              have hdMem : df ∈ R.dest s ⟨tok, ht⟩ := (k27SendHead_nonneg R s ⟨tok, ht⟩ df).mp (he ▸ hnn)
              have heNat : e.toNat = pos R s df tok := by rw [he]; exact k27SendHead_toNat R s ⟨tok, ht⟩ df hdMem
              let sl0 : Fin cap := ⟨e.toNat % cap, Nat.mod_lt _ hcap⟩
              let em : Emission := ⟨redAgent s, .access .load (channelSlot cap s.val d' sl0.val) .plain, .noValue⟩
              let occ : Occurrence := .issued (redAgent s) em
              let vReal := readRealCell (cfg.mem.cell (channelSlot cap s.val d' sl0.val))
              let nextPC : S4PC := .red (redAdvancePeer n tok d' (acc + vReal) sh)
              let cfg' : Config S4PC := {
                mem := cfg.mem, history := cfg.history ++ [occ], pending := cfg.pending,
                pc := Function.update cfg.pc (redAgent s) (some (.ready nextPC)) }
              have hdiv : (d' * cap + e.toNat % cap) / cap = d' := by
                rw [Nat.mul_comm, Nat.mul_add_div hcap, Nat.div_eq_of_lt (Nat.mod_lt _ hcap), Nat.add_zero]
              have hmod : (d' * cap + e.toNat % cap) % cap = e.toNat % cap := by
                rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt (Nat.mod_lt _ hcap)]
              have hwtOcc : AccessWellTyped n cap occ := by
                intro p kd mo ha; simp only [occ, em, Occurrence.access, Event.accesses,
                  List.mem_singleton, Prod.mk.injEq] at ha
                obtain ⟨_, rfl, rfl⟩ := ha
                exact .slot s df sl0 rfl rfl (Or.inr rfl)
              have hnoWrite : ∀ q kd mo, occ.access q kd mo → kd.writes = false := by
                intro q kd mo ha; simp only [occ, em, Occurrence.access, Event.accesses,
                  List.mem_singleton, Prod.mk.injEq] at ha; obtain ⟨rfl, _, _⟩ := ha; rfl
              have hoccSlot : ∀ (s' d1 : Fin n) (sl : Fin cap) kd mo,
                  occ.access (channelSlot cap s'.val d1.val sl.val) kd mo →
                  s' = s ∧ d1 = df ∧ sl = sl0 := by
                intro s' d1 sl kd mo ha
                simp only [occ, em, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
                obtain ⟨_, heq, _⟩ := ha
                obtain ⟨hs', hd1, hm'⟩ := channelSlot_eq_inv sl.isLt sl0.isLt heq
                exact ⟨Fin.ext hs', Fin.ext hd1, Fin.ext hm'⟩
              have hwrEq : ∀ s' d1 : Fin n, (toProtocolState cap R cfg').written (s', d1) =
                  (toProtocolState cap R cfg).written (s', d1) :=
                fun s' d1 => by simp [toProtocolState, cfg', Function.update_of_ne (sender_ne_red s' d1 s)]
              have hrcOld : redRCount n T cap R s df (cfg.pc (redAgent s)) = pos R s df tok := by
                simp only [atPC, redRCount, channelSlot, String.reduceEq, ↓reduceIte, hdiv, redAdvancePeer]
                split_ifs <;> simp [ht, df]
              have hrcNew : ∀ s' d1 : Fin n, redRCount n T cap R s' d1 (cfg'.pc (redAgent s')) =
                  if (s', d1) = (s, df) then pos R s df tok + 1
                  else redRCount n T cap R s' d1 (cfg.pc (redAgent s')) := by
                intro s' d1
                by_cases hs : s' = s
                · obtain rfl := hs.symm
                  simp only [cfg', Function.update_self, atPC, redRCount, channelSlot, String.reduceEq, ↓reduceIte,
                    hdiv, nextPC, redAdvancePeer]
                  by_cases hn : d' + 1 < n
                  · simp only [hn, ↓reduceIte, redRCount, ht, ↓reduceDIte]
                    by_cases hd1 : d1 = df
                    · subst hd1; simp [df, hdMem]
                    · have hne : (s, d1) ≠ (s, df) := fun h => hd1 (Prod.mk.inj h).2
                      have hiff : d1.val < d' + 1 ↔ d1.val < d' := by
                        have : d1.val ≠ d' := fun h => hd1 (Fin.ext h)
                        omega
                      simp [hne, hiff]
                  · simp only [hn, ↓reduceIte, redRCount, ht, ↓reduceDIte]
                    by_cases hd1 : d1 = df
                    · subst hd1
                      simp only [↓reduceIte, pos_succ R s df ⟨tok, ht⟩, hdMem]
                    · have hne : (s, d1) ≠ (s, df) := fun h => hd1 (Prod.mk.inj h).2
                      have hlt1 : d1.val < d' := by
                        have hne' : d1.val ≠ d' := fun h => hd1 (Fin.ext h)
                        have := d1.isLt; omega
                      simp only [hne, ↓reduceIte, hlt1, true_and, pos_succ R s d1 ⟨tok, ht⟩]
                · have hne : (s', d1) ≠ (s, df) := fun h => hs (Prod.mk.inj h).1
                  simp [cfg', hne, Function.update_of_ne (fun h => hs (redAgent_inj h))]
              have hwhEq : ∀ s' d1 : Fin n, redWHPos n T R s' d1 (cfg'.pc (redAgent s')) =
                  redWHPos n T R s' d1 (cfg.pc (redAgent s')) := by
                intro s' d1
                by_cases hs : s' = s
                · subst hs
                  simp only [cfg', Function.update_self, atPC, redWHPos, redTokOfCursor, channelSlot,
                    String.reduceEq, ↓reduceIte, nextPC, redAdvancePeer]
                  split_ifs <;> simp [redWHPos, redTokOfCursor]
                · simp [cfg', Function.update_of_ne (fun h => hs (redAgent_inj h))]
              have hcoordEq : ∀ s' d1 : Fin n, cfg'.pc (coordAgent s' d1) = cfg.pc (coordAgent s' d1) :=
                fun s' d1 => by simp [cfg', Function.update_of_ne (coord_ne_red s' d1 s)]
              have hsendEq : ∀ s' d1 : Fin n, cfg'.pc (senderAgent s' d1) = cfg.pc (senderAgent s' d1) :=
                fun s' d1 => by simp [cfg', Function.update_of_ne (sender_ne_red s' d1 s)]
              have htokEq : (toProtocolState cap R cfg).tok s = tok := by
                simp only [toProtocolState, atPC, redTokOfCursor, channelSlot, String.reduceEq, ↓reduceIte, redAdvancePeer]
                split_ifs <;> rfl
              have hwhOld : redWHPos n T R s df (cfg.pc (redAgent s)) = pos R s df tok := by
                simp only [atPC, redWHPos, redTokOfCursor, channelSlot, String.reduceEq, ↓reduceIte, redAdvancePeer]
                split_ifs <;> rfl
              have hposCnt : pos R s df tok < count R s df := by
                have h1 := pos_succ R s df ⟨tok, ht⟩
                have h2 := pos_le_count R s df (tok + 1)
                simp only [hdMem, ↓reduceIte] at h1; omega
              have hhdLe : (toProtocolState cap R cfg).head (s, df) ≤ pos R s df tok := by
                rcases hpi.head s df with h1 | h2
                · rwa [htokEq] at h1
                · rw [htokEq] at h2; omega
              change HBInv n T cap hcap R off cfg'
              refine {
                wellTyped := wellTyped_snoc H.wellTyped hwtOcc
                slotOrd := fun s' d1 sl => by
                  by_cases htarget : s' = s ∧ d1 = df ∧ sl = sl0
                  · obtain rfl := htarget.1.symm; obtain rfl := htarget.2.1.symm; obtain rfl := htarget.2.2.symm
                    refine slotOrd_append_extend (H.slotOrd s df sl0) (fun j y kd mo hjy hy => ?_)
                    have hjlt : j < cfg.history.length := (List.getElem?_eq_some_iff.mp hjy).1
                    cases H.wellTyped j y hjy _ _ _ hy with
                    | readOnly h1 _ => simp [channelSlot] at h1
                    | sysSync h1 _ _ => simp [channelSlot] at h1
                    | ctaSync _ h1 _ _ _ _ => simp [channelSlot] at h1
                    | recvOut _ h1 _ _ => simp [channelSlot] at h1
                    | slot s1 d2 sl1 heq _ hp =>
                      obtain ⟨hs1, hd2, _⟩ := channelSlot_eq_inv sl0.isLt sl1.isLt heq
                      have hseq : s1 = s := Fin.ext hs1.symm
                      have hdeq : d2 = df := Fin.ext hd2.symm
                      obtain rfl := hseq.symm; obtain rfl := hdeq.symm
                      rcases hp with hpS | hpR
                      · have hpend : redPendingLoadSlot? cap (cfg.pc (redAgent s)) = some (df.val, sl0.val) := by
                          simp [atPC, redPendingLoadSlot?, channelSlot, hdiv, hmod, df, sl0]
                        obtain ⟨i, hi, x, hix, hpx, hhb⟩ := H.redWaitHB s df sl0.val hpend
                        have h1 := simpleHB_append (hhb j y kd mo hjy hpS hy) occ
                        exact Relation.TransGen.trans h1 (simpleHB_po hi hix hpx (y := occ) rfl)
                      · exact simpleHB_po hjlt hjy hpR rfl
                  · exact slotOrd_append_noAccess (H.slotOrd s' d1 sl) (fun kd mo ha => htarget (hoccSlot s' d1 sl kd mo ha))
                noReadBefore := fun s' d1 sl hle j x kd mo hjx hp ha => by
                  rw [hrcNew] at hle
                  by_cases hsd : (s', d1) = (s, df)
                  · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd.symm
                    simp only [↓reduceIte] at hle
                    rcases getElem?_snoc_cases hjx with ⟨_, hjx'⟩ | ⟨_, rfl⟩
                    · exact H.noReadBefore s df sl (by rw [hrcOld]; omega) j x kd mo hjx' hp ha
                    · obtain ⟨_, _, hse⟩ := hoccSlot s df sl kd mo ha
                      have hleMod : sl0.val ≤ pos R s df tok := by rw [← heNat]; exact Nat.mod_le _ _
                      rw [hse] at hle; omega
                  · simp only [hsd, ↓reduceIte] at hle
                    rcases getElem?_snoc_cases hjx with ⟨_, hjx'⟩ | ⟨_, rfl⟩
                    · exact H.noReadBefore s' d1 sl hle j x kd mo hjx' hp ha
                    · exact hsd (by obtain ⟨rfl, rfl, _⟩ := hoccSlot s' d1 sl kd mo ha; rfl)
                tailHB := fun s' d1 => keepTail (cfg' := cfg') s' d1 rfl rfl (hnoWrite _)
                  (fun sl hc => ⟨by simpa [hwrEq] using hc,
                    fun _ _ hp => by simp [occ, Occurrence.program?] at hp; exact absurd hp.symm (sender_ne_red s' d1 s)⟩)
                coordTailHB := fun s' d1 nt hpc' => keepCoordTail (cfg' := cfg') s' d1 nt rfl
                  (by rwa [hcoordEq] at hpc')
                  (fun sl hc => ⟨by simpa [hwrEq] using hc,
                    fun _ _ hp => by simp [occ, Occurrence.program?] at hp; exact absurd hp.symm (sender_ne_red s' d1 s)⟩)
                sharedTailHB := fun s' d1 => keepSharedTail (cfg' := cfg') s' d1 rfl rfl (hnoWrite _)
                  (fun sl hc => ⟨by simpa [hwrEq] using hc,
                    fun _ _ hp => by simp [occ, Occurrence.program?] at hp; exact absurd hp.symm (sender_ne_red s' d1 s)⟩)
                redWaitHB := fun s' d1 m hpc' => by
                  by_cases hs : s' = s
                  · subst hs
                    simp only [cfg', Function.update_self, nextPC, redAdvancePeer] at hpc'
                    split_ifs at hpc' <;> simp [redPendingLoadSlot?] at hpc'
                  · exact keepRedWait (cfg' := cfg') s' d1 m rfl
                      (by simpa [cfg', Function.update_of_ne (fun h => hs (redAgent_inj h))] using hpc')
                      (fun _ _ hp => by simp [occ, Occurrence.program?] at hp; exact absurd hp.symm (sender_ne_red s' d1 s))
                warpHeadHB := fun s' d1 => keepWarpHead (cfg' := cfg') s' d1 rfl (hwhEq s' d1) (hnoWrite _)
                  (fun sl hc => by
                    rw [hrcNew] at hc
                    by_cases hsd : (s', d1) = (s, df)
                    · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd.symm
                      simp only [↓reduceIte] at hc
                      have hne : pos R s df tok % cap ≠ sl.val := hc (pos R s df tok) (by rw [hwhOld]) (Nat.lt_succ_self _)
                      exact ⟨fun r h1 h2 => hc r h1 (by rw [hrcOld] at h2; omega),
                        fun kd mo _ ha => by
                          obtain ⟨_, _, rfl⟩ := hoccSlot s df sl kd mo ha
                          exact hne (by simp [sl0, heNat])⟩
                    · simp only [hsd, ↓reduceIte] at hc
                      exact ⟨hc, fun kd mo _ ha => hsd (by obtain ⟨rfl, rfl, _⟩ := hoccSlot s' d1 sl kd mo ha; rfl)⟩)
                coordHeadHB := fun s' d1 nt hpc' => keepCoordHead (cfg' := cfg') s' d1 nt rfl
                  (by rwa [hcoordEq] at hpc')
                  (fun sl hc => by
                    rw [hrcNew] at hc
                    by_cases hsd : (s', d1) = (s, df)
                    · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd.symm
                      simp only [↓reduceIte] at hc
                      have hntEq : (toProtocolState cap R cfg).head (s, df) = nt := by
                        rw [hcoordEq] at hpc'
                        rcases inv.coord s df with ⟨hnone, _⟩ | ⟨phC, hpcC, _⟩
                        · rw [hnone] at hpc'; simp [coordPendingHead?] at hpc'
                        · rcases hpcC with hpcC | ⟨hpcC, _⟩
                          · rw [hpcC] at hpc'; cases phC <;> simp [coordPendingHead?] at hpc'
                            subst hpc'; simp [toProtocolState, hpcC, coordHeadOfCursor]
                          · rw [hpcC] at hpc'; unfold coordNextWithCta at hpc'
                            cases phC with
                            | waitTail cur =>
                              by_cases hlt : cur < count R s df <;> simp [hlt, Next.cursor, coordPendingHead?] at hpc'
                            | pubShared _ _ => simp [Next.cursor, coordPendingHead?, sharedTail] at hpc'
                            | waitWarpHead _ => simp [Next.cursor, coordPendingHead?] at hpc'
                            | pubHead newTail =>
                              simp [Next.cursor, coordPendingHead?, channelHead] at hpc'
                              subst hpc'
                              simp [toProtocolState, hpcC, coordNextWithCta, Next.cursor, coordHeadOfCursor, channelHead]
                      have hne : pos R s df tok % cap ≠ sl.val := hc (pos R s df tok) (by omega) (Nat.lt_succ_self _)
                      exact ⟨fun r h1 h2 => hc r h1 (by rw [hrcOld] at h2; omega),
                        fun kd mo _ ha => by
                          obtain ⟨_, _, rfl⟩ := hoccSlot s df sl kd mo ha
                          exact hne (by simp [sl0, heNat])⟩
                    · simp only [hsd, ↓reduceIte] at hc
                      exact ⟨hc, fun kd mo _ ha => hsd (by obtain ⟨rfl, rfl, _⟩ := hoccSlot s' d1 sl kd mo ha; rfl)⟩)
                headHB := fun s' d1 => keepHead (cfg' := cfg') s' d1 rfl rfl (hnoWrite _)
                  (fun sl hc => by
                    rw [hrcNew] at hc
                    by_cases hsd : (s', d1) = (s, df)
                    · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd.symm
                      simp only [↓reduceIte] at hc
                      have hmH := coord_memH_le_stH (cap := cap) (inv.coord s df)
                      have hne : pos R s df tok % cap ≠ sl.val := hc (pos R s df tok) (by omega) (Nat.lt_succ_self _)
                      exact ⟨fun r h1 h2 => hc r h1 (by rw [hrcOld] at h2; omega),
                        fun kd mo _ ha => by
                          obtain ⟨_, _, rfl⟩ := hoccSlot s df sl kd mo ha
                          exact hne (by simp [sl0, heNat])⟩
                    · simp only [hsd, ↓reduceIte] at hc
                      exact ⟨hc, fun kd mo _ ha => hsd (by obtain ⟨rfl, rfl, _⟩ := hoccSlot s' d1 sl kd mo ha; rfl)⟩)
                senderWaitHB := fun s' d1 k' hcapk hpc' => keepSenderWait (cfg' := cfg') s' d1 k' rfl hcapk
                  (by rwa [hsendEq] at hpc')
                  (fun kd mo hp ha => by
                    obtain ⟨hs', hd', hse⟩ := hoccSlot s' d1 ⟨k' % cap, Nat.mod_lt _ hcap⟩ kd mo ha
                    obtain rfl := hs'.symm; obtain rfl := hd'.symm
                    rw [hsendEq] at hpc'
                    -- `senderAgent s df` is in `loadX` or `storeSlot` at index `k'`
                    rcases inv.sender s df with ⟨hnone, _⟩ | ⟨ks, phS, hpcS, _, hphS⟩
                    · rw [hnone] at hpc'; simp [senderPendingSlot?] at hpc'
                    · have hinfo : k' = ks ∧ (toProtocolState cap R cfg).tail (s, df) = ks ∧
                          ks + 1 ≤ readNatCell (cfg.mem.cell (channelHead s.val df.val)) + cap := by
                        rcases hpcS with hpcS | ⟨hpcS, hltS⟩
                        · rw [hpcS] at hpc'
                          cases phS with
                          | loadX => simp [senderPendingSlot?] at hpc'; exact ⟨hpc'.symm, hphS.2.2.1, hphS.2.2.2⟩
                          | storeSlot _ => simp [senderPendingSlot?] at hpc'; exact ⟨hpc'.symm, hphS.2.2.1, hphS.2.2.2.1⟩
                          | waitRoom | pubTail => simp [senderPendingSlot?] at hpc'
                        · rw [hpcS] at hpc'; unfold senderNext at hpc'; simp only [hltS, ↓reduceIte] at hpc'
                          cases phS with
                          | loadX => simp [Next.cursor, senderPendingSlot?] at hpc'; exact ⟨hpc'.symm, hphS.2.2.1, hphS.2.2.2⟩
                          | storeSlot _ => simp [Next.cursor, senderPendingSlot?] at hpc'; exact ⟨hpc'.symm, hphS.2.2.1, hphS.2.2.2.1⟩
                          | waitRoom | pubTail => simp [Next.cursor, senderPendingSlot?] at hpc'
                      obtain ⟨rfl, htlS, hroomS⟩ := hinfo
                      have hposLT := hltST df (le_refl _) hdMem
                      have hmST := coord_memST_le_stST (cap := cap) (inv.coord s df)
                      have hsh := hpi.shared (s, df)
                      have hmH := coord_memH_le_stH (cap := cap) (inv.coord s df)
                      have hneq := slot_ne_mod hcap (a := pos R s df tok) (b := k') (by omega) (by omega)
                      have hmodEq : k' % cap = pos R s df tok % cap := by
                        have := congrArg Fin.val hse; simpa [sl0, heNat] using this
                      exact hneq hmodEq.symm)
              }
          | storeOut tok acc sh =>
            simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            obtain ⟨rfl, rfl, rfl⟩ := hpc
            obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
            cases hfire with
            | store =>
              dsimp only at *
              let em : Emission := ⟨redAgent s, .access .store (recvOut s.val tok) .plain, .store (MemCell.real acc)⟩
              let occ : Occurrence := .issued (redAgent s) em
              let mem1 : DistState := cfg.mem.putCell (recvOut s.val tok) (MemCell.real acc)
              let cfg' : Config S4PC := {
                mem := mem1, history := cfg.history ++ [occ], pending := cfg.pending,
                pc := Function.update cfg.pc (redAgent s) (some (.ready (.red (.storeWH tok 0 sh)))) }
              change HBInv n T cap hcap R off cfg'
              apply hbInv_append_neutral (cfg' := cfg') H rfl
              · intro p kd mo ha; simp only [occ, em, Occurrence.access, Event.accesses,
                  List.mem_singleton, Prod.mk.injEq] at ha
                obtain ⟨_, rfl, _⟩ := ha; exact .recvOut s rfl rfl rfl
              · intro s' d1 sl kd mo ha; simp [occ, em, Occurrence.access, Event.accesses, channelSlot, recvOut] at ha
              · intro s' d1 kd mo
                refine ⟨fun ha => ?_, fun ha => ?_, fun ha => ?_, fun ha => ?_⟩ <;>
                  (simp only [occ, em, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha;
                   obtain ⟨_, heq, _⟩ := ha; simp [recvOut, channelTail, sharedTail, warpHead, channelHead] at heq)
              · intro s' d1; simp [toProtocolState, cfg', Function.update_of_ne (sender_ne_red s' d1 s)]
              · intro s' d1
                by_cases hs : s' = s
                · subst hs; simp [cfg', atPC, redRCount, recvOut]
                · simp [cfg', Function.update_of_ne (fun h => hs (redAgent_inj h))]
              · intro s' d1
                by_cases hs : s' = s
                · subst hs; simp [cfg', atPC, redWHPos, redTokOfCursor, recvOut]
                · simp [cfg', Function.update_of_ne (fun h => hs (redAgent_inj h))]
              · intro s' d1
                exact ⟨putCell_ne_region cfg.mem _ (by simp [channelTail, recvOut]),
                       putCell_ne_region cfg.mem _ (by simp [sharedTail, recvOut]),
                       putCell_ne_region cfg.mem _ (by simp [channelHead, recvOut])⟩
              · intro s' d1 nt h; simpa [cfg', Function.update_of_ne (coord_ne_red s' d1 s)] using h
              · intro s' d1 m h
                by_cases hs : s' = s
                · subst hs; simp [cfg', redPendingLoadSlot?] at h
                · simpa [cfg', Function.update_of_ne (fun h => hs (redAgent_inj h))] using h
              · intro s' d1 nt h; simpa [cfg', Function.update_of_ne (coord_ne_red s' d1 s)] using h
              · intro s' d1 k' h; simpa [cfg', Function.update_of_ne (sender_ne_red s' d1 s)] using h
          | storeWH tok d' sh =>
            simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            obtain ⟨rfl, rfl, rfl⟩ := hpc
            obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
            cases hfire with
            | store =>
              dsimp only at *
              obtain ⟨ht, hd', _⟩ := hph
              let df : Fin n := ⟨d', hd'⟩
              let em : Emission := ⟨redAgent s, .access .store (warpHead s.val d') (.atomic .cta .release),
                .store (.of .nat (nextHead (sh d')))⟩
              let occ : Occurrence := .issued (redAgent s) em
              let mem1 : DistState := cfg.mem.putCell (warpHead s.val d') (.of .nat (nextHead (sh d')))
              let nextPC : S4PC := if d' + 1 < n then .red (.storeWH tok (d' + 1) sh)
                else .red (.loadSH (tok + 1) 0 0 (fun _ => 0))
              let cfg' : Config S4PC := {
                mem := mem1, history := cfg.history ++ [occ], pending := cfg.pending,
                pc := Function.update cfg.pc (redAgent s) (some (.ready nextPC)) }
              have hwtOcc : AccessWellTyped n cap occ := by
                intro p kd mo ha; simp only [occ, em, Occurrence.access, Event.accesses,
                  List.mem_singleton, Prod.mk.injEq] at ha
                obtain ⟨_, rfl, rfl⟩ := ha
                exact .ctaSync s (Or.inr rfl) rfl rfl .release rfl
              have hnoSlot : ∀ (s' d1 : Fin n) (sl : Fin cap) kd mo,
                  ¬ occ.access (channelSlot cap s'.val d1.val sl.val) kd mo := by
                intro s' d1 sl kd mo ha; simp [occ, em, Occurrence.access, Event.accesses, channelSlot, warpHead] at ha
              have hnoWrite : ∀ q, q ≠ warpHead s.val d' → ∀ kd mo, occ.access q kd mo → kd.writes = false := by
                intro q hne kd mo ha; simp only [occ, em, Occurrence.access, Event.accesses,
                  List.mem_singleton, Prod.mk.injEq] at ha; obtain ⟨_, rfl, _⟩ := ha; exact absurd rfl hne
              have hwrEq : ∀ s' d1 : Fin n, (toProtocolState cap R cfg').written (s', d1) =
                  (toProtocolState cap R cfg).written (s', d1) :=
                fun s' d1 => by simp [toProtocolState, cfg', Function.update_of_ne (sender_ne_red s' d1 s)]
              have hrcEq : ∀ s' d1 : Fin n, redRCount n T cap R s' d1 (cfg'.pc (redAgent s')) =
                  redRCount n T cap R s' d1 (cfg.pc (redAgent s')) := by
                intro s' d1
                by_cases hs : s' = s
                · subst hs
                  simp only [cfg', Function.update_self, atPC, redRCount, warpHead, nextPC]
                  by_cases hn : d' + 1 < n
                  · simp [hn, redRCount]
                  · simp only [hn, ↓reduceIte, redRCount]
                    by_cases ht1 : tok + 1 < T
                    · simp [ht1]
                    · have hteq : tok + 1 = T := by omega
                      simp [ht1, hteq]
                · simp [cfg', Function.update_of_ne (fun h => hs (redAgent_inj h))]
              have hcoordEq : ∀ s' d1 : Fin n, cfg'.pc (coordAgent s' d1) = cfg.pc (coordAgent s' d1) :=
                fun s' d1 => by simp [cfg', Function.update_of_ne (coord_ne_red s' d1 s)]
              have hsendEq : ∀ s' d1 : Fin n, cfg'.pc (senderAgent s' d1) = cfg.pc (senderAgent s' d1) :=
                fun s' d1 => by simp [cfg', Function.update_of_ne (sender_ne_red s' d1 s)]
              have hmemOther : ∀ q, q ≠ warpHead s.val d' → mem1.cell q = cfg.mem.cell q :=
                fun q hne => DistState.cell_putCell_ne cfg.mem hne _
              change HBInv n T cap hcap R off cfg'
              refine {
                wellTyped := wellTyped_snoc H.wellTyped hwtOcc
                slotOrd := fun s' d1 sl => slotOrd_append_noAccess (H.slotOrd s' d1 sl) (hnoSlot s' d1 sl)
                noReadBefore := fun s' d1 sl hle j x kd mo hjx hp ha => by
                  rw [hrcEq] at hle
                  rcases getElem?_snoc_cases hjx with ⟨_, hjx'⟩ | ⟨_, rfl⟩
                  · exact H.noReadBefore s' d1 sl hle j x kd mo hjx' hp ha
                  · exact hnoSlot s' d1 sl kd mo ha
                tailHB := fun s' d1 => keepTail (cfg' := cfg') s' d1 rfl
                  (hmemOther _ (by intro h; simp [channelTail, warpHead] at h))
                  (hnoWrite _ (by intro h; simp [channelTail, warpHead] at h))
                  (fun sl hc => ⟨by simpa [hwrEq] using hc, fun kd mo _ => hnoSlot s' d1 sl kd mo⟩)
                coordTailHB := fun s' d1 nt hpc' => keepCoordTail (cfg' := cfg') s' d1 nt rfl
                  (by rwa [hcoordEq] at hpc')
                  (fun sl hc => ⟨by simpa [hwrEq] using hc, fun kd mo _ => hnoSlot s' d1 sl kd mo⟩)
                sharedTailHB := fun s' d1 => keepSharedTail (cfg' := cfg') s' d1 rfl
                  (hmemOther _ (by intro h; simp [sharedTail, warpHead] at h))
                  (hnoWrite _ (by intro h; simp [sharedTail, warpHead] at h))
                  (fun sl hc => ⟨by simpa [hwrEq] using hc, fun kd mo _ => hnoSlot s' d1 sl kd mo⟩)
                redWaitHB := fun s' d1 m hpc' => by
                  by_cases hs : s' = s
                  · subst hs
                    simp only [cfg', Function.update_self, nextPC] at hpc'
                    split_ifs at hpc' <;> simp [redPendingLoadSlot?] at hpc'
                  · exact keepRedWait (cfg' := cfg') s' d1 m rfl
                      (by simpa [cfg', Function.update_of_ne (fun h => hs (redAgent_inj h))] using hpc')
                      (fun kd mo _ ha => by simp [occ, em, Occurrence.access, Event.accesses, channelSlot, warpHead] at ha)
                warpHeadHB := fun s' d1 hpos => by
                  by_cases hsd : (s', d1) = (s, df)
                  · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd.symm
                    refine ⟨cfg.history.length, by simp [cfg'], occ, by simp [cfg'], rfl, noWriteAfter_self _ _ _,
                      fun sl _ j y kd mo hjy hp ha => ?_⟩
                    rcases getElem?_snoc_cases hjy with ⟨hjlt, hjy'⟩ | ⟨_, rfl⟩
                    · exact simpleHB_po hjlt hjy' hp rfl
                    · exact absurd ha (hnoSlot s df sl kd mo)
                  · have hneAddr : warpHead s'.val d1.val ≠ warpHead s.val d' := by
                      intro he; apply hsd; simp [warpHead, recvCta] at he
                      exact Prod.ext (Fin.ext he.1) (Fin.ext he.2)
                    have hwhEqOther : redWHPos n T R s' d1 (cfg'.pc (redAgent s')) =
                        redWHPos n T R s' d1 (cfg.pc (redAgent s')) := by
                      by_cases hs : s' = s
                      · subst hs
                        have hdne : d1.val ≠ d' := fun h => hsd (Prod.ext rfl (Fin.ext h))
                        simp only [cfg', Function.update_self, atPC, redWHPos, warpHead, ↓reduceIte, nextPC]
                        by_cases hn : d' + 1 < n
                        · simp only [hn, ↓reduceIte, redWHPos]
                          have hiff : d1.val < d' + 1 ↔ d1.val < d' := by omega
                          simp [hiff]
                        · have hlt1 : d1.val < d' := by have := d1.isLt; omega
                          simp [hn, redWHPos, redTokOfCursor, hlt1]
                      · simp [cfg', Function.update_of_ne (fun h => hs (redAgent_inj h))]
                    exact keepWarpHead (cfg' := cfg') s' d1 rfl hwhEqOther (hnoWrite _ hneAddr)
                      (fun sl hc => ⟨by simpa [hrcEq] using hc, fun kd mo _ => hnoSlot s' d1 sl kd mo⟩) hpos
                coordHeadHB := fun s' d1 nt hpc' => keepCoordHead (cfg' := cfg') s' d1 nt rfl
                  (by rwa [hcoordEq] at hpc')
                  (fun sl hc => ⟨by simpa [hrcEq] using hc, fun kd mo _ => hnoSlot s' d1 sl kd mo⟩)
                headHB := fun s' d1 => keepHead (cfg' := cfg') s' d1 rfl
                  (hmemOther _ (by intro h; simp [channelHead, warpHead] at h))
                  (hnoWrite _ (by intro h; simp [channelHead, warpHead] at h))
                  (fun sl hc => ⟨by simpa [hrcEq] using hc, fun kd mo _ => hnoSlot s' d1 sl kd mo⟩)
                senderWaitHB := fun s' d1 k' hcapk hpc' => keepSenderWait (cfg' := cfg') s' d1 k' rfl hcapk
                  (by rwa [hsendEq] at hpc')
                  (fun kd mo _ => hnoSlot s' d1 ⟨k' % cap, Nat.mod_lt _ hcap⟩ kd mo)
              }
  | deliver outstanding =>
    simp [inv.pending_nil] at outstanding

private theorem hbInv_run (hAN : AfterNotifyS4 n T R σ₀)
    (hRL : RowLayoutS4 n T R off back σ₀) (hST : StartS4 n σ₀)
    {sched : Schedule} {f : Config S4PC}
    (hrun : Run (parametricCombineS4Launch n T cap hcap R off)
      ((parametricCombineS4Launch n T cap hcap R off).initial σ₀) sched f) :
    HBInv n T cap hcap R off f := by
  have aux : ∀ {s : Config S4PC} {cs : Schedule} {t : Config S4PC},
      ExecInv n T cap hcap R off back false false σ₀ s →
      HBInv n T cap hcap R off s →
      Run (parametricCombineS4Launch n T cap hcap R off) s cs t →
      HBInv n T cap hcap R off t := by
    intro s cs t inv H h
    induction h with
    | nil => exact H
    | cons mv _ ih =>
      exact ih (execInv_step hAN hRL hST inv mv).2 (hbInv_step hAN hRL hST inv H mv)
  exact aux (execInv_initial hAN hST) (hbInv_initial hAN hST) hrun

/-- Kernel-checked `DRF` for the parametric N-agent K28 S4 launch under the explicit premises
`AfterNotifyS4`, `RowLayoutS4`, and `StartS4` (`AfterNotifyS4` is discharged by `#2640` for the
protocol model, not here) across all ranks `n`, token counts `T`, ring capacities `cap ≥ 1`,
routings `R`, offsets `off`, and payloads `back`. -/
theorem parametricCombineS4_drf (n T cap : Nat) (hcap : 0 < cap)
    (R : MoERouting n T) (off : Fin n → Fin n → Nat)
    (back : Fin n → RankTensor n (Fin T × Unit)) (σ₀ : DistState)
    (hAN : AfterNotifyS4 n T R σ₀) (hRL : RowLayoutS4 n T R off back σ₀) (hST : StartS4 n σ₀) :
    DRF (parametricCombineS4Launch n T cap hcap R off) σ₀ := by
  intro sched f hrun hrace
  have H := hbInv_run hAN hRL hST hrun
  obtain ⟨i, j, x, y, p, k1, k2, m1, m2, hlt, hix, hjy, hx, hy, hwr, hnotAtom, hnotHB⟩ := hrace
  have hwt1 := H.wellTyped i x hix p k1 m1 hx
  have hwt2 := H.wellTyped j y hjy p k2 m2 hy
  cases hwt1 with
  | readOnly hreg1 hnw1 =>
    cases hwt2 with
    | readOnly _ hnw2 => rcases hwr with h | h <;> simp_all
    | sysSync hreg2 _ _ => rcases hreg1 with h1 | h1 <;> rcases hreg2 with h2 | h2 <;> simp_all
    | ctaSync _ hreg2 _ _ _ _ => rcases hreg1 with h1 | h1 <;> rcases hreg2 with h2 | h2 <;> simp_all
    | recvOut _ hreg2 _ _ => rcases hreg1 with h1 | h1 <;> simp_all
    | slot _ _ _ heq _ _ => rw [heq] at hreg1; simp [channelSlot] at hreg1
  | sysSync hreg1 o1 hm1 =>
    subst hm1
    cases hwt2 with
    | readOnly hreg2 _ => rcases hreg1 with h1 | h1 <;> rcases hreg2 with h2 | h2 <;> simp_all
    | sysSync _ o2 hm2 => subst hm2; exact hnotAtom ⟨trivial, trivial⟩
    | ctaSync _ hreg2 _ _ _ _ => rcases hreg1 with h1 | h1 <;> rcases hreg2 with h2 | h2 <;> simp_all
    | recvOut _ hreg2 _ _ => rcases hreg1 with h1 | h1 <;> simp_all
    | slot _ _ _ heq _ _ => rw [heq] at hreg1; simp [channelSlot] at hreg1
  | ctaSync s1 hreg1 hsp1 hcta1 o1 hm1 =>
    subst hm1
    cases hwt2 with
    | readOnly hreg2 _ => rcases hreg1 with h1 | h1 <;> rcases hreg2 with h2 | h2 <;> simp_all
    | sysSync hreg2 _ _ => rcases hreg1 with h1 | h1 <;> rcases hreg2 with h2 | h2 <;> simp_all
    | ctaSync s2 _ hsp2 hcta2 o2 hm2 =>
      subst hm2
      have hctaEq : x.owner.cta? = y.owner.cta? := by
        rw [hcta1, hcta2]
        exact congrArg some (Space.shared.inj (hsp1.symm.trans hsp2))
      exact hnotAtom ⟨⟨by rw [hcta1]; simp, hctaEq⟩, ⟨by rw [hcta1]; simp, hctaEq⟩⟩
    | recvOut _ hreg2 _ _ => rcases hreg1 with h1 | h1 <;> simp_all
    | slot _ _ _ heq _ _ => rw [heq] at hreg1; simp [channelSlot] at hreg1
  | recvOut s1 hreg1 hsp1 hprog1 =>
    cases hwt2 with
    | readOnly hreg2 _ => rcases hreg2 with h2 | h2 <;> simp_all
    | sysSync hreg2 _ _ => rcases hreg2 with h2 | h2 <;> simp_all
    | ctaSync _ hreg2 _ _ _ _ => rcases hreg2 with h2 | h2 <;> simp_all
    | recvOut s2 _ hsp2 hprog2 =>
      have hseq : s1 = s2 := Fin.ext (Space.global.inj (hsp1.symm.trans hsp2))
      subst hseq
      exact hnotHB (.single ⟨x, y, hix, hjy, hlt, Or.inl ⟨redAgent s1, hprog1, hprog2⟩⟩)
    | slot _ _ _ heq _ _ => rw [heq] at hreg1; simp [channelSlot] at hreg1
  | slot s1 d1 sl1 hp1 _ _ =>
    subst hp1
    exact hnotHB (simpleHB_to_hb (H.slotOrd s1 d1 sl1 i j x y k1 k2 m1 m2 hlt hix hjy hx hy))

/-- Kernel-checked `Safe` judgment (`SoundLaunch ∧ DRF ∧ ¬ Fault`) for `parametricCombineS4Launch`
under the explicit premises `AfterNotifyS4`, `RowLayoutS4`, and `StartS4`. -/
theorem parametricCombineS4_safe (n T cap : Nat) (hcap : 0 < cap)
    (R : MoERouting n T) (off : Fin n → Fin n → Nat)
    (back : Fin n → RankTensor n (Fin T × Unit)) (σ₀ : DistState)
    (hAN : AfterNotifyS4 n T R σ₀) (hRL : RowLayoutS4 n T R off back σ₀) (hST : StartS4 n σ₀) :
    Safe (parametricCombineS4Launch n T cap hcap R off) σ₀ :=
  ⟨parametricCombineS4_soundLaunch n T cap hcap R off,
   parametricCombineS4_drf n T cap hcap R off back σ₀ hAN hRL hST,
   parametricCombineS4_noFault n T cap hcap R off back σ₀ hAN hRL hST⟩

/-- Kernel-checked `Completes` judgment for `parametricCombineS4Launch` under the explicit
premises `AfterNotifyS4`, `RowLayoutS4`, and `StartS4`. -/
theorem parametricCombineS4_completes (n T cap : Nat) (hcap : 0 < cap)
    (R : MoERouting n T) (off : Fin n → Fin n → Nat)
    (back : Fin n → RankTensor n (Fin T × Unit)) (σ₀ : DistState)
    (hAN : AfterNotifyS4 n T R σ₀) (hRL : RowLayoutS4 n T R off back σ₀) (hST : StartS4 n σ₀) :
    Completes (parametricCombineS4Launch n T cap hcap R off) σ₀ := by
  obtain ⟨rest, g, hrun, hfin⟩ :=
    parametricCombineS4_canCompleteFromEveryPrefix n T cap hcap R off back σ₀ hAN hRL hST
      [] _ (.nil _)
  exact ⟨rest, g, hrun, hfin,
    parametricCombineS4_drf n T cap hcap R off back σ₀ hAN hRL hST rest g hrun⟩

/-- Kernel-checked `ImplementsAll` judgment for `parametricCombineS4Launch` under the explicit
premises `AfterNotifyS4`, `RowLayoutS4`, and `StartS4` (`AfterNotifyS4` is discharged by `#2640`
for the protocol model, not here), routed directly through `#2607`'s `Parametric.parametricCombine_correct`
via `s4_run_simulates_parametric` and `s4_complete_toProtocolState`. -/
theorem parametricCombineS4_implementsAll (n T cap : Nat) (hcap : 0 < cap)
    (R : MoERouting n T) (off : Fin n → Fin n → Nat)
    (back : Fin n → RankTensor n (Fin T × Unit)) (σ₀ : DistState)
    (hAN : AfterNotifyS4 n T R σ₀) (hRL : RowLayoutS4 n T R off back σ₀) (hST : StartS4 n σ₀) :
    ImplementsAll (parametricCombineS4Launch n T cap hcap R off) σ₀
      (fun f =>
        (∀ order : Fin n → Fin T → ReduceOrder (Fin n),
          (∀ s t, (order s t).CoversOn (R.dest s t)) →
          ∀ s t, combineOfS4State n T f.mem s (t, ()) = moeCombine order back s (t, ())) ∧
        ∀ s d : Fin n, readNatCell (f.mem.cell (channelTail s.val d.val)) = count R s d) := by
  refine ⟨parametricCombineS4_safe n T cap hcap R off back σ₀ hAN hRL hST, fun sched f hrun hfin => ?_⟩
  have hreach := s4_run_simulates_parametric n T cap hcap R off back σ₀ hAN hRL hST hrun
  have hcomp := s4_complete_toProtocolState n T cap R hfin
  have hcorr := (parametricCombine_correct R cap hcap off back
    (toProtocolState cap R ((parametricCombineS4Launch n T cap hcap R off).initial σ₀))
    (toProtocolState_afterNotify hAN) (toProtocolState_rowLayout hRL) (toProtocolState_start hST)).2.2.1
    (toProtocolState cap R f) hreach hcomp
  exact ⟨fun order hcov s t => hcorr.1 order hcov s t (), fun s d => hcorr.2 s d⟩

/-! ## Section 7: Parametric Single-Change Negative Controls -/

private theorem no_hb_out_of_pred {l : Launch S4PC} {h : History} {p : Addr}
    (P : Agent → Prop)
    (hActor : ∀ y ∈ h, ∀ eb, y.event? = some eb → y.program? = some eb.1)
    (hClosed : ∀ x ∈ h, ∀ a, x.program? = some a → P a →
      (∀ ea, x.event? = some ea →
        ea.1 = a ∧ ea.2.bump? = none ∧ (∀ tr, ea.2 ≠ .initiate tr) ∧
        (∀ (c : Counter) (m m' : Mode) (eb : Agent × Event),
          ea.2.releaseOf? = some (c, m) → Mode.Pairs l.reach p ea.1 eb.1 m m' → P eb.1)) ∧
      (∀ b tr st, x ≠ .delivered b tr st))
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
    rcases hEdge with ⟨c, hpx, hpy⟩ | hRound | ⟨c, tr, hInit, _⟩ |
      ⟨ea, eb, c, m, hEv, hEvY, hRel, _, hSync⟩ | hCount | hBar | hQuiet
    · rw [hpu] at hpx; cases hpx; exact ⟨au, hpy, hPau⟩
    · rcases hRound with ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hAt, _⟩
      rw [hu] at hAt
      have hBump := (hcl.1 _ hAt).2.1
      simp [Event.bump?] at hBump
    · exact absurd rfl ((hcl.1 _ hInit).2.2.1 tr)
    · obtain ⟨_, m1, m2, hr1, _, hPairs⟩ := hSync
      have hPb := (hcl.1 ea hEv).2.2.2 _ m1 m2 eb hr1 hPairs
      exact ⟨eb.1, hActor xv (List.mem_of_getElem? hv) eb hEvY, hPb⟩
    · rcases hCount with ⟨_, _, _, _, _, _, _, _, _, _, hAt, hBump, _⟩
      rw [hu] at hAt
      have := (hcl.1 _ hAt).2.1; rw [hBump] at this; cases this
    · rcases hBar with ⟨ca, tr, st, _, _, _, hDel, _⟩
      rw [hu] at hDel; cases hDel; exact absurd rfl (hcl.2 ca tr st)
    · rcases hQuiet with ⟨ca, tr, st, _, _, _, _, _, hDel, _⟩
      rw [hu] at hDel; cases hDel; exact absurd rfl (hcl.2 ca tr st)
  induction hHB generalizing xj with
  | single d => exact step_closed hi hpi hPa hj d
  | @tail u _ _ dstep ih =>
    have ⟨xu, hxu⟩ : ∃ xu, h[u]? = some xu := by rcases dstep with ⟨xu, _, hxu, _⟩; exact ⟨xu, hxu⟩
    obtain ⟨au, hpu, hPau⟩ := ih hxu
    exact step_closed hxu hpu hPau hj dstep

private theorem next_emit_relaxed_cta {s₀ : Fin n} {a : Agent} {pc : S4PC} {σ : DistState}
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → S4PC}
    (hcta : a.cta? = some (recvCta s₀.val))
    (hnext : (parametricCombineProgramWithCta n T cap R off true false a).next pc σ = .emitGroup h t k) :
    ∀ c m, h.event.releaseOf? = some (c, m) →
      m = .plain ∨ m = .atomic .sys .relaxed ∨ ∃ o, m = .atomic .cta o := by
  unfold parametricCombineProgramWithCta at hnext
  dsimp only at hnext
  split at hnext
  · simp [Agent.cta?, recvCta] at hcta
  · rename_i s d ph
    by_cases hs : s < n
    · by_cases hd : d < n
      · simp only [hs, hd, ↓reduceDIte, coordNextWithCta] at hnext
        cases ph with
        | waitTail cur =>
          by_cases hlt : cur < count R ⟨s, hs⟩ ⟨d, hd⟩
          · simp only [hlt, ↓reduceIte, Next.emitGroup.injEq] at hnext
            obtain ⟨rfl, _, _⟩ := hnext; intro c m hr; simp [Event.releaseOf?] at hr
          · simp [hlt] at hnext
        | pubShared cur newTail =>
          simp only [Next.emitGroup.injEq] at hnext
          obtain ⟨rfl, _, _⟩ := hnext; intro c m hr
          simp only [Event.releaseOf?, AccessKind.writes, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hr
          exact Or.inr (Or.inr ⟨.release, hr.2.symm⟩)
        | waitWarpHead newTail =>
          simp only [Next.emitGroup.injEq] at hnext
          obtain ⟨rfl, _, _⟩ := hnext; intro c m hr; simp [Event.releaseOf?] at hr
        | pubHead newTail =>
          simp only [Next.emitGroup.injEq] at hnext
          obtain ⟨rfl, _, _⟩ := hnext; intro c m hr
          simp only [Event.releaseOf?, AccessKind.writes, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hr
          exact Or.inr (Or.inl hr.2.symm)
      · simp [hs, hd] at hnext
    · simp [hs] at hnext
  · rename_i s ph
    by_cases hs : s < n
    · simp only [hs, ↓reduceDIte, redNextWithCta] at hnext
      cases ph with
      | loadSH t' d' acc' sh' =>
        by_cases hlt : t' < T
        · simp only [hlt, ↓reduceIte, Next.emitGroup.injEq] at hnext
          obtain ⟨rfl, _, _⟩ := hnext; intro c m hr; simp [Event.releaseOf?, AccessKind.writes] at hr
        · simp [hlt] at hnext
      | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ =>
        simp only [Next.emitGroup.injEq] at hnext
        obtain ⟨rfl, _, _⟩ := hnext; intro c m hr; simp [Event.releaseOf?, AccessKind.writes] at hr
      | storeOut _ _ _ =>
        simp only [Next.emitGroup.injEq] at hnext
        obtain ⟨rfl, _, _⟩ := hnext; intro c m hr
        simp only [Event.releaseOf?, AccessKind.writes, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hr
        exact Or.inl hr.2.symm
      | storeWH _ _ _ =>
        simp only [Next.emitGroup.injEq] at hnext
        obtain ⟨rfl, _, _⟩ := hnext; intro c m hr
        simp only [Event.releaseOf?, AccessKind.writes, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hr
        exact Or.inr (Or.inr ⟨.release, hr.2.symm⟩)
    · simp [hs] at hnext
  · cases hnext

private def RelaxedHistInv (s₀ : Fin n) (cfg : Config S4PC) : Prop :=
  (∀ a h t k, cfg.pc a = some (.waiting h t k) →
    t = [] ∧ h.actor = a ∧ h.event.bump? = none ∧ (∀ tr, h.event ≠ .initiate tr) ∧
    (a.cta? = some (recvCta s₀.val) → ∀ c m, h.event.releaseOf? = some (c, m) →
      m = .plain ∨ m = .atomic .sys .relaxed ∨ ∃ o, m = .atomic .cta o)) ∧
  cfg.pending = [] ∧
  (∀ x ∈ cfg.history,
    (∀ eb, x.event? = some eb → x.program? = some eb.1) ∧
    (∀ b tr st, x ≠ .delivered b tr st) ∧
    (∀ a, x.program? = some a → a.cta? = some (recvCta s₀.val) →
      ∀ ea, x.event? = some ea →
        ea.1 = a ∧ ea.2.bump? = none ∧ (∀ tr, ea.2 ≠ .initiate tr) ∧
        ∀ c m, ea.2.releaseOf? = some (c, m) →
          m = .plain ∨ m = .atomic .sys .relaxed ∨ ∃ o, m = .atomic .cta o))

private theorem relaxedHistInv_run (s₀ : Fin n) {sched : Schedule} {f : Config S4PC}
    (hrun : Run (LW n T cap hcap R off true false) ((LW n T cap hcap R off true false).initial σ₀) sched f) :
    RelaxedHistInv s₀ f := by
  have hinit : RelaxedHistInv s₀ ((LW n T cap hcap R off true false).initial σ₀) := by
    refine ⟨fun a h t k hpc => ?_, rfl, fun x hx => by simp [Launch.initial] at hx⟩
    simp only [Launch.initial, LW, parametricCombineS4TwoFlagLaunchWith] at hpc
    cases hs : parametricCombineStart n a <;> simp [hs] at hpc
  have hstep : ∀ {c₁ c₂ : Config S4PC} {ch : Choice},
      RelaxedHistInv s₀ c₁ → step (LW n T cap hcap R off true false) c₁ ch c₂ → RelaxedHistInv s₀ c₂ := by
    intro c₁ c₂ ch ⟨hw, hp, hh⟩ hs
    cases hs with
    | @segment a pc seg mem atPC _ _ _ _ =>
      refine ⟨fun b h t k hpc => ?_, hp, fun x hx => ?_⟩
      · by_cases e : b = a
        · subst e
          simp only [Function.update_self, LW, parametricCombineS4TwoFlagLaunchWith] at hpc
          cases hn : (parametricCombineProgramWithCta n T cap R off true false b).next pc c₁.mem with
          | finish => simp [hn, Next.cursor] at hpc
          | emitGroup h0 t0 k0 =>
            simp only [hn, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            obtain ⟨rfl, rfl, _⟩ := hpc
            obtain ⟨rfl, hact, hnb, hni⟩ := next_emit_props_withCta hn
            exact ⟨rfl, hact, hnb, hni, fun hcta => next_emit_relaxed_cta hcta hn⟩
        · exact hw b h t k (by simpa [Function.update_of_ne e] using hpc)
      · rcases List.mem_append.mp hx with hx | hx
        · exact hh x hx
        · simp only [List.mem_singleton] at hx; subst hx
          exact ⟨fun eb he => by simp [Occurrence.event?] at he,
                 (fun _ _ _ h => by cases h),
                 fun _ _ _ _ he => by simp [Occurrence.event?] at he⟩
    | @fire a h t k _ _ atPC _ hgroup =>
      obtain ⟨rfl, hact, hnb, hni, hctaRel⟩ := hw a h t k atPC
      obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
      refine ⟨fun b h' t' k' hpc => ?_, ?_, fun x hx => ?_⟩
      · by_cases e : b = a
        · subst e; simp at hpc
        · exact hw b h' t' k' (by simpa [Function.update_of_ne e] using hpc)
      · cases hfire <;> first | exact hp | exact absurd rfl (hni _)
      · rcases List.mem_append.mp hx with hx | hx
        · exact hh x hx
        · simp only [List.mem_singleton] at hx; subst hx
          refine ⟨fun eb he => ?_, (fun _ _ _ hc => by cases hc), fun b hb hcta ea he => ?_⟩
          · simp only [Occurrence.event?, Option.some.injEq] at he
            subst he; simp [Occurrence.program?, hact]
          · simp only [Occurrence.program?, Option.some.injEq] at hb; subst hb
            simp only [Occurrence.event?, Option.some.injEq] at he; subst he
            exact ⟨hact, hnb, hni, hctaRel hcta⟩
    | deliver outstanding => simp [hp] at outstanding
  have go : ∀ {c₁ c₂ : Config S4PC} {cs : Schedule},
      RelaxedHistInv s₀ c₁ → Run (LW n T cap hcap R off true false) c₁ cs c₂ → RelaxedHistInv s₀ c₂ := by
    intro c₁ c₂ cs hc hr
    induction hr with
    | nil => exact hc
    | cons st _ ih => exact ih (hstep hc st)
  exact go hinit hrun

private theorem pos_tok_le_redRCount {cfg : Config S4PC}
    (inv : ExecInv n T cap hcap R off back hr cp σ₀ cfg) (s d : Fin n) :
    pos R s d ((toProtocolState cap R cfg).tok s) ≤ redRCount n T cap R s d (cfg.pc (redAgent s)) := by
  rcases inv.red s with ⟨hnone, _⟩ | ⟨ph, hpc, hph⟩
  · simp [toProtocolState, hnone, redTokOfCursor, redRCount]
  · rcases hpc with hpc | ⟨hpc, hlt⟩
    · cases ph with
      | loadSH t _ _ _ =>
        simp only [toProtocolState, hpc, redTokOfCursor, redRCount]
        by_cases ht : t < T
        · simp [ht]
        · have hteq : t = T := by omega
          simp [ht, hteq]
      | waitST t _ _ _ _ =>
        obtain ⟨_, ht, _⟩ := hph; simp [toProtocolState, hpc, redTokOfCursor, redRCount, ht]
      | loadSlot t _ _ _ _ =>
        obtain ⟨_, ht, _⟩ := hph; simp [toProtocolState, hpc, redTokOfCursor, redRCount, ht]
      | storeOut t _ _ =>
        simp only [toProtocolState, hpc, redTokOfCursor, redRCount]
        exact pos_mono R s d (Nat.le_succ t)
      | storeWH t _ _ => simp [toProtocolState, hpc, redTokOfCursor, redRCount]
    · cases ph with
      | loadSH t d' _ _ =>
        have ht : t < T := hlt
        obtain ⟨hd', _⟩ := hph.2.2.2 ht
        have hdiv : (t * n + d') / n = t := by
          rw [Nat.mul_comm, Nat.mul_add_div (Nat.lt_of_le_of_lt (Nat.zero_le d') hd'),
            Nat.div_eq_of_lt hd', Nat.add_zero]
        simp [toProtocolState, hpc, redNextWithCta, ht, Next.cursor, redTokOfCursor, redRCount, sendHeadAddr, hdiv]
      | waitST t _ _ _ _ =>
        obtain ⟨_, ht, _⟩ := hph
        simp [toProtocolState, hpc, redNextWithCta, Next.cursor, redTokOfCursor, redRCount, ht]
      | loadSlot t d' _ _ e =>
        obtain ⟨_, ht, _⟩ := hph
        have hdiv : (d' * cap + e.toNat % cap) / cap = d' := by
          rw [Nat.mul_comm, Nat.mul_add_div hcap, Nat.div_eq_of_lt (Nat.mod_lt _ hcap), Nat.add_zero]
        simp only [toProtocolState, hpc, redNextWithCta, Next.cursor, redTokOfCursor, redRCount,
          channelSlot, String.reduceEq, ↓reduceIte, redAdvancePeer, hdiv]
        split_ifs <;> simp [ht]
      | storeOut t _ _ =>
        simp only [toProtocolState, hpc, redNextWithCta, Next.cursor, redTokOfCursor, redRCount, recvOut, ↓reduceIte]
        exact pos_mono R s d (Nat.le_succ t)
      | storeWH t _ _ =>
        simp only [toProtocolState, hpc, redNextWithCta, Next.cursor, redTokOfCursor, redRCount, warpHead,
          String.reduceEq, ↓reduceIte]
        split_ifs <;> rfl

private def ReuseWitnessInv (s₀ d₀ : Fin n) (cfg : Config S4PC) : Prop :=
  (0 < redRCount n T cap R s₀ d₀ (cfg.pc (redAgent s₀)) →
    ∃ i < cfg.history.length, ∃ x : Occurrence, cfg.history[i]? = some x ∧
      x.program? = some (redAgent s₀) ∧
      x.access (channelSlot cap s₀.val d₀.val 0) .load .plain) ∧
  (cap < (toProtocolState cap R cfg).written (s₀, d₀) →
    ∃ i j : Nat, i < j ∧ ∃ x y : Occurrence, cfg.history[i]? = some x ∧ cfg.history[j]? = some y ∧
      x.program? = some (redAgent s₀) ∧ x.access (channelSlot cap s₀.val d₀.val 0) .load .plain ∧
      y.program? = some (senderAgent s₀ d₀) ∧ y.access (channelSlot cap s₀.val d₀.val 0) .store .plain)

private theorem reuseWitnessInv_run (hAN : AfterNotifyS4 n T R σ₀)
    (hRL : RowLayoutS4 n T R off back σ₀) (hST : StartS4 n σ₀)
    (s₀ d₀ : Fin n) (hreuse : cap < count R s₀ d₀) {sched : Schedule} {f : Config S4PC}
    (hrun : Run (LW n T cap hcap R off hr cp) ((LW n T cap hcap R off hr cp).initial σ₀) sched f) :
    ReuseWitnessInv (cap := cap) (R := R) s₀ d₀ f := by
  have hinit : ReuseWitnessInv (cap := cap) (R := R) s₀ d₀ ((LW n T cap hcap R off hr cp).initial σ₀) := by
    refine ⟨fun h => ?_, fun h => ?_⟩
    · by_cases hT : 0 < T
      · simp [Launch.initial, LW, parametricCombineS4TwoFlagLaunchWith, redRCount, hT, pos] at h
      · have hT0 : T = 0 := by omega
        subst hT0; simp [Launch.initial, LW, parametricCombineS4TwoFlagLaunchWith, redRCount, pos] at h
    · simp [toProtocolState, Launch.initial, LW, parametricCombineS4TwoFlagLaunchWith, senderWrittenOfCursor] at h
  have hstep : ∀ {cfg cfg' : Config S4PC} {ch : Choice},
      ExecInv n T cap hcap R off back hr cp σ₀ cfg →
      ReuseWitnessInv (cap := cap) (R := R) s₀ d₀ cfg →
      step (LW n T cap hcap R off hr cp) cfg ch cfg' →
      ReuseWitnessInv (cap := cap) (R := R) s₀ d₀ cfg' := by
    intro cfg cfg' ch inv ⟨h1, h2⟩ hs
    have hpi := execInv_paramInv hAN hRL hST inv
    have lift1 : ∀ (occ : Occurrence), cfg'.history = cfg.history ++ [occ] →
        (0 < redRCount n T cap R s₀ d₀ (cfg.pc (redAgent s₀))) →
        ∃ i < cfg'.history.length, ∃ x : Occurrence, cfg'.history[i]? = some x ∧
          x.program? = some (redAgent s₀) ∧ x.access (channelSlot cap s₀.val d₀.val 0) .load .plain := by
      intro occ hh hpos
      obtain ⟨i, hi, x, hix, hp, ha⟩ := h1 hpos
      exact ⟨i, by rw [hh]; simp; omega, x, by rw [hh, List.getElem?_append_left hi]; exact hix, hp, ha⟩
    have lift2 : ∀ (occ : Occurrence), cfg'.history = cfg.history ++ [occ] →
        (cap < (toProtocolState cap R cfg).written (s₀, d₀)) →
        ∃ i j : Nat, i < j ∧ ∃ x y : Occurrence, cfg'.history[i]? = some x ∧ cfg'.history[j]? = some y ∧
          x.program? = some (redAgent s₀) ∧ x.access (channelSlot cap s₀.val d₀.val 0) .load .plain ∧
          y.program? = some (senderAgent s₀ d₀) ∧ y.access (channelSlot cap s₀.val d₀.val 0) .store .plain := by
      intro occ hh hlt
      obtain ⟨i, j, hij, x, y, hix, hjy, hpx, hax, hpy, hay⟩ := h2 hlt
      have hi : i < cfg.history.length := (List.getElem?_eq_some_iff.mp hix).1
      have hj : j < cfg.history.length := (List.getElem?_eq_some_iff.mp hjy).1
      exact ⟨i, j, hij, x, y, by rw [hh, List.getElem?_append_left hi]; exact hix,
        by rw [hh, List.getElem?_append_left hj]; exact hjy, hpx, hax, hpy, hay⟩
    cases hs with
    | @segment a pc seg mem atPC code _ _ success =>
      have hseg := execInv_segment inv atPC code success
      have hrcEq : redRCount n T cap R s₀ d₀ (Function.update cfg.pc a
          (((LW n T cap hcap R off hr cp).program a).next pc cfg.mem).cursor (redAgent s₀)) =
          redRCount n T cap R s₀ d₀ (cfg.pc (redAgent s₀)) := by
        by_cases ha : redAgent s₀ = a
        · subst ha
          rcases inv.red s₀ with ⟨hnone, _⟩ | ⟨ph, hpc, hph⟩
          · rw [atPC] at hnone; cases hnone
          · rcases hpc with hpc | ⟨hpc, _⟩
            · rw [atPC] at hpc; cases hpc
              simp only [Function.update_self, LW, parametricCombineS4TwoFlagLaunchWith, program_next_red_withCta, atPC]
              unfold redNextWithCta
              cases ph with
              | loadSH tok d' acc sh =>
                by_cases ht : tok < T
                · obtain ⟨hd', _⟩ := hph.2.2.2 ht
                  have hdiv : (tok * n + d') / n = tok := by
                    rw [Nat.mul_comm, Nat.mul_add_div (Nat.lt_of_le_of_lt (Nat.zero_le d') hd'),
                      Nat.div_eq_of_lt hd', Nat.add_zero]
                  have hmod : (tok * n + d') % n = d' := by
                    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hd']
                  simp [ht, Next.cursor, redRCount, sendHeadAddr, hdiv, hmod]
                · simp [ht, Next.cursor, redRCount]
              | waitST _ _ _ _ _ => simp [Next.cursor, redRCount]
              | loadSlot _ d' _ _ e =>
                have hdiv : (d' * cap + e.toNat % cap) / cap = d' := by
                  rw [Nat.mul_comm, Nat.mul_add_div hcap, Nat.div_eq_of_lt (Nat.mod_lt _ hcap), Nat.add_zero]
                simp only [Next.cursor, redRCount, channelSlot, String.reduceEq, ↓reduceIte, hdiv, redAdvancePeer]
                split_ifs <;> rfl
              | storeOut _ _ _ => simp [Next.cursor, redRCount, recvOut]
              | storeWH _ _ _ =>
                simp only [Next.cursor, redRCount, warpHead, String.reduceEq, ↓reduceIte]
                split_ifs <;> rfl
            · exact absurd (hpc.symm.trans atPC) (next_cursor_ne_ready _ _)
        · simp [Function.update_of_ne ha]
      exact ⟨fun hpos => lift1 _ rfl (by simpa [hrcEq] using hpos),
             fun hlt => lift2 _ rfl (by simpa [hseg.1] using hlt)⟩
    | @fire a h t kcont _ _ atPC _ hgroup =>
      have hstartSome : (parametricCombineStart n a).isSome := by
        by_contra hn
        have hnone : parametricCombineStart n a = none := by
          cases hs' : parametricCombineStart n a <;> simp_all
        rw [inv.other_none a hnone] at atPC; cases atPC
      have htNil : t = [] := by
        rcases start_isSome_cases hstartSome with ⟨s, d, rfl⟩ | ⟨s, d, rfl⟩ | ⟨s, rfl⟩
        · rcases inv.sender s d with ⟨hnone, _⟩ | ⟨k, ph, hpc, _, _⟩
          · rw [atPC] at hnone; cases hnone
          · rcases hpc with hpc | ⟨hpc, hlt⟩
            · rw [atPC] at hpc; cases hpc
            · rw [atPC] at hpc; unfold senderNext at hpc; simp only [hlt, ↓reduceIte] at hpc
              cases ph <;> simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc <;>
                exact hpc.2.1
        · rcases inv.coord s d with ⟨hnone, _⟩ | ⟨ph, hpc, _⟩
          · rw [atPC] at hnone; cases hnone
          · rcases hpc with hpc | ⟨hpc, hlt⟩
            · rw [atPC] at hpc; cases hpc
            · rw [atPC] at hpc; unfold coordNextWithCta at hpc
              cases ph with
              | waitTail _ =>
                simp only [hlt, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
                exact hpc.2.1
              | pubShared _ _ | waitWarpHead _ | pubHead _ =>
                simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
                exact hpc.2.1
        · rcases inv.red s with ⟨hnone, _⟩ | ⟨ph, hpc, _⟩
          · rw [atPC] at hnone; cases hnone
          · rcases hpc with hpc | ⟨hpc, hlt⟩
            · rw [atPC] at hpc; cases hpc
            · rw [atPC] at hpc; unfold redNextWithCta at hpc
              cases ph with
              | loadSH _ _ _ _ =>
                simp only [hlt, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
                exact hpc.2.1
              | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ | storeOut _ _ _ | storeWH _ _ _ =>
                simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
                exact hpc.2.1
      subst htNil
      obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
      rcases start_isSome_cases hstartSome with ⟨s, d, rfl⟩ | ⟨s, d, rfl⟩ | ⟨s, rfl⟩
      · -- Sender fire: `redRCount` unchanged; `written (s₀, d₀)` increases only on `(s₀, d₀).storeSlot`
        have hrcEq : ∀ cur, redRCount n T cap R s₀ d₀ (Function.update cfg.pc (senderAgent s d) cur (redAgent s₀)) =
            redRCount n T cap R s₀ d₀ (cfg.pc (redAgent s₀)) :=
          fun _ => by simp [Function.update_of_ne (sender_ne_red s d s₀).symm]
        refine ⟨fun hpos => lift1 _ rfl (by simpa [hrcEq] using hpos), fun hltW => ?_⟩
        by_cases hsd : (s, d) = (s₀, d₀)
        · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsd
          rcases inv.sender s d with ⟨hnone, _⟩ | ⟨k, ph, hpc, hk, hph⟩
          · rw [atPC] at hnone; cases hnone
          · rcases hpc with hpc | ⟨hpc, hlt⟩
            · rw [atPC] at hpc; cases hpc
            · rw [atPC] at hpc; unfold senderNext at hpc; simp only [hlt, ↓reduceIte] at hpc
              cases ph with
              | waitRoom =>
                simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
                obtain ⟨rfl, _, rfl⟩ := hpc
                exact lift2 _ rfl (by simpa [toProtocolState, atPC, senderWrittenOfCursor] using hltW)
              | loadX =>
                simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
                obtain ⟨rfl, _, rfl⟩ := hpc
                exact lift2 _ rfl (by simpa [toProtocolState, atPC, senderWrittenOfCursor] using hltW)
              | pubTail =>
                simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
                obtain ⟨rfl, _, rfl⟩ := hpc
                exact lift2 _ rfl (by simpa [toProtocolState, atPC, senderWrittenOfCursor] using hltW)
              | storeSlot val =>
                simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
                obtain ⟨rfl, _, rfl⟩ := hpc
                simp only [toProtocolState, Function.update_self, senderWrittenOfCursor] at hltW
                by_cases hcapLt : cap < k
                · exact lift2 _ rfl (by rw [hph.2.1]; exact hcapLt)
                · have hkeq : k = cap := by omega
                  have hroom : k + 1 ≤ readNatCell (cfg.mem.cell (channelHead s.val d.val)) + cap := hph.2.2.2.1
                  have hmH := coord_memH_le_stH (cap := cap) (inv.coord s d)
                  have hposPos : 0 < pos R s d ((toProtocolState cap R cfg).tok s) := by
                    rcases hpi.head s d with hhead | hcnt
                    · omega
                    · rw [hcnt]; omega
                  have hrcPos : 0 < redRCount n T cap R s d (cfg.pc (redAgent s)) :=
                    lt_of_lt_of_le hposPos (pos_tok_le_redRCount inv s d)
                  obtain ⟨i, hi, x, hix, hpx, hax⟩ := h1 hrcPos
                  refine ⟨i, cfg.history.length, hi, x,
                    .issued (senderAgent s d) ⟨senderAgent s d, .access .store (channelSlot cap s.val d.val (k % cap)) .plain, .store val⟩,
                    by rw [List.getElem?_append_left hi]; exact hix, by simp, hpx, hax, rfl, ?_⟩
                  rw [hkeq, Nat.mod_self]
                  simp [Occurrence.access, Event.accesses]
        · have hne : senderAgent s₀ d₀ ≠ senderAgent s d :=
            fun e => hsd (by obtain ⟨rfl, rfl⟩ := senderAgent_inj e; rfl)
          exact lift2 _ rfl (by simpa [toProtocolState, Function.update_of_ne hne] using hltW)
      · -- Coordinator fire: neither `redRCount` nor `written` changes
        exact ⟨fun hpos => lift1 _ rfl (by simpa [Function.update_of_ne (coord_ne_red s d s₀).symm] using hpos),
               fun hlt => lift2 _ rfl (by simpa [toProtocolState, Function.update_of_ne (sender_ne_coord s₀ d₀ s d)] using hlt)⟩
      · -- Reduction warp fire: `written` unchanged; `redRCount` increases only on `s = s₀` `loadSlot` at `d = d₀`
        refine ⟨fun hpos => ?_,
                fun hlt => lift2 _ rfl (by simpa [toProtocolState, Function.update_of_ne (sender_ne_red s₀ d₀ s)] using hlt)⟩
        by_cases hs : s = s₀
        · subst hs
          rcases inv.red s with ⟨hnone, _⟩ | ⟨ph, hpc, hph⟩
          · rw [atPC] at hnone; cases hnone
          · rcases hpc with hpc | ⟨hpc, hcond⟩
            · rw [atPC] at hpc; cases hpc
            · rw [atPC] at hpc; unfold redNextWithCta at hpc
              cases ph with
              | loadSH tok d' acc sh =>
                simp only [hcond, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
                obtain ⟨rfl, _, rfl⟩ := hpc
                cases hfire with
                | load =>
                  dsimp only at *
                  obtain ⟨hd', _⟩ := hph.2.2.2 hcond
                  have hdiv : (tok * n + d') / n = tok := by
                    rw [Nat.mul_comm, Nat.mul_add_div (Nat.lt_of_le_of_lt (Nat.zero_le d') hd'),
                      Nat.div_eq_of_lt hd', Nat.add_zero]
                  have hmod : (tok * n + d') % n = d' := by
                    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hd']
                  have hrcEq : redRCount n T cap R s d₀ (some (.ready
                      (let e := readIntCellOpt (some (cfg.mem.cell (sendHeadAddr n s.val tok d')))
                       let sh' := Function.update sh d' e
                       if 0 ≤ e then .red (.waitST tok d' acc sh' e) else .red (redAdvancePeer n tok d' acc sh')))) =
                      redRCount n T cap R s d₀ (cfg.pc (redAgent s)) := by
                    have heEq : readIntCellOpt (some (cfg.mem.cell (sendHeadAddr n s.val tok d'))) =
                        k27SendHead R s ⟨tok, hcond⟩ ⟨d', hd'⟩ := by
                      rw [inv.mem_sh s ⟨tok, hcond⟩ ⟨d', hd'⟩]; rfl
                    dsimp only
                    rw [heEq]
                    simp only [atPC, redRCount, sendHeadAddr, ↓reduceIte, hdiv, hmod, hcond, ↓reduceDIte]
                    by_cases hnn : 0 ≤ k27SendHead R s ⟨tok, hcond⟩ ⟨d', hd'⟩
                    · simp [hnn, redRCount, hcond]
                    · have hnotMem : (⟨d', hd'⟩ : Fin n) ∉ R.dest s ⟨tok, hcond⟩ :=
                        fun hm => hnn ((k27SendHead_nonneg R s ⟨tok, hcond⟩ ⟨d', hd'⟩).mpr hm)
                      simp only [hnn, ↓reduceIte, redAdvancePeer]
                      by_cases hn : d' + 1 < n
                      · simp only [hn, ↓reduceIte, redRCount, hcond, ↓reduceDIte]
                        by_cases hde : d₀.val = d'
                        · have h1 : d₀ = ⟨d', hd'⟩ := Fin.ext hde; subst h1; simp [hnotMem]
                        · have hiff : d₀.val < d' + 1 ↔ d₀.val < d' := by omega
                          simp [hiff]
                      · simp only [hn, ↓reduceIte, redRCount]
                        rw [pos_succ R s d₀ ⟨tok, hcond⟩]
                        by_cases hde : d₀.val = d'
                        · have h1 : d₀ = ⟨d', hd'⟩ := Fin.ext hde; subst h1; simp [hnotMem]
                        · have hlt1 : d₀.val < d' := by have := d₀.isLt; omega
                          simp [hlt1]
                  exact lift1 _ rfl (by simpa [Function.update_self, hrcEq] using hpos)
              | waitST tok d' acc sh e =>
                simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
                obtain ⟨rfl, _, rfl⟩ := hpc
                exact lift1 _ rfl (by simpa [Function.update_self, atPC, redRCount] using hpos)
              | storeOut tok acc sh =>
                simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
                obtain ⟨rfl, _, rfl⟩ := hpc
                exact lift1 _ rfl (by simpa [Function.update_self, atPC, redRCount, recvOut] using hpos)
              | storeWH tok d' sh =>
                simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
                obtain ⟨rfl, _, rfl⟩ := hpc
                obtain ⟨ht, _, _⟩ := hph
                have hrcEq : redRCount n T cap R s d₀ (some (.ready
                    (if d' + 1 < n then .red (.storeWH tok (d' + 1) sh) else .red (.loadSH (tok + 1) 0 0 (fun _ => 0))))) =
                    redRCount n T cap R s d₀ (cfg.pc (redAgent s)) := by
                  simp only [atPC, redRCount, warpHead, String.reduceEq, ↓reduceIte]
                  by_cases hn : d' + 1 < n
                  · simp [hn, redRCount]
                  · simp only [hn, ↓reduceIte, redRCount]
                    by_cases ht1 : tok + 1 < T
                    · simp [ht1]
                    · have hteq : tok + 1 = T := by omega
                      simp [ht1, hteq]
                exact lift1 _ rfl (by simpa [Function.update_self, hrcEq] using hpos)
              | loadSlot tok d' acc sh e =>
                simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
                obtain ⟨rfl, _, rfl⟩ := hpc
                cases hfire with
                | load =>
                  dsimp only at *
                  obtain ⟨_, ht, hd', he, hnn, _⟩ := hph
                  let df : Fin n := ⟨d', hd'⟩
                  have hdMem : df ∈ R.dest s ⟨tok, ht⟩ := (k27SendHead_nonneg R s ⟨tok, ht⟩ df).mp (he ▸ hnn)
                  have heNat : e.toNat = pos R s df tok := by rw [he]; exact k27SendHead_toNat R s ⟨tok, ht⟩ df hdMem
                  have hdiv : (d' * cap + e.toNat % cap) / cap = d' := by
                    rw [Nat.mul_comm, Nat.mul_add_div hcap, Nat.div_eq_of_lt (Nat.mod_lt _ hcap), Nat.add_zero]
                  by_cases hde : d₀ = df
                  · by_cases hposOld : 0 < pos R s d₀ tok
                    · have hrcOld : redRCount n T cap R s d₀ (cfg.pc (redAgent s)) = pos R s d₀ tok := by
                        simp only [atPC, redRCount, channelSlot, String.reduceEq, ↓reduceIte, hdiv, redAdvancePeer]
                        split_ifs <;> simp [ht, hde, df]
                      exact lift1 _ rfl (by rw [hrcOld]; exact hposOld)
                    · have hzero : pos R s d₀ tok = 0 := by omega
                      have heZero : e.toNat % cap = 0 := by rw [heNat, ← hde, hzero, Nat.zero_mod]
                      refine ⟨cfg.history.length, by simp,
                        .issued (redAgent s) ⟨redAgent s, .access .load (channelSlot cap s.val d' (e.toNat % cap)) .plain, .noValue⟩,
                        by simp, rfl, ?_⟩
                      have hd0Eq : d₀.val = d' := congrArg Fin.val hde
                      simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq,
                        heZero, hd0Eq, and_self]
                  · have hrcEq : redRCount n T cap R s d₀ (some (.ready (.red (redAdvancePeer n tok d'
                        (acc + readRealCellOpt (some (cfg.mem.cell (channelSlot cap s.val d' (e.toNat % cap))))) sh)))) =
                        redRCount n T cap R s d₀ (cfg.pc (redAgent s)) := by
                      have hdne : d₀.val ≠ d' := fun h => hde (Fin.ext h)
                      simp only [atPC, redRCount, channelSlot, String.reduceEq, ↓reduceIte, hdiv, redAdvancePeer]
                      by_cases hn : d' + 1 < n
                      · simp only [hn, ↓reduceIte, redRCount, ht, ↓reduceDIte]
                        have hiff : d₀.val < d' + 1 ↔ d₀.val < d' := by omega
                        simp [hiff]
                      · simp only [hn, ↓reduceIte, redRCount, ht, ↓reduceDIte]
                        rw [pos_succ R s d₀ ⟨tok, ht⟩]
                        have hlt1 : d₀.val < d' := by have := d₀.isLt; omega
                        simp [hlt1]
                    exact lift1 _ rfl (by simpa [Function.update_self, hrcEq] using hpos)
        · exact lift1 _ rfl (by simpa [Function.update_of_ne (fun h => hs (redAgent_inj h).symm)] using hpos)
    | deliver outstanding => simp [inv.pending_nil] at outstanding
  have go : ∀ {c₁ c₂ : Config S4PC} {cs : Schedule},
      ExecInv n T cap hcap R off back hr cp σ₀ c₁ →
      ReuseWitnessInv (cap := cap) (R := R) s₀ d₀ c₁ →
      Run (LW n T cap hcap R off hr cp) c₁ cs c₂ →
      ReuseWitnessInv (cap := cap) (R := R) s₀ d₀ c₂ := by
    intro c₁ c₂ cs inv rw' hr'
    induction hr' with
    | nil => exact rw'
    | cons st _ ih =>
      exact ih (execInv_step hAN hRL hST inv st).2 (hstep inv rw' st)
  exact go (execInv_initial hAN hST) hinit hrun

/-- Parametric single-change G2(a) memory-mode negative control: changing ONLY `DC:265`'s
`channel_head_idx` store from `.atomic .sys .release` to `.atomic .sys .relaxed`
(`headStoreRelaxed := true`) breaks `DRF` for every `n, T, cap ≥ 1, R, off, back, σ₀`
having any channel `(s₀, d₀)` with ring reuse (`cap < count R s₀ d₀`). -/
theorem parametricCombineS4_relaxedHead_not_drf (n T cap : Nat) (hcap : 0 < cap)
    (R : MoERouting n T) (off : Fin n → Fin n → Nat)
    (back : Fin n → RankTensor n (Fin T × Unit)) (σ₀ : DistState)
    (hAN : AfterNotifyS4 n T R σ₀) (hRL : RowLayoutS4 n T R off back σ₀) (hST : StartS4 n σ₀)
    (s₀ d₀ : Fin n) (hreuse : cap < count R s₀ d₀) :
    ¬ DRF (parametricCombineS4LaunchWith n T cap hcap R off true true) σ₀ := by
  rw [← parametricCombineS4TwoFlagLaunchWith_false n T cap hcap R off true true]
  intro hdrf
  obtain ⟨sched, f, hrun, hfin⟩ :=
    execInv_canCompleteFromEveryPrefix (hr := true) (cp := false) hAN hRL hST [] _ (.nil _)
  have inv := execInv_run hAN hRL hST hrun
  have hrel := relaxedHistInv_run s₀ hrun
  have hrw := reuseWitnessInv_run hAN hRL hST s₀ d₀ hreuse hrun
  have hwrC : (toProtocolState cap R f).written (s₀, d₀) = count R s₀ d₀ := by
    rcases inv.sender s₀ d₀ with ⟨_, hw, _⟩ | ⟨_, phS, hpc, _, _⟩
    · exact hw
    · rcases hpc with hpc | ⟨hpc, hlt⟩
      · rw [hfin.1 (senderAgent s₀ d₀)] at hpc; cases hpc
      · rw [hfin.1 (senderAgent s₀ d₀)] at hpc
        unfold senderNext at hpc; simp only [hlt, ↓reduceIte] at hpc
        cases phS <;> simp [Next.cursor] at hpc
  obtain ⟨i, j, hij, xi, xj, hix, hjy, hpx, hax, hpy, hay⟩ := hrw.2 (by rw [hwrC]; exact hreuse)
  apply hdrf sched f hrun
  refine ⟨i, j, xi, xj, channelSlot cap s₀.val d₀.val 0, .load, .store, .plain, .plain,
    hij, hix, hjy, hax, hay, Or.inr rfl, by simp [Mode.AtomicFor], ?_⟩
  intro hHB
  have hno := no_hb_out_of_pred (P := fun a => a.cta? = some (recvCta s₀.val))
    (fun y hy eb he => (hrel.2.2 y hy).1 eb he)
    (fun x hx a hpa hcta =>
      ⟨fun ea he => by
        obtain ⟨h1, h2, h3, h4⟩ := (hrel.2.2 x hx).2.2 a hpa hcta ea he
        refine ⟨h1, h2, h3, fun c m m' eb hrel' hpairs => ?_⟩
        rcases h4 c m hrel' with rfl | rfl | ⟨o, rfl⟩
        · cases m' <;> simp [Mode.Pairs] at hpairs
        · cases m' <;> simp [Mode.Pairs, MemOrder.releases] at hpairs
        · cases m' with
          | plain => simp [Mode.Pairs] at hpairs
          | shmem _ => simp [Mode.Pairs] at hpairs
          | atomic _ _ => rw [← hpairs.2.2.1.2, h1]; exact hcta,
       (hrel.2.2 x hx).2.1⟩)
    hix hpx rfl hjy hHB
  obtain ⟨b, hpb, hbcta⟩ := hno
  rw [hpy] at hpb; cases hpb
  simp [senderAgent, sendCta, recvCta, Agent.cta?] at hbcta

private theorem next_emit_ctaPlain_red {s₀ : Fin n} {a : Agent} {pc : S4PC} {σ : DistState}
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → S4PC}
    (hred : a = redAgent s₀)
    (hnext : (parametricCombineProgramWithCta n T cap R off hr true a).next pc σ = .emitGroup h t k) :
    ∀ c m, h.event.releaseOf? = some (c, m) → m = .plain := by
  subst hred
  unfold parametricCombineProgramWithCta at hnext
  dsimp only [redAgent, recvCta] at hnext
  cases pc with
  | sender _ _ | coord _ => cases hnext
  | red ph =>
    simp only [s₀.isLt, ↓reduceDIte, redNextWithCta] at hnext
    cases ph with
    | loadSH t' d' acc' sh' =>
      by_cases hlt : t' < T
      · simp only [hlt, ↓reduceIte, Next.emitGroup.injEq] at hnext
        obtain ⟨rfl, _, _⟩ := hnext; intro c m hm; simp [Event.releaseOf?, AccessKind.writes] at hm
      · simp [hlt] at hnext
    | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ =>
      simp only [Next.emitGroup.injEq] at hnext
      obtain ⟨rfl, _, _⟩ := hnext; intro c m hm; simp [Event.releaseOf?, AccessKind.writes] at hm
    | storeOut _ _ _ =>
      simp only [Next.emitGroup.injEq] at hnext
      obtain ⟨rfl, _, _⟩ := hnext; intro c m hm
      simp only [Event.releaseOf?, AccessKind.writes, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hm
      exact hm.2.symm
    | storeWH _ _ _ =>
      simp only [Next.emitGroup.injEq] at hnext
      obtain ⟨rfl, _, _⟩ := hnext; intro c m hm
      simp only [Event.releaseOf?, AccessKind.writes, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hm
      exact hm.2.symm

private def CtaPlainRedHistInv (s₀ : Fin n) (cfg : Config S4PC) : Prop :=
  (∀ a h t k, cfg.pc a = some (.waiting h t k) →
    t = [] ∧ h.actor = a ∧ h.event.bump? = none ∧ (∀ tr, h.event ≠ .initiate tr) ∧
    (a = redAgent s₀ → ∀ c m, h.event.releaseOf? = some (c, m) → m = .plain)) ∧
  cfg.pending = [] ∧
  (∀ x ∈ cfg.history,
    (∀ eb, x.event? = some eb → x.program? = some eb.1) ∧
    (∀ b tr st, x ≠ .delivered b tr st) ∧
    (∀ a, x.program? = some a → a = redAgent s₀ →
      ∀ ea, x.event? = some ea →
        ea.1 = a ∧ ea.2.bump? = none ∧ (∀ tr, ea.2 ≠ .initiate tr) ∧
        ∀ c m, ea.2.releaseOf? = some (c, m) → m = .plain))

private theorem ctaPlainRedHistInv_run (s₀ : Fin n) {sched : Schedule} {f : Config S4PC}
    (hrun : Run (LW n T cap hcap R off hr true) ((LW n T cap hcap R off hr true).initial σ₀) sched f) :
    CtaPlainRedHistInv s₀ f := by
  have hinit : CtaPlainRedHistInv s₀ ((LW n T cap hcap R off hr true).initial σ₀) := by
    refine ⟨fun a h t k hpc => ?_, rfl, fun x hx => by simp [Launch.initial] at hx⟩
    simp only [Launch.initial, LW, parametricCombineS4TwoFlagLaunchWith] at hpc
    cases hs : parametricCombineStart n a <;> simp [hs] at hpc
  have hstep : ∀ {c₁ c₂ : Config S4PC} {ch : Choice},
      CtaPlainRedHistInv s₀ c₁ → step (LW n T cap hcap R off hr true) c₁ ch c₂ → CtaPlainRedHistInv s₀ c₂ := by
    intro c₁ c₂ ch ⟨hw, hp, hh⟩ hs
    cases hs with
    | @segment a pc seg mem atPC _ _ _ _ =>
      refine ⟨fun b h t k hpc => ?_, hp, fun x hx => ?_⟩
      · by_cases e : b = a
        · subst e
          simp only [Function.update_self, LW, parametricCombineS4TwoFlagLaunchWith] at hpc
          cases hn : (parametricCombineProgramWithCta n T cap R off hr true b).next pc c₁.mem with
          | finish => simp [hn, Next.cursor] at hpc
          | emitGroup h0 t0 k0 =>
            simp only [hn, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            obtain ⟨rfl, rfl, _⟩ := hpc
            obtain ⟨rfl, hact, hnb, hni⟩ := next_emit_props_withCta hn
            exact ⟨rfl, hact, hnb, hni, fun hred => next_emit_ctaPlain_red hred hn⟩
        · exact hw b h t k (by simpa [Function.update_of_ne e] using hpc)
      · rcases List.mem_append.mp hx with hx | hx
        · exact hh x hx
        · simp only [List.mem_singleton] at hx; subst hx
          exact ⟨fun eb he => by simp [Occurrence.event?] at he,
                 (fun _ _ _ h => by cases h),
                 fun _ _ _ _ he => by simp [Occurrence.event?] at he⟩
    | @fire a h t k _ _ atPC _ hgroup =>
      obtain ⟨rfl, hact, hnb, hni, hredRel⟩ := hw a h t k atPC
      obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hgroup
      refine ⟨fun b h' t' k' hpc => ?_, ?_, fun x hx => ?_⟩
      · by_cases e : b = a
        · subst e; simp at hpc
        · exact hw b h' t' k' (by simpa [Function.update_of_ne e] using hpc)
      · cases hfire <;> first | exact hp | exact absurd rfl (hni _)
      · rcases List.mem_append.mp hx with hx | hx
        · exact hh x hx
        · simp only [List.mem_singleton] at hx; subst hx
          refine ⟨fun eb he => ?_, (fun _ _ _ hc => by cases hc), fun b hb hred ea he => ?_⟩
          · simp only [Occurrence.event?, Option.some.injEq] at he
            subst he; simp [Occurrence.program?, hact]
          · simp only [Occurrence.program?, Option.some.injEq] at hb; subst hb
            simp only [Occurrence.event?, Option.some.injEq] at he; subst he
            exact ⟨hact, hnb, hni, hredRel hred⟩
    | deliver outstanding => simp [hp] at outstanding
  have go : ∀ {c₁ c₂ : Config S4PC} {cs : Schedule},
      CtaPlainRedHistInv s₀ c₁ → Run (LW n T cap hcap R off hr true) c₁ cs c₂ → CtaPlainRedHistInv s₀ c₂ := by
    intro c₁ c₂ cs hc hr'
    induction hr' with
    | nil => exact hc
    | cons st _ ih => exact ih (hstep hc st)
  exact go hinit hrun

private theorem parametricCombineS4_ctaSharedPlain_anyHead_not_drf (hr : Bool)
    (n T cap : Nat) (hcap : 0 < cap) (R : MoERouting n T) (off : Fin n → Fin n → Nat)
    (back : Fin n → RankTensor n (Fin T × Unit)) (σ₀ : DistState)
    (hAN : AfterNotifyS4 n T R σ₀) (hRL : RowLayoutS4 n T R off back σ₀) (hST : StartS4 n σ₀)
    (s₀ d₀ : Fin n) (hreuse : cap < count R s₀ d₀) :
    ¬ DRF (parametricCombineS4TwoFlagLaunchWith n T cap hcap R off hr true true) σ₀ := by
  intro hdrf
  obtain ⟨sched, f, hrun, hfin⟩ :=
    execInv_canCompleteFromEveryPrefix (hr := hr) (cp := true) hAN hRL hST [] _ (.nil _)
  have inv := execInv_run hAN hRL hST hrun
  have hred := ctaPlainRedHistInv_run s₀ hrun
  have hrw := reuseWitnessInv_run hAN hRL hST s₀ d₀ hreuse hrun
  have hwrC : (toProtocolState cap R f).written (s₀, d₀) = count R s₀ d₀ := by
    rcases inv.sender s₀ d₀ with ⟨_, hw, _⟩ | ⟨_, phS, hpc, _, _⟩
    · exact hw
    · rcases hpc with hpc | ⟨hpc, hlt⟩
      · rw [hfin.1 (senderAgent s₀ d₀)] at hpc; cases hpc
      · rw [hfin.1 (senderAgent s₀ d₀)] at hpc
        unfold senderNext at hpc; simp only [hlt, ↓reduceIte] at hpc
        cases phS <;> simp [Next.cursor] at hpc
  obtain ⟨i, j, hij, xi, xj, hix, hjy, hpx, hax, hpy, hay⟩ := hrw.2 (by rw [hwrC]; exact hreuse)
  apply hdrf sched f hrun
  refine ⟨i, j, xi, xj, channelSlot cap s₀.val d₀.val 0, .load, .store, .plain, .plain,
    hij, hix, hjy, hax, hay, Or.inr rfl, by simp [Mode.AtomicFor], ?_⟩
  intro hHB
  have hno := no_hb_out_of_pred (P := fun a => a = redAgent s₀)
    (fun y hy eb he => (hred.2.2 y hy).1 eb he)
    (fun x hx a hpa hredEq =>
      ⟨fun ea he => by
        obtain ⟨h1, h2, h3, h4⟩ := (hred.2.2 x hx).2.2 a hpa hredEq ea he
        refine ⟨h1, h2, h3, fun c m m' eb hrel' hpairs => ?_⟩
        have hmPlain : m = .plain := h4 c m hrel'
        subst hmPlain
        cases m' <;> simp [Mode.Pairs] at hpairs,
       (hred.2.2 x hx).2.1⟩)
    hix hpx rfl hjy hHB
  obtain ⟨b, hpb, hbred⟩ := hno
  rw [hpy] at hpb; cases hpb
  exact sender_ne_red s₀ d₀ s₀ hbred

/-- Parametric single-change G3 memory-mode negative control: changing ONLY `DC:262`'s
`warp_channel_head_idx` wait and `DC:343–345`'s `warp_channel_head_idx` store from
`.atomic .cta .acquire`/`.release` to `.plain` (`ctaSharedPlain := true`, keeping
`headStoreRelaxed := false` and `symmOn := true`) breaks `DRF` for every
`n, T, cap ≥ 1, R, off, back, σ₀` having any channel `(s₀, d₀)` with ring reuse
(`cap < count R s₀ d₀`). -/
theorem parametricCombineS4_ctaSharedPlain_not_drf (n T cap : Nat) (hcap : 0 < cap)
    (R : MoERouting n T) (off : Fin n → Fin n → Nat)
    (back : Fin n → RankTensor n (Fin T × Unit)) (σ₀ : DistState)
    (hAN : AfterNotifyS4 n T R σ₀) (hRL : RowLayoutS4 n T R off back σ₀) (hST : StartS4 n σ₀)
    (s₀ d₀ : Fin n) (hreuse : cap < count R s₀ d₀) :
    ¬ DRF (parametricCombineS4TwoFlagLaunchWith n T cap hcap R off false true true) σ₀ :=
  parametricCombineS4_ctaSharedPlain_anyHead_not_drf false n T cap hcap R off back σ₀
    hAN hRL hST s₀ d₀ hreuse

/-- Parametric Option (B) K28 two-flag race theorem: setting both `headStoreRelaxed := true`
(G2(a) `DC:265` `.atomic .sys .relaxed`) and `ctaSharedPlain := true` (G3 `DC:262`/`DC:343–345`
`.plain`, with `symmOn := true`) on `parametricCombineS4TwoFlagLaunchWith` breaks `DRF` for
every `n, T, cap ≥ 1, R, off, back, σ₀` having any channel `(s₀, d₀)` with ring reuse
(`cap < count R s₀ d₀`). Note: this race proof needs only `ctaSharedPlain := true` (no CTA-release
edge leaves `redAgent s₀`); `headStoreRelaxed := true` is carried as a free flag here and adds
nothing to this race (its own standalone single-change race is
`parametricCombineS4_relaxedHead_not_drf`). Per waiting item 31, K28's two memory-mode findings
count as 1 candidate of class `"undocumented reliance (E-CU2, E-CU3)"`. -/
theorem parametricCombineS4_twoFlag_not_drf (n T cap : Nat) (hcap : 0 < cap)
    (R : MoERouting n T) (off : Fin n → Fin n → Nat)
    (back : Fin n → RankTensor n (Fin T × Unit)) (σ₀ : DistState)
    (hAN : AfterNotifyS4 n T R σ₀) (hRL : RowLayoutS4 n T R off back σ₀) (hST : StartS4 n σ₀)
    (s₀ d₀ : Fin n) (hreuse : cap < count R s₀ d₀) :
    ¬ DRF (parametricCombineS4TwoFlagLaunchWith n T cap hcap R off true true true) σ₀ :=
  parametricCombineS4_ctaSharedPlain_anyHead_not_drf true n T cap hcap R off back σ₀
    hAN hRL hST s₀ d₀ hreuse

/-- Parametric single-change symmetric-heap negative control: setting `symmOn := false` causes a
1-step `Fault` (and hence `¬ Safe`) for every `n, T, cap ≥ 1, R, off, σ₀` having any cross-rank
routed channel (`s₀ ≠ d₀` with `0 < count R s₀ d₀`). -/
theorem parametricCombineS4_nonSymm_fault (n T cap : Nat) (hcap : 0 < cap)
    (R : MoERouting n T) (off : Fin n → Fin n → Nat) (σ₀ : DistState)
    (s₀ d₀ : Fin n) (hne : s₀ ≠ d₀) (hcnt : 0 < count R s₀ d₀) :
    (∃ sched f,
      Run (parametricCombineS4LaunchWith n T cap hcap R off false false)
        ((parametricCombineS4LaunchWith n T cap hcap R off false false).initial σ₀) sched f ∧
      Fault (parametricCombineS4LaunchWith n T cap hcap R off false false) f) ∧
    ¬ Safe (parametricCombineS4LaunchWith n T cap hcap R off false false) σ₀ := by
  let Lns := parametricCombineS4LaunchWith n T cap hcap R off false false
  let a := senderAgent s₀ d₀
  let init := Lns.initial σ₀
  have hat0 : init.pc a = some (.ready (.sender 0 .waitRoom)) := by
    simp [init, Launch.initial, Lns, parametricCombineS4LaunchWith, a]
  let em : Emission := ⟨a, .wait (.word (channelHead s₀.val d₀.val)) .ge (0 + 1 - cap) (.atomic .sys .acquire), .noValue⟩
  let kcont : List (Option MemCell) → S4PC := fun _ => .sender 0 .loadX
  let f : Config S4PC := {
    mem := σ₀
    history := [.segment a ∅ ∅]
    pending := []
    pc := Function.update init.pc a (some (.waiting em [] kcont)) }
  have hcur : ((Lns.program a).next (.sender 0 .waitRoom) σ₀).cursor =
      some (.waiting em [] kcont) := by
    simp [Lns, parametricCombineS4LaunchWith, a, program_next_sender, senderNext, hcnt, Next.cursor, em, kcont]
  have hstep1 : step Lns init (.agent a) f := by
    have hs := step.segment (l := Lns) (s := init) (a := a) (pc := .sender 0 .waitRoom)
      (seg := idleSegment a) (mem := σ₀) hat0 rfl rfl
      (fun p hp => by simp [idleSegment] at hp) rfl
    simpa [f, init, Launch.initial, idleSegment, hcur, List.nil_append] using hs
  have hnotAcc : ¬ em.event.AccessibleBy Lns.symm em.actor := by
    intro hacc
    have ha := hacc .load (channelHead s₀.val d₀.val) (.atomic .sys .acquire) (by simp [em, Event.accesses])
    simp only [AccessibleAt, Accessible, channelHead, em, a, senderAgent, sendCta, Agent.rankOf,
      Lns, parametricCombineS4LaunchWith, Bool.false_eq_true, or_false] at ha
    exact hne (Fin.ext ha.2)
  have hfault : Fault Lns f := by
    refine Or.inl ⟨a, .waiting em [] kcont, by simp [f], ?_, ?_⟩
    · rintro ⟨next, hst⟩
      cases hst with
      | segment hat => simp [f] at hat
      | fire hat _ hgrp =>
        simp only [f, Function.update_self, Option.some.injEq, Cursor.waiting.injEq] at hat
        obtain ⟨rfl, rfl, _⟩ := hat
        cases hgrp with
        | cons hacc _ _ _ _ => exact hnotAcc hacc
    · rintro ⟨_, pre, x, post, mid, vs, heq, _, hblk⟩
      cases pre with
      | nil =>
        simp only [List.nil_append, List.cons.injEq] at heq
        obtain ⟨rfl, _⟩ := heq
        exact hnotAcc hblk.1
      | cons _ rest =>
        simp only [List.cons_append, List.cons.injEq] at heq
        exact List.append_ne_nil_of_right_ne_nil rest (List.cons_ne_nil x post) heq.2.symm
  have hrun : Run Lns init [.agent a] f := .cons hstep1 (.nil f)
  exact ⟨⟨[.agent a], f, hrun, hfault⟩, fun hsafe => hsafe.2.2 [.agent a] f hrun hfault⟩

end ExecutionProof

/-! ## Section 8: Parametric Non-Vacuity & Concrete 2-Rank / 3-Rank `cap = 1` Witnesses -/

/-- Parametric non-vacuity: for EVERY rank count `n`, token count `T`, ring capacity `cap`,
routing `R : MoERouting n T`, and payload `back`, there exist row offsets `off` and an S4
initial state `σ₀ : DistState` satisfying `AfterNotifyS4`, `RowLayoutS4`, and `StartS4`. -/
theorem s4_premises_satisfiable (n T cap : Nat) (R : MoERouting n T)
    (back : Fin n → RankTensor n (Fin T × Unit)) :
    ∃ (off : Fin n → Fin n → Nat) (σ₀ : DistState),
      AfterNotifyS4 n T R σ₀ ∧ RowLayoutS4 n T R off back σ₀ ∧ StartS4 n σ₀ := by
  obtain ⟨off, st0, _, hRL0, _⟩ := Parametric.premises_satisfiable R cap back
  let ctx0 : AgentContext := {
    regs := (default : VeriTile.Triton.BlockState).regs
    undef := fun _ _ => 0
    numPids := fun _ => 1 }
  let σ₀ : DistState := {
    numRanks := n
    cell := fun p =>
      if p.region.name = "x" then
        match p.space with
        | .global d => if hd : d < n then MemCell.real (st0.x ⟨d, hd⟩ p.offset ()) else .of .nat 0
        | _ => .of .nat 0
      else if p.region.name = "send_head" then
        match p.space with
        | .global s =>
          if hs : s < n then
            if ht : p.offset / n < T then
              if hd : p.offset % n < n then
                .of .int (k27SendHead R ⟨s, hs⟩ ⟨p.offset / n, ht⟩ ⟨p.offset % n, hd⟩)
              else .of .nat 0
            else .of .nat 0
          else .of .nat 0
        | _ => .of .nat 0
      else .of .nat 0
    context := fun _ => ctx0 }
  refine ⟨off, σ₀, ?_, ?_, ?_⟩
  · refine ⟨fun s d => by simp [σ₀, channelHead], fun s d => by simp [σ₀, channelTail], fun s t d => ?_⟩
    have hdiv : (t.val * n + d.val) / n = t.val := by
      rw [Nat.mul_comm, Nat.mul_add_div (Nat.lt_of_le_of_lt (Nat.zero_le d.val) d.isLt),
        Nat.div_eq_of_lt d.isLt, Nat.add_zero]
    have hmod : (t.val * n + d.val) % n = d.val := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt d.isLt]
    simp [σ₀, sendHeadAddr, s.isLt, hdiv, hmod, t.isLt, d.isLt]
  · intro s t d hd
    simp only [σ₀, xAddr, ↓reduceIte, d.isLt, ↓reduceDIte]
    exact congrArg MemCell.real (hRL0 s t d hd ())
  · exact ⟨fun s d => by simp [σ₀, sharedTail], fun s d => by simp [σ₀, warpHead]⟩

/-- All-to-all routing for concrete non-vacuity witnesses (`count = T` on every channel). -/
def allToAllRouting (n T : Nat) : MoERouting n T where
  dest _ _ := Finset.univ
  weight _ _ _ := 1

private theorem pos_allToAll (n T : Nat) (s d : Fin n) : ∀ k ≤ T, pos (allToAllRouting n T) s d k = k := by
  intro k
  induction k with
  | zero => intro _; rfl
  | succ k ih =>
    intro hle
    rw [pos, dif_pos (by omega), ih (by omega)]
    simp [allToAllRouting]

private theorem count_allToAll (n T : Nat) (s d : Fin n) : count (allToAllRouting n T) s d = T :=
  pos_allToAll n T s d T (le_refl T)

/-- Concrete non-vacuity witness 1: **2 ranks, 2 tokens, `cap = 1`** (ring reuse `count = 2 > 1`)
inhabiting all positive S4 judgments (`SoundLaunch`, `DRF`, `Safe`, `Completes`,
`CanCompleteFromEveryPrefix`, `ImplementsAll`), the `#2607` simulation link, and both
single-change negative controls (`¬ DRF` for `headStoreRelaxed := true`, `¬ Safe` for
`symmOn := false`). -/
theorem witness_2rank_cap1 (back : Fin 2 → RankTensor 2 (Fin 2 × Unit)) :
    let R := allToAllRouting 2 2
    ∃ (off : Fin 2 → Fin 2 → Nat) (σ₀ : DistState),
      AfterNotifyS4 2 2 R σ₀ ∧ RowLayoutS4 2 2 R off back σ₀ ∧ StartS4 2 σ₀ ∧
      SoundLaunch (parametricCombineS4Launch 2 2 1 (by decide) R off) ∧
      DRF (parametricCombineS4Launch 2 2 1 (by decide) R off) σ₀ ∧
      Safe (parametricCombineS4Launch 2 2 1 (by decide) R off) σ₀ ∧
      Completes (parametricCombineS4Launch 2 2 1 (by decide) R off) σ₀ ∧
      CanCompleteFromEveryPrefix (parametricCombineS4Launch 2 2 1 (by decide) R off) σ₀ ∧
      ImplementsAll (parametricCombineS4Launch 2 2 1 (by decide) R off) σ₀
        (fun f =>
          (∀ order : Fin 2 → Fin 2 → ReduceOrder (Fin 2),
            (∀ s t, (order s t).CoversOn (R.dest s t)) →
            ∀ s t, combineOfS4State 2 2 f.mem s (t, ()) = moeCombine order back s (t, ())) ∧
          ∀ s d : Fin 2, readNatCell (f.mem.cell (channelTail s.val d.val)) = count R s d) ∧
      (∀ sched f,
        Run (parametricCombineS4Launch 2 2 1 (by decide) R off)
          ((parametricCombineS4Launch 2 2 1 (by decide) R off).initial σ₀) sched f →
        Reachable R 1 (by decide) off
          (toProtocolState 1 R ((parametricCombineS4Launch 2 2 1 (by decide) R off).initial σ₀))
          (toProtocolState 1 R f)) ∧
      ¬ DRF (parametricCombineS4LaunchWith 2 2 1 (by decide) R off true true) σ₀ ∧
      ¬ Safe (parametricCombineS4LaunchWith 2 2 1 (by decide) R off false false) σ₀ := by
  intro R
  obtain ⟨off, σ₀, hAN, hRL, hST⟩ := s4_premises_satisfiable 2 2 1 R back
  have hcnt : count R 0 1 = 2 := count_allToAll 2 2 0 1
  refine ⟨off, σ₀, hAN, hRL, hST,
    parametricCombineS4_soundLaunch 2 2 1 (by decide) R off,
    parametricCombineS4_drf 2 2 1 (by decide) R off back σ₀ hAN hRL hST,
    parametricCombineS4_safe 2 2 1 (by decide) R off back σ₀ hAN hRL hST,
    parametricCombineS4_completes 2 2 1 (by decide) R off back σ₀ hAN hRL hST,
    parametricCombineS4_canCompleteFromEveryPrefix 2 2 1 (by decide) R off back σ₀ hAN hRL hST,
    parametricCombineS4_implementsAll 2 2 1 (by decide) R off back σ₀ hAN hRL hST,
    fun _ _ hrun => s4_run_simulates_parametric 2 2 1 (by decide) R off back σ₀ hAN hRL hST hrun,
    parametricCombineS4_relaxedHead_not_drf 2 2 1 (by decide) R off back σ₀ hAN hRL hST 0 1 (by omega),
    (parametricCombineS4_nonSymm_fault 2 2 1 (by decide) R off σ₀ 0 1 (by decide) (by omega)).2⟩

/-- Concrete non-vacuity witness 2: **3 ranks, 2 tokens, `cap = 1`** (21 concurrent agents,
ring reuse `count = 2 > 1` beyond 2 ranks) inhabiting all positive S4 judgments, the `#2607`
simulation link, and both single-change negative controls. -/
theorem witness_3rank_cap1 (back : Fin 3 → RankTensor 3 (Fin 2 × Unit)) :
    let R := allToAllRouting 3 2
    ∃ (off : Fin 3 → Fin 3 → Nat) (σ₀ : DistState),
      AfterNotifyS4 3 2 R σ₀ ∧ RowLayoutS4 3 2 R off back σ₀ ∧ StartS4 3 σ₀ ∧
      SoundLaunch (parametricCombineS4Launch 3 2 1 (by decide) R off) ∧
      DRF (parametricCombineS4Launch 3 2 1 (by decide) R off) σ₀ ∧
      Safe (parametricCombineS4Launch 3 2 1 (by decide) R off) σ₀ ∧
      Completes (parametricCombineS4Launch 3 2 1 (by decide) R off) σ₀ ∧
      CanCompleteFromEveryPrefix (parametricCombineS4Launch 3 2 1 (by decide) R off) σ₀ ∧
      ImplementsAll (parametricCombineS4Launch 3 2 1 (by decide) R off) σ₀
        (fun f =>
          (∀ order : Fin 3 → Fin 2 → ReduceOrder (Fin 3),
            (∀ s t, (order s t).CoversOn (R.dest s t)) →
            ∀ s t, combineOfS4State 3 2 f.mem s (t, ()) = moeCombine order back s (t, ())) ∧
          ∀ s d : Fin 3, readNatCell (f.mem.cell (channelTail s.val d.val)) = count R s d) ∧
      (∀ sched f,
        Run (parametricCombineS4Launch 3 2 1 (by decide) R off)
          ((parametricCombineS4Launch 3 2 1 (by decide) R off).initial σ₀) sched f →
        Reachable R 1 (by decide) off
          (toProtocolState 1 R ((parametricCombineS4Launch 3 2 1 (by decide) R off).initial σ₀))
          (toProtocolState 1 R f)) ∧
      ¬ DRF (parametricCombineS4LaunchWith 3 2 1 (by decide) R off true true) σ₀ ∧
      ¬ Safe (parametricCombineS4LaunchWith 3 2 1 (by decide) R off false false) σ₀ := by
  intro R
  obtain ⟨off, σ₀, hAN, hRL, hST⟩ := s4_premises_satisfiable 3 2 1 R back
  have hcnt : count R 0 2 = 2 := count_allToAll 3 2 0 2
  refine ⟨off, σ₀, hAN, hRL, hST,
    parametricCombineS4_soundLaunch 3 2 1 (by decide) R off,
    parametricCombineS4_drf 3 2 1 (by decide) R off back σ₀ hAN hRL hST,
    parametricCombineS4_safe 3 2 1 (by decide) R off back σ₀ hAN hRL hST,
    parametricCombineS4_completes 3 2 1 (by decide) R off back σ₀ hAN hRL hST,
    parametricCombineS4_canCompleteFromEveryPrefix 3 2 1 (by decide) R off back σ₀ hAN hRL hST,
    parametricCombineS4_implementsAll 3 2 1 (by decide) R off back σ₀ hAN hRL hST,
    fun _ _ hrun => s4_run_simulates_parametric 3 2 1 (by decide) R off back σ₀ hAN hRL hST hrun,
    parametricCombineS4_relaxedHead_not_drf 3 2 1 (by decide) R off back σ₀ hAN hRL hST 0 2 (by omega),
    (parametricCombineS4_nonSymm_fault 3 2 1 (by decide) R off σ₀ 0 2 (by decide) (by omega)).2⟩

/-- Zero-binder concrete non-vacuity instance of the Option (B) K28 two-flag race theorem for
**2 ranks, 2 tokens, `cap = 1`** (`headStoreRelaxed := true`, `symmOn := true`,
`ctaSharedPlain := true`), derived directly from `parametricCombineS4_twoFlag_not_drf` (race driven by `ctaSharedPlain := true`; `headStoreRelaxed := true` is carried as a free flag). -/
theorem witness_2rank_cap1_twoFlag_not_drf :
    let R := allToAllRouting 2 2
    let back : Fin 2 → RankTensor 2 (Fin 2 × Unit) :=
      fun s d idx => ((s.val * 4 + d.val * 2 + idx.1.val + 1 : Nat) : ℝ)
    ∃ (off : Fin 2 → Fin 2 → Nat) (σ₀ : DistState),
      AfterNotifyS4 2 2 R σ₀ ∧ RowLayoutS4 2 2 R off back σ₀ ∧ StartS4 2 σ₀ ∧
      ¬ DRF (parametricCombineS4TwoFlagLaunchWith 2 2 1 (by decide) R off true true true) σ₀ := by
  intro R back
  obtain ⟨off, σ₀, hAN, hRL, hST⟩ := s4_premises_satisfiable 2 2 1 R back
  have hcnt : count R 0 1 = 2 := count_allToAll 2 2 0 1
  exact ⟨off, σ₀, hAN, hRL, hST,
    parametricCombineS4_twoFlag_not_drf 2 2 1 (by decide) R off back σ₀ hAN hRL hST 0 1 (by omega)⟩

/-- Zero-binder concrete non-vacuity instance of the Option (B) K28 two-flag race theorem for
**3 ranks, 2 tokens, `cap = 1`** (`headStoreRelaxed := true`, `symmOn := true`,
`ctaSharedPlain := true`), derived directly from `parametricCombineS4_twoFlag_not_drf` (race driven by `ctaSharedPlain := true`; `headStoreRelaxed := true` is carried as a free flag). -/
theorem witness_3rank_cap1_twoFlag_not_drf :
    let R := allToAllRouting 3 2
    let back : Fin 3 → RankTensor 3 (Fin 2 × Unit) :=
      fun s d idx => ((s.val * 6 + d.val * 2 + idx.1.val + 1 : Nat) : ℝ)
    ∃ (off : Fin 3 → Fin 3 → Nat) (σ₀ : DistState),
      AfterNotifyS4 3 2 R σ₀ ∧ RowLayoutS4 3 2 R off back σ₀ ∧ StartS4 3 σ₀ ∧
      ¬ DRF (parametricCombineS4TwoFlagLaunchWith 3 2 1 (by decide) R off true true true) σ₀ := by
  intro R back
  obtain ⟨off, σ₀, hAN, hRL, hST⟩ := s4_premises_satisfiable 3 2 1 R back
  have hcnt : count R 0 2 = 2 := count_allToAll 3 2 0 2
  exact ⟨off, σ₀, hAN, hRL, hST,
    parametricCombineS4_twoFlag_not_drf 3 2 1 (by decide) R off back σ₀ hAN hRL hST 0 2 (by omega)⟩

/-- Zero-binder concrete non-vacuity instance of the single-change G3 memory-mode control for
**2 ranks, 2 tokens, `cap = 1`** (`headStoreRelaxed := false`, `symmOn := true`,
`ctaSharedPlain := true`), derived directly from `parametricCombineS4_ctaSharedPlain_not_drf`. -/
theorem witness_2rank_cap1_ctaSharedPlain_not_drf :
    let R := allToAllRouting 2 2
    let back : Fin 2 → RankTensor 2 (Fin 2 × Unit) :=
      fun s d idx => ((s.val * 4 + d.val * 2 + idx.1.val + 1 : Nat) : ℝ)
    ∃ (off : Fin 2 → Fin 2 → Nat) (σ₀ : DistState),
      AfterNotifyS4 2 2 R σ₀ ∧ RowLayoutS4 2 2 R off back σ₀ ∧ StartS4 2 σ₀ ∧
      ¬ DRF (parametricCombineS4TwoFlagLaunchWith 2 2 1 (by decide) R off false true true) σ₀ := by
  intro R back
  obtain ⟨off, σ₀, hAN, hRL, hST⟩ := s4_premises_satisfiable 2 2 1 R back
  have hcnt : count R 0 1 = 2 := count_allToAll 2 2 0 1
  exact ⟨off, σ₀, hAN, hRL, hST,
    parametricCombineS4_ctaSharedPlain_not_drf 2 2 1 (by decide) R off back σ₀ hAN hRL hST 0 1 (by omega)⟩

/-! ## Section 9: Statement & Trust-Assumption Audits -/

#axiomsClean parametricCombineS4_soundLaunchWith
#axiomsClean parametricCombineS4_soundLaunch
#axiomsClean parametricCombineS4TwoFlagLaunchWith_false
#axiomsClean toProtocolState_afterNotify
#axiomsClean toProtocolState_rowLayout
#axiomsClean toProtocolState_start
#axiomsClean s4_step_simulates_parametric
#axiomsClean s4_run_simulates_parametric
#axiomsClean s4_complete_toProtocolState
#axiomsClean parametricCombineS4_noFault
#axiomsClean parametricCombineS4_canCompleteFromEveryPrefix
#axiomsClean parametricCombineS4_drf
#axiomsClean parametricCombineS4_safe
#axiomsClean parametricCombineS4_completes
#axiomsClean parametricCombineS4_implementsAll
#axiomsClean parametricCombineS4_relaxedHead_not_drf
#axiomsClean parametricCombineS4_ctaSharedPlain_not_drf
#axiomsClean parametricCombineS4_twoFlag_not_drf
#axiomsClean parametricCombineS4_nonSymm_fault
#axiomsClean s4_premises_satisfiable
#axiomsClean witness_2rank_cap1
#axiomsClean witness_3rank_cap1
#axiomsClean witness_2rank_cap1_twoFlag_not_drf
#axiomsClean witness_3rank_cap1_twoFlag_not_drf
#axiomsClean witness_2rank_cap1_ctaSharedPlain_not_drf

/--
info: Trust assumptions used by parametricCombineS4_soundLaunchWith:
  none
-/
#guard_msgs in #print_trust_assumptions parametricCombineS4_soundLaunchWith

/--
info: Trust assumptions used by parametricCombineS4_soundLaunch:
  none
-/
#guard_msgs in #print_trust_assumptions parametricCombineS4_soundLaunch

/--
info: Trust assumptions used by toProtocolState_afterNotify:
  none
-/
#guard_msgs in #print_trust_assumptions toProtocolState_afterNotify

/--
info: Trust assumptions used by toProtocolState_rowLayout:
  none
-/
#guard_msgs in #print_trust_assumptions toProtocolState_rowLayout

/--
info: Trust assumptions used by toProtocolState_start:
  none
-/
#guard_msgs in #print_trust_assumptions toProtocolState_start

/--
info: Trust assumptions used by s4_step_simulates_parametric:
  none
-/
#guard_msgs in #print_trust_assumptions s4_step_simulates_parametric

/--
info: Trust assumptions used by s4_run_simulates_parametric:
  none
-/
#guard_msgs in #print_trust_assumptions s4_run_simulates_parametric

/--
info: Trust assumptions used by s4_complete_toProtocolState:
  none
-/
#guard_msgs in #print_trust_assumptions s4_complete_toProtocolState

/--
info: Trust assumptions used by parametricCombineS4_noFault:
  none
-/
#guard_msgs in #print_trust_assumptions parametricCombineS4_noFault

/--
info: Trust assumptions used by parametricCombineS4_canCompleteFromEveryPrefix:
  none
-/
#guard_msgs in #print_trust_assumptions parametricCombineS4_canCompleteFromEveryPrefix

/--
info: Trust assumptions used by parametricCombineS4_drf:
  none
-/
#guard_msgs in #print_trust_assumptions parametricCombineS4_drf

/--
info: Trust assumptions used by parametricCombineS4_safe:
  none
-/
#guard_msgs in #print_trust_assumptions parametricCombineS4_safe

/--
info: Trust assumptions used by parametricCombineS4_completes:
  none
-/
#guard_msgs in #print_trust_assumptions parametricCombineS4_completes

/--
info: Trust assumptions used by parametricCombineS4_implementsAll:
  none
-/
#guard_msgs in #print_trust_assumptions parametricCombineS4_implementsAll

/--
info: Trust assumptions used by parametricCombineS4_relaxedHead_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions parametricCombineS4_relaxedHead_not_drf

/--
info: Trust assumptions used by parametricCombineS4TwoFlagLaunchWith_false:
  none
-/
#guard_msgs in #print_trust_assumptions parametricCombineS4TwoFlagLaunchWith_false

/--
info: Trust assumptions used by parametricCombineS4_ctaSharedPlain_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions parametricCombineS4_ctaSharedPlain_not_drf

/--
info: Trust assumptions used by parametricCombineS4_twoFlag_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions parametricCombineS4_twoFlag_not_drf

/--
info: Trust assumptions used by parametricCombineS4_nonSymm_fault:
  none
-/
#guard_msgs in #print_trust_assumptions parametricCombineS4_nonSymm_fault

/--
info: Trust assumptions used by s4_premises_satisfiable:
  none
-/
#guard_msgs in #print_trust_assumptions s4_premises_satisfiable

/--
info: Trust assumptions used by witness_2rank_cap1:
  none
-/
#guard_msgs in #print_trust_assumptions witness_2rank_cap1

/--
info: Trust assumptions used by witness_3rank_cap1:
  none
-/
#guard_msgs in #print_trust_assumptions witness_3rank_cap1

/--
info: Trust assumptions used by witness_2rank_cap1_twoFlag_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions witness_2rank_cap1_twoFlag_not_drf

/--
info: Trust assumptions used by witness_3rank_cap1_twoFlag_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions witness_3rank_cap1_twoFlag_not_drf

/--
info: Trust assumptions used by witness_2rank_cap1_ctaSharedPlain_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions witness_2rank_cap1_ctaSharedPlain_not_drf

end VeriTile.Bench.TileScaleDeepEPV1Combine.ParametricS4
