import bench.tilelang.moe.all_to_all_single_2d.Proofs
import VeriTile.Equiv.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Universal S4 + S7 correctness proof package, closed-form step bound,
deterministic output characterization, and wait-removed / scope negative controls
for TileScale `all_to_all_single_2d` (K-M.15, `#194`).

Imports the verbatim `tilescale { ... }` quotations, AST-checked §5.5 primitive
lowerings, hand-written S4 transcription (`launch`, `noWaitLaunch`, `gpuScopeLaunch`),
and base proof bundle from `bench.tilelang.moe.all_to_all_single_2d` (`#193`)
without modifying `#193`'s files.

Public theorems (zero `open private`, zero staging imports, zero `CountingEdge`s,
`#print_trust_assumptions: none`):
1. `run_length_le_budget` & `run_length_le_closed`: for arbitrary `p : Params`,
   `cfg : SyncConfig`, `w : CellWrites`, and `init : DistState`, every finite S4
   run of `launchCfg p cfg w` has length `≤ totalBudget p ((launchCfg p cfg w).initial init)`
   and, under `p.FitsCapacity`, `≤ p.W * p.W * (8 * p.M * p.H + 10)`.
2. `tilescale_all_to_all_single_2d_correct`: universal S4 + S7 correctness bundle
   for `launch p w` (`Safe`, `SoundLaunch`, `DRF`, fault freedom,
   `CanCompleteFromEveryPrefix`, `Completes`, `ImplementsAll` against signed S7
   `AllToAllV p.slottedLayout` and `AllToAllV p.compactLayout`, and the closed-form
   step bound).
3. `launch_output_unique` & `launch_complete_cell_eq`: every completed run of
   `launch p w` from `init` (`FreshFlags p.W init`) produces the exact same physical
   `MemCell` at every address (hence identical `"output"` and `"recv_buf"` S7 tensors).
4. `wait_removed_fails_all`: required acceptance negative example proving that
   removing `T.wait_eq(sync_flags[pid], 1, ...)` (`noWaitLaunch negParams w`) preserves
   `SoundLaunch` yet yields a completed two-rank run with `DataRace`, stale output
   `0 ≠ 17`, `¬ AllToAllV`, `¬ DRF`, `¬ Safe`, `¬ ImplementsAll` (against both `Post`
   and standalone S7 `AllToAllV`), and `¬ DistEquiv` against `launch`.
5. `gpu_scope_fails_drf_and_implementsAll`: weakening `scope="sys"` to `scope="gpu"`
   (`gpuScopeLaunch negParams w`) preserves `SoundLaunch` yet breaks `DRF`, `Safe`,
   and `ImplementsAll` on a completed two-rank run.

### Honest scope, assumptions, and boundaries
- **TileScale pin `71e71457` only (evidence only):** targets authored
  `all_to_all_single_2d_tilescale.py` at TileScale pin `71e71457` (no upstream
  source; does not run at DeepEP v1 pin `9ba8a605`, and is not covered by
  `deepep_v1_calls_read_by_main_rows`).
- **Hand-written transcription (`#1606` admitted via #2375, no lowering to a launch):** `launchCfg` is a hand-written
  S4 transcription reviewed against `all_to_all_single_2d_tilescale.py`; AST and
  §5.5 lowering ties are proved in `bench.tilelang.moe.all_to_all_single_2d.Kernels`.
- **Single-node peer-visible memory (E-TS1, A8):** `reach := .global`; cross-GPU
  system-scope atomics require platform support A8.
- **CTA-level abstraction (A5(a)) & `NUM_SM = W`:** one CTA per `(s, d)` route;
  intra-CTA thread interleavings around `T.sync_threads()` and `NUM_SM < W` loops
  are not modeled.
- **Single-call scope & dtype-erased BF16 copy:** starts from `FreshFlags`; no
  floating-point arithmetic beyond exact BF16 cell copy. -/

namespace VeriTile.Bench.TileScaleAllToAllSingle2DProof
open VeriTile.Dist VeriTile.Dist.Protocol VeriTile.Equiv
open VeriTile.Triton (MemCell RegionName)
open VeriTile.Bench.TileScaleAllToAllSingle2D

/-! ## 1. Lightweight cursor invariant and closed-form step bound -/

/-- Value-erased cursor phase of sender CTA `sendAgent p s d` in `launchCfg p cfg w`. -/
inductive SendStepPhase (p : Params) (cfg : SyncConfig) (s d : Fin p.W) :
    Option (Cursor PC) → Prop where
  | readyLoad (k : Nat) (hk : k < p.count s d * p.H) :
      SendStepPhase p cfg s d (some (.ready (.sendLoad s.val d.val k)))
  | waitLoad (k : Nat) (hk : k < p.count s d * p.H) :
      SendStepPhase p cfg s d (some (.waiting
        ⟨sendAgent p s d, .access .load (p.sendCell s d k) .plain, .noValue⟩ []
        fun vs => match vs with | [some v] => .sendStore s.val d.val k v | _ => .done))
  | readyStore (k : Nat) (hk : k < p.count s d * p.H) (val : MemCell) :
      SendStepPhase p cfg s d (some (.ready (.sendStore s.val d.val k val)))
  | waitStore (k : Nat) (hk : k < p.count s d * p.H) (val : MemCell) :
      SendStepPhase p cfg s d (some (.waiting
        ⟨sendAgent p s d, .access .store (p.recvCell s d k) .plain, .store val⟩ []
        fun _ => if k + 1 < p.count s d * p.H then .sendLoad s.val d.val (k + 1) else .sendRelease s.val d.val))
  | readyRel :
      SendStepPhase p cfg s d (some (.ready (.sendRelease s.val d.val)))
  | waitRel :
      SendStepPhase p cfg s d (some (.waiting
        ⟨sendAgent p s d, .access .store (syncFlagAddr d s) (.atomic cfg.flagScope .release),
         .store (.of .nat 1)⟩ []
        fun _ => .done))
  | readyDone :
      SendStepPhase p cfg s d (some (.ready .done))
  | finished :
      SendStepPhase p cfg s d none

/-- Value-erased cursor phase of receiver CTA `recvAgent p d s` in `launchCfg p cfg w`. -/
inductive RecvStepPhase (p : Params) (cfg : SyncConfig) (d s : Fin p.W) :
    Option (Cursor PC) → Prop where
  | readyWaitSync :
      RecvStepPhase p cfg d s (some (.ready (.recvWaitSync d.val s.val)))
  | waitSync :
      RecvStepPhase p cfg d s (some (.waiting
        ⟨recvAgent p d s, .wait (.word (syncFlagAddr d s)) .eq 1 (.atomic cfg.flagScope .acquire),
         .noValue⟩ []
        fun _ => if 0 < p.count s d * p.H then .recvLoad d.val s.val 0 else .recvReleaseDone d.val s.val))
  | readyLoad (k : Nat) (hk : k < p.count s d * p.H) :
      RecvStepPhase p cfg d s (some (.ready (.recvLoad d.val s.val k)))
  | waitLoad (k : Nat) (hk : k < p.count s d * p.H) :
      RecvStepPhase p cfg d s (some (.waiting
        ⟨recvAgent p d s, .access .load (p.recvCell s d k) .plain, .noValue⟩ []
        fun vs => match vs with | [some v] => .recvStore d.val s.val k v | _ => .done))
  | readyStore (k : Nat) (hk : k < p.count s d * p.H) (val : MemCell) :
      RecvStepPhase p cfg d s (some (.ready (.recvStore d.val s.val k val)))
  | waitStore (k : Nat) (hk : k < p.count s d * p.H) (val : MemCell) :
      RecvStepPhase p cfg d s (some (.waiting
        ⟨recvAgent p d s, .access .store (p.outCell d s k) .plain, .store val⟩ []
        fun _ => if k + 1 < p.count s d * p.H then .recvLoad d.val s.val (k + 1) else .recvReleaseDone d.val s.val))
  | readyRelDone :
      RecvStepPhase p cfg d s (some (.ready (.recvReleaseDone d.val s.val)))
  | waitRelDone :
      RecvStepPhase p cfg d s (some (.waiting
        ⟨recvAgent p d s, .access .store (doneFlagAddr s d) (.atomic cfg.flagScope .release),
         .store (.of .nat 1)⟩ []
        fun _ => .recvWaitDone d.val s.val))
  | readyWaitDone :
      RecvStepPhase p cfg d s (some (.ready (.recvWaitDone d.val s.val)))
  | waitDone :
      RecvStepPhase p cfg d s (some (.waiting
        ⟨recvAgent p d s, .wait (.word (doneFlagAddr d s)) .eq 1 (.atomic cfg.flagScope .acquire),
         .noValue⟩ []
        fun _ => .done))
  | readyDone :
      RecvStepPhase p cfg d s (some (.ready .done))
  | finished :
      RecvStepPhase p cfg d s none

/-- Minimal cursor-only invariant establishing strict step-budget decrease for any `cfg`. -/
private structure StepInv (p : Params) (cfg : SyncConfig) (c : Config PC) : Prop where
  pending_empty : c.pending = []
  send_pc : ∀ s d : Fin p.W, SendStepPhase p cfg s d (c.pc (sendAgent p s d))
  recv_pc : ∀ d s : Fin p.W, RecvStepPhase p cfg d s (c.pc (recvAgent p d s))
  other_none : ∀ a, (∀ s d : Fin p.W, a ≠ sendAgent p s d) →
    (∀ d s : Fin p.W, a ≠ recvAgent p d s) → c.pc a = none

private theorem StepInv.init {p : Params} {cfg : SyncConfig} {w : CellWrites} (init : DistState) :
    StepInv p cfg ((launchCfg p cfg w).initial init) where
  pending_empty := rfl
  send_pc s d := by
    simp only [Launch.initial, launchCfg, startPC, sendAgent, s.isLt, d.isLt, dite_true]
    split
    · rename_i hpos; exact .readyLoad 0 hpos
    · exact .readyRel
  recv_pc d s := by
    have hge : ¬ p.W + s.val < p.W := by omega
    have hlt2 : p.W + s.val < 2 * p.W := by omega
    have hsub : p.W + s.val - p.W = s.val := by omega
    simp only [Launch.initial, launchCfg, startPC, recvAgent, d.isLt, hge, hlt2, hsub,
      dite_true, dite_false]
    cases cfg.dropSyncWait
    · simp only [Bool.false_eq_true, ↓reduceIte]; exact .readyWaitSync
    · simp only [↓reduceIte]
      split
      · rename_i hpos; exact .readyLoad 0 hpos
      · exact .readyRelDone
  other_none a hs hr := by
    simp only [Launch.initial, launchCfg, startPC]
    cases a with
    | cta c =>
      rcases c with ⟨r, pid⟩
      cases pid with
      | nil => rfl
      | cons x xs =>
        cases xs with
        | cons _ _ => rfl
        | nil =>
          by_cases hr' : r < p.W
          · by_cases hx : x < p.W
            · exact (hs ⟨r, hr'⟩ ⟨x, hx⟩ rfl).elim
            · by_cases hx2 : x < 2 * p.W
              · have hsub : p.W + (x - p.W) = x := by omega
                exact (hr ⟨r, hr'⟩ ⟨x - p.W, by omega⟩ (by simp [recvAgent, hsub])).elim
              · simp [hr', hx, hx2]
          · simp [hr']
    | _ => rfl

private theorem StepInv.agent_cases {p : Params} {cfg : SyncConfig} {c : Config PC}
    (inv : StepInv p cfg c) {a : Agent} {cur : Cursor PC} (hpc : c.pc a = some cur) :
    (∃ s d : Fin p.W, a = sendAgent p s d) ∨ (∃ d s : Fin p.W, a = recvAgent p d s) := by
  by_contra hneither
  push Not at hneither
  have hnone := inv.other_none a hneither.1 hneither.2
  rw [hnone] at hpc
  cases hpc

private theorem sum_update_lt' {W : Nat} (f g : Fin W → Fin W → Nat) (a b : Fin W)
    (hother : ∀ i j, (i ≠ a ∨ j ≠ b) → g i j = f i j) (hlt : g a b < f a b) :
    (Finset.univ.sum fun i => Finset.univ.sum fun j => g i j) <
    (Finset.univ.sum fun i => Finset.univ.sum fun j => f i j) := by
  apply Finset.sum_lt_sum
  · intro i _
    apply Finset.sum_le_sum
    intro j _
    by_cases h : i = a ∧ j = b
    · rcases h with ⟨rfl, rfl⟩; exact Nat.le_of_lt hlt
    · have ho : i ≠ a ∨ j ≠ b := by tauto
      rw [hother i j ho]
  · refine ⟨a, Finset.mem_univ a, ?_⟩
    apply Finset.sum_lt_sum
    · intro j _
      by_cases hj : j = b
      · subst hj; exact Nat.le_of_lt hlt
      · rw [hother a j (Or.inr hj)]
    · exact ⟨b, Finset.mem_univ b, hlt⟩

private theorem totalBudget_update_send_lt {p : Params} {c u : Config PC} {s d : Fin p.W}
    {v : Option (Cursor PC)}
    (hu : u.pc = Function.update c.pc (sendAgent p s d) v)
    (hlt : sendBudget p s d v < sendBudget p s d (c.pc (sendAgent p s d))) :
    totalBudget p u < totalBudget p c := by
  unfold totalBudget
  rw [hu]
  have hsumRecv : (Finset.univ.sum fun d' : Fin p.W => Finset.univ.sum fun s' : Fin p.W =>
      recvBudget p d' s' ((Function.update c.pc (sendAgent p s d) v) (recvAgent p d' s'))) =
      (Finset.univ.sum fun d' : Fin p.W => Finset.univ.sum fun s' : Fin p.W =>
      recvBudget p d' s' (c.pc (recvAgent p d' s'))) := by
    apply Finset.sum_congr rfl; intro d' _; apply Finset.sum_congr rfl; intro s' _
    rw [Function.update_of_ne (sendAgent_ne_recvAgent p s d d' s').symm]
  rw [hsumRecv]
  apply Nat.add_lt_add_right
  apply sum_update_lt' _ _ s d
  · intro s' d' hne
    have hne' : sendAgent p s' d' ≠ sendAgent p s d := fun heq => by
      obtain ⟨rfl, rfl⟩ := sendAgent_inj heq; tauto
    rw [Function.update_of_ne hne']
  · simp only [Function.update_self]; exact hlt

private theorem totalBudget_update_recv_lt {p : Params} {c u : Config PC} {d s : Fin p.W}
    {v : Option (Cursor PC)}
    (hu : u.pc = Function.update c.pc (recvAgent p d s) v)
    (hlt : recvBudget p d s v < recvBudget p d s (c.pc (recvAgent p d s))) :
    totalBudget p u < totalBudget p c := by
  unfold totalBudget
  rw [hu]
  have hsumSend : (Finset.univ.sum fun s' : Fin p.W => Finset.univ.sum fun d' : Fin p.W =>
      sendBudget p s' d' ((Function.update c.pc (recvAgent p d s) v) (sendAgent p s' d'))) =
      (Finset.univ.sum fun s' : Fin p.W => Finset.univ.sum fun d' : Fin p.W =>
      sendBudget p s' d' (c.pc (sendAgent p s' d'))) := by
    apply Finset.sum_congr rfl; intro s' _; apply Finset.sum_congr rfl; intro d' _
    rw [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)]
  rw [hsumSend]
  apply Nat.add_lt_add_left
  apply sum_update_lt' _ _ d s
  · intro d' s' hne
    have hne' : recvAgent p d' s' ≠ recvAgent p d s := fun heq => by
      obtain ⟨rfl, rfl⟩ := recvAgent_inj heq; tauto
    rw [Function.update_of_ne hne']
  · simp only [Function.update_self]; exact hlt

private theorem StepInv.update_send {p : Params} {cfg : SyncConfig} {c u : Config PC}
    (s d : Fin p.W) {v : Option (Cursor PC)}
    (inv : StepInv p cfg c) (hpend : u.pending = [])
    (hu : u.pc = Function.update c.pc (sendAgent p s d) v)
    (hph' : SendStepPhase p cfg s d v) :
    StepInv p cfg u where
  pending_empty := hpend
  send_pc s' d' := by
    rw [hu]
    by_cases h : s' = s ∧ d' = d
    · rcases h with ⟨rfl, rfl⟩; simp only [Function.update_self]; exact hph'
    · have hne : sendAgent p s' d' ≠ sendAgent p s d := fun heq => h (sendAgent_inj heq)
      simp only [Function.update_of_ne hne]; exact inv.send_pc s' d'
  recv_pc d' s' := by
    rw [hu, Function.update_of_ne (sendAgent_ne_recvAgent p s d d' s').symm]
    exact inv.recv_pc d' s'
  other_none b hs hr := by
    rw [hu, Function.update_of_ne (hs s d)]; exact inv.other_none b hs hr

private theorem StepInv.update_recv {p : Params} {cfg : SyncConfig} {c u : Config PC}
    (d s : Fin p.W) {v : Option (Cursor PC)}
    (inv : StepInv p cfg c) (hpend : u.pending = [])
    (hu : u.pc = Function.update c.pc (recvAgent p d s) v)
    (hph' : RecvStepPhase p cfg d s v) :
    StepInv p cfg u where
  pending_empty := hpend
  send_pc s' d' := by
    rw [hu, Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)]
    exact inv.send_pc s' d'
  recv_pc d' s' := by
    rw [hu]
    by_cases h : d' = d ∧ s' = s
    · rcases h with ⟨rfl, rfl⟩; simp only [Function.update_self]; exact hph'
    · have hne : recvAgent p d' s' ≠ recvAgent p d s := fun heq => h (recvAgent_inj heq)
      simp only [Function.update_of_ne hne]; exact inv.recv_pc d' s'
  other_none b hs hr := by
    rw [hu, Function.update_of_ne (hr d s)]; exact inv.other_none b hs hr

private theorem StepInv.step {p : Params} {cfg : SyncConfig} {w : CellWrites}
    {c u : Config PC} {ch : Choice}
    (inv : StepInv p cfg c) (mv : VeriTile.Dist.step (launchCfg p cfg w) c ch u) :
    StepInv p cfg u ∧ totalBudget p u < totalBudget p c := by
  cases mv with
  | @deliver _ _ _ _ _ outstanding =>
    rw [inv.pending_empty] at outstanding; simp at outstanding
  | @segment a pc seg mem atPC segEq _ _ _ =>
    rcases inv.agent_cases atPC with ⟨s, d, rfl⟩ | ⟨d, s, rfl⟩
    · have hph := inv.send_pc s d; rw [atPC] at hph
      have hpend := inv.pending_empty
      cases hph with
      | readyLoad k hk =>
        have hcur : (stepNext p cfg (sendAgent p s d) (.sendLoad s.val d.val k)).cursor =
            some (.waiting ⟨sendAgent p s d, .access .load (p.sendCell s d k) .plain, .noValue⟩ []
              fun vs => match vs with | [some v] => .sendStore s.val d.val k v | _ => .done) := by
          simp [stepNext, s.isLt, d.isLt, hk, Next.cursor]; rfl
        have hbdg : sendBudget p s d (stepNext p cfg (sendAgent p s d) (.sendLoad s.val d.val k)).cursor <
            sendBudget p s d (c.pc (sendAgent p s d)) := by
          rw [hcur, atPC]; simp [sendBudget, Params.sendCell, sendAddr]
        exact ⟨inv.update_send s d hpend (by simp [launchCfg, hcur]) (.waitLoad k hk),
          totalBudget_update_send_lt (by simp [launchCfg]) hbdg⟩
      | readyStore k hk val =>
        have hcur : (stepNext p cfg (sendAgent p s d) (.sendStore s.val d.val k val)).cursor =
            some (.waiting ⟨sendAgent p s d, .access .store (p.recvCell s d k) .plain, .store val⟩ []
              fun _ => if k + 1 < p.count s d * p.H then .sendLoad s.val d.val (k + 1) else .sendRelease s.val d.val) := by
          simp [stepNext, s.isLt, d.isLt, Next.cursor]
        have hbdg : sendBudget p s d (stepNext p cfg (sendAgent p s d) (.sendStore s.val d.val k val)).cursor <
            sendBudget p s d (c.pc (sendAgent p s d)) := by
          rw [hcur, atPC]; simp [sendBudget, Params.recvCell, recvAddr]
        exact ⟨inv.update_send s d hpend (by simp [launchCfg, hcur]) (.waitStore k hk val),
          totalBudget_update_send_lt (by simp [launchCfg]) hbdg⟩
      | readyRel =>
        have hcur : (stepNext p cfg (sendAgent p s d) (.sendRelease s.val d.val)).cursor =
            some (.waiting ⟨sendAgent p s d, .access .store (syncFlagAddr d s) (.atomic cfg.flagScope .release),
              .store (.of .nat 1)⟩ [] fun _ => .done) := by
          simp [stepNext, s.isLt, d.isLt, Next.cursor]
        have hbdg : sendBudget p s d (stepNext p cfg (sendAgent p s d) (.sendRelease s.val d.val)).cursor <
            sendBudget p s d (c.pc (sendAgent p s d)) := by
          rw [hcur, atPC]; simp [sendBudget]
        exact ⟨inv.update_send s d hpend (by simp [launchCfg, hcur]) .waitRel,
          totalBudget_update_send_lt (by simp [launchCfg]) hbdg⟩
      | readyDone =>
        have hcur : (stepNext p cfg (sendAgent p s d) .done).cursor = none := rfl
        have hbdg : sendBudget p s d (stepNext p cfg (sendAgent p s d) .done).cursor <
            sendBudget p s d (c.pc (sendAgent p s d)) := by
          rw [hcur, atPC]; simp [sendBudget]
        exact ⟨inv.update_send s d hpend (by simp [launchCfg, hcur]) .finished,
          totalBudget_update_send_lt (by simp [launchCfg]) hbdg⟩
    · have hph := inv.recv_pc d s; rw [atPC] at hph
      have hpend := inv.pending_empty
      cases hph with
      | readyWaitSync =>
        have hcur : (stepNext p cfg (recvAgent p d s) (.recvWaitSync d.val s.val)).cursor =
            some (.waiting ⟨recvAgent p d s, .wait (.word (syncFlagAddr d s)) .eq 1 (.atomic cfg.flagScope .acquire),
              .noValue⟩ [] fun _ => if 0 < p.count s d * p.H then .recvLoad d.val s.val 0 else .recvReleaseDone d.val s.val) := by
          simp [stepNext, d.isLt, s.isLt, Next.cursor]
        have hbdg : recvBudget p d s (stepNext p cfg (recvAgent p d s) (.recvWaitSync d.val s.val)).cursor <
            recvBudget p d s (c.pc (recvAgent p d s)) := by
          rw [hcur, atPC]; simp [recvBudget, syncFlagAddr]
        exact ⟨inv.update_recv d s hpend (by simp [launchCfg, hcur]) .waitSync,
          totalBudget_update_recv_lt (by simp [launchCfg]) hbdg⟩
      | readyLoad k hk =>
        have hcur : (stepNext p cfg (recvAgent p d s) (.recvLoad d.val s.val k)).cursor =
            some (.waiting ⟨recvAgent p d s, .access .load (p.recvCell s d k) .plain, .noValue⟩ []
              fun vs => match vs with | [some v] => .recvStore d.val s.val k v | _ => .done) := by
          simp [stepNext, d.isLt, s.isLt, Next.cursor]; rfl
        have hbdg : recvBudget p d s (stepNext p cfg (recvAgent p d s) (.recvLoad d.val s.val k)).cursor <
            recvBudget p d s (c.pc (recvAgent p d s)) := by
          rw [hcur, atPC]; simp [recvBudget, Params.recvCell, recvAddr]
        exact ⟨inv.update_recv d s hpend (by simp [launchCfg, hcur]) (.waitLoad k hk),
          totalBudget_update_recv_lt (by simp [launchCfg]) hbdg⟩
      | readyStore k hk val =>
        have hcur : (stepNext p cfg (recvAgent p d s) (.recvStore d.val s.val k val)).cursor =
            some (.waiting ⟨recvAgent p d s, .access .store (p.outCell d s k) .plain, .store val⟩ []
              fun _ => if k + 1 < p.count s d * p.H then .recvLoad d.val s.val (k + 1) else .recvReleaseDone d.val s.val) := by
          simp [stepNext, d.isLt, s.isLt, Next.cursor]
        have hbdg : recvBudget p d s (stepNext p cfg (recvAgent p d s) (.recvStore d.val s.val k val)).cursor <
            recvBudget p d s (c.pc (recvAgent p d s)) := by
          rw [hcur, atPC]; simp [recvBudget, Params.outCell, outAddr]
        exact ⟨inv.update_recv d s hpend (by simp [launchCfg, hcur]) (.waitStore k hk val),
          totalBudget_update_recv_lt (by simp [launchCfg]) hbdg⟩
      | readyRelDone =>
        have hcur : (stepNext p cfg (recvAgent p d s) (.recvReleaseDone d.val s.val)).cursor =
            some (.waiting ⟨recvAgent p d s, .access .store (doneFlagAddr s d) (.atomic cfg.flagScope .release),
              .store (.of .nat 1)⟩ [] fun _ => .recvWaitDone d.val s.val) := by
          simp [stepNext, d.isLt, s.isLt, Next.cursor]
        have hbdg : recvBudget p d s (stepNext p cfg (recvAgent p d s) (.recvReleaseDone d.val s.val)).cursor <
            recvBudget p d s (c.pc (recvAgent p d s)) := by
          rw [hcur, atPC]; simp [recvBudget]
        exact ⟨inv.update_recv d s hpend (by simp [launchCfg, hcur]) .waitRelDone,
          totalBudget_update_recv_lt (by simp [launchCfg]) hbdg⟩
      | readyWaitDone =>
        have hcur : (stepNext p cfg (recvAgent p d s) (.recvWaitDone d.val s.val)).cursor =
            some (.waiting ⟨recvAgent p d s, .wait (.word (doneFlagAddr d s)) .eq 1 (.atomic cfg.flagScope .acquire),
              .noValue⟩ [] fun _ => .done) := by
          simp [stepNext, d.isLt, s.isLt, Next.cursor]
        have hbdg : recvBudget p d s (stepNext p cfg (recvAgent p d s) (.recvWaitDone d.val s.val)).cursor <
            recvBudget p d s (c.pc (recvAgent p d s)) := by
          rw [hcur, atPC]; simp [recvBudget, doneFlagAddr]
        exact ⟨inv.update_recv d s hpend (by simp [launchCfg, hcur]) .waitDone,
          totalBudget_update_recv_lt (by simp [launchCfg]) hbdg⟩
      | readyDone =>
        have hcur : (stepNext p cfg (recvAgent p d s) .done).cursor = none := rfl
        have hbdg : recvBudget p d s (stepNext p cfg (recvAgent p d s) .done).cursor <
            recvBudget p d s (c.pc (recvAgent p d s)) := by
          rw [hcur, atPC]; simp [recvBudget]
        exact ⟨inv.update_recv d s hpend (by simp [launchCfg, hcur]) .finished,
          totalBudget_update_recv_lt (by simp [launchCfg]) hbdg⟩
  | @fire a h t k mFinal values atPC _ events =>
    rcases inv.agent_cases atPC with ⟨s, d, rfl⟩ | ⟨d, s, rfl⟩
    · have hph := inv.send_pc s d; rw [atPC] at hph
      have hpend := inv.pending_empty
      cases hph with
      | waitLoad idx hidx =>
        cases events with
        | @cons _ _ _ _ _ _ _ _ _ _ _ fire rest =>
          cases rest with
          | nil =>
            cases fire with
            | load =>
              have hbdg : sendBudget p s d (some (.ready (.sendStore s.val d.val idx (c.mem.cell (p.sendCell s d idx))))) <
                  sendBudget p s d (c.pc (sendAgent p s d)) := by
                rw [atPC]; simp [sendBudget, Params.sendCell, sendAddr]
              exact ⟨inv.update_send s d hpend rfl (.readyStore idx hidx (c.mem.cell (p.sendCell s d idx))),
                totalBudget_update_send_lt rfl hbdg⟩
      | waitStore idx hidx val =>
        cases events with
        | @cons _ _ _ _ _ _ _ _ _ _ _ fire rest =>
          cases rest with
          | nil =>
            cases fire with
            | store =>
              by_cases hnext : idx + 1 < p.count s d * p.H
              · have hbdg : sendBudget p s d (some (.ready (.sendLoad s.val d.val (idx + 1)))) <
                    sendBudget p s d (c.pc (sendAgent p s d)) := by
                  rw [atPC]; simp [sendBudget, Params.recvCell, recvAddr]; omega
                exact ⟨inv.update_send s d hpend (by simp [hnext]) (.readyLoad (idx + 1) hnext),
                  totalBudget_update_send_lt (by simp [hnext]) hbdg⟩
              · have hbdg : sendBudget p s d (some (.ready (.sendRelease s.val d.val))) <
                    sendBudget p s d (c.pc (sendAgent p s d)) := by
                  rw [atPC]; simp [sendBudget, Params.recvCell, recvAddr]; omega
                exact ⟨inv.update_send s d hpend (by simp [hnext]) .readyRel,
                  totalBudget_update_send_lt (by simp [hnext]) hbdg⟩
      | waitRel =>
        cases events with
        | @cons _ _ _ _ _ _ _ _ _ _ _ fire rest =>
          cases rest with
          | nil =>
            cases fire with
            | store =>
              have hbdg : sendBudget p s d (some (.ready .done)) <
                  sendBudget p s d (c.pc (sendAgent p s d)) := by
                rw [atPC]; simp [sendBudget]
              exact ⟨inv.update_send s d hpend rfl .readyDone,
                totalBudget_update_send_lt rfl hbdg⟩
    · have hph := inv.recv_pc d s; rw [atPC] at hph
      have hpend := inv.pending_empty
      cases hph with
      | waitSync =>
        cases events with
        | @cons _ _ _ _ _ _ _ _ _ _ _ fire rest =>
          cases rest with
          | nil =>
            cases fire with
            | wait =>
              by_cases hpos : 0 < p.count s d * p.H
              · have hbdg : recvBudget p d s (some (.ready (.recvLoad d.val s.val 0))) <
                    recvBudget p d s (c.pc (recvAgent p d s)) := by
                  rw [atPC]; simp [recvBudget, syncFlagAddr]
                exact ⟨inv.update_recv d s hpend (by simp [hpos]) (.readyLoad 0 hpos),
                  totalBudget_update_recv_lt (by simp [hpos]) hbdg⟩
              · have hbdg : recvBudget p d s (some (.ready (.recvReleaseDone d.val s.val))) <
                    recvBudget p d s (c.pc (recvAgent p d s)) := by
                  rw [atPC]; simp [recvBudget, syncFlagAddr]
                exact ⟨inv.update_recv d s hpend (by simp [hpos]) .readyRelDone,
                  totalBudget_update_recv_lt (by simp [hpos]) hbdg⟩
      | waitLoad idx hidx =>
        cases events with
        | @cons _ _ _ _ _ _ _ _ _ _ _ fire rest =>
          cases rest with
          | nil =>
            cases fire with
            | load =>
              have hbdg : recvBudget p d s (some (.ready (.recvStore d.val s.val idx (c.mem.cell (p.recvCell s d idx))))) <
                  recvBudget p d s (c.pc (recvAgent p d s)) := by
                rw [atPC]; simp [recvBudget, Params.recvCell, recvAddr]
              exact ⟨inv.update_recv d s hpend rfl (.readyStore idx hidx (c.mem.cell (p.recvCell s d idx))),
                totalBudget_update_recv_lt rfl hbdg⟩
      | waitStore idx hidx val =>
        cases events with
        | @cons _ _ _ _ _ _ _ _ _ _ _ fire rest =>
          cases rest with
          | nil =>
            cases fire with
            | store =>
              by_cases hnext : idx + 1 < p.count s d * p.H
              · have hbdg : recvBudget p d s (some (.ready (.recvLoad d.val s.val (idx + 1)))) <
                    recvBudget p d s (c.pc (recvAgent p d s)) := by
                  rw [atPC]; simp [recvBudget, Params.outCell, outAddr]; omega
                exact ⟨inv.update_recv d s hpend (by simp [hnext]) (.readyLoad (idx + 1) hnext),
                  totalBudget_update_recv_lt (by simp [hnext]) hbdg⟩
              · have hbdg : recvBudget p d s (some (.ready (.recvReleaseDone d.val s.val))) <
                    recvBudget p d s (c.pc (recvAgent p d s)) := by
                  rw [atPC]; simp [recvBudget, Params.outCell, outAddr]; omega
                exact ⟨inv.update_recv d s hpend (by simp [hnext]) .readyRelDone,
                  totalBudget_update_recv_lt (by simp [hnext]) hbdg⟩
      | waitRelDone =>
        cases events with
        | @cons _ _ _ _ _ _ _ _ _ _ _ fire rest =>
          cases rest with
          | nil =>
            cases fire with
            | store =>
              have hbdg : recvBudget p d s (some (.ready (.recvWaitDone d.val s.val))) <
                  recvBudget p d s (c.pc (recvAgent p d s)) := by
                rw [atPC]; simp [recvBudget]
              exact ⟨inv.update_recv d s hpend rfl .readyWaitDone,
                totalBudget_update_recv_lt rfl hbdg⟩
      | waitDone =>
        cases events with
        | @cons _ _ _ _ _ _ _ _ _ _ _ fire rest =>
          cases rest with
          | nil =>
            cases fire with
            | wait =>
              have hbdg : recvBudget p d s (some (.ready .done)) <
                  recvBudget p d s (c.pc (recvAgent p d s)) := by
                rw [atPC]; simp [recvBudget, doneFlagAddr]
              exact ⟨inv.update_recv d s hpend rfl .readyDone,
                totalBudget_update_recv_lt rfl hbdg⟩

/-- Exact initial-budget step bound for every finite S4 run of `launchCfg p cfg w`. -/
theorem run_length_le_budget (p : Params) (cfg : SyncConfig) (w : CellWrites)
    (init : DistState) {cs f}
    (run : Run (launchCfg p cfg w) ((launchCfg p cfg w).initial init) cs f) :
    cs.length ≤ totalBudget p ((launchCfg p cfg w).initial init) :=
  Run.length_le_of_decreasing (fun s n => StepInv p cfg s ∧ totalBudget p s = n)
    (fun {s n c t} hI hst => by
      obtain ⟨hinv', hlt⟩ := StepInv.step hI.1 hst
      exact ⟨totalBudget p t, hI.2 ▸ hlt, hinv', rfl⟩)
    run ⟨StepInv.init init, rfl⟩

/-- Closed-form polynomial upper bound on `totalBudget` at the initial configuration. -/
theorem totalBudget_initial_le (p : Params) (cap : p.FitsCapacity)
    (cfg : SyncConfig) (w : CellWrites) (init : DistState) :
    totalBudget p ((launchCfg p cfg w).initial init) ≤ p.W * p.W * (8 * p.M * p.H + 10) := by
  have hSend : ∀ s d : Fin p.W,
      sendBudget p s d (((launchCfg p cfg w).initial init).pc (sendAgent p s d)) ≤
        4 * p.M * p.H + 3 := by
    intro s d
    have hcm : 4 * (p.count s d * p.H) ≤ 4 * p.M * p.H := by
      rw [Nat.mul_assoc]; exact Nat.mul_le_mul_left 4 (Nat.mul_le_mul_right p.H (cap s d))
    simp only [Launch.initial, launchCfg, startPC, sendAgent, s.isLt, d.isLt, dite_true]
    split <;> simp only [Option.map_some, sendBudget, Nat.sub_zero] <;> omega
  have hRecv : ∀ d s : Fin p.W,
      recvBudget p d s (((launchCfg p cfg w).initial init).pc (recvAgent p d s)) ≤
        4 * p.M * p.H + 7 := by
    intro d s
    have hcm : 4 * (p.count s d * p.H) ≤ 4 * p.M * p.H := by
      rw [Nat.mul_assoc]; exact Nat.mul_le_mul_left 4 (Nat.mul_le_mul_right p.H (cap s d))
    have hge : ¬ p.W + s.val < p.W := by omega
    have hlt2 : p.W + s.val < 2 * p.W := by omega
    have hsub : p.W + s.val - p.W = s.val := by omega
    simp only [Launch.initial, launchCfg, startPC, recvAgent, d.isLt, hge, hlt2, hsub,
      dite_true, dite_false]
    cases cfg.dropSyncWait
    · simp only [Bool.false_eq_true, ↓reduceIte, Option.map_some, recvBudget]; omega
    · simp only [↓reduceIte]
      split <;> simp only [Option.map_some, recvBudget, Nat.sub_zero] <;> omega
  have hSumS : (Finset.univ.sum fun s : Fin p.W => Finset.univ.sum fun d : Fin p.W =>
      sendBudget p s d (((launchCfg p cfg w).initial init).pc (sendAgent p s d))) ≤
      p.W * p.W * (4 * p.M * p.H + 3) := by
    calc (Finset.univ.sum fun s : Fin p.W => Finset.univ.sum fun d : Fin p.W =>
          sendBudget p s d (((launchCfg p cfg w).initial init).pc (sendAgent p s d)))
        ≤ Finset.univ.sum fun _ : Fin p.W => Finset.univ.sum fun _ : Fin p.W =>
          4 * p.M * p.H + 3 :=
          Finset.sum_le_sum fun s _ => Finset.sum_le_sum fun d _ => hSend s d
      _ = p.W * (p.W * (4 * p.M * p.H + 3)) := by simp
      _ = p.W * p.W * (4 * p.M * p.H + 3) := by ring
  have hSumR : (Finset.univ.sum fun d : Fin p.W => Finset.univ.sum fun s : Fin p.W =>
      recvBudget p d s (((launchCfg p cfg w).initial init).pc (recvAgent p d s))) ≤
      p.W * p.W * (4 * p.M * p.H + 7) := by
    calc (Finset.univ.sum fun d : Fin p.W => Finset.univ.sum fun s : Fin p.W =>
          recvBudget p d s (((launchCfg p cfg w).initial init).pc (recvAgent p d s)))
        ≤ Finset.univ.sum fun _ : Fin p.W => Finset.univ.sum fun _ : Fin p.W =>
          4 * p.M * p.H + 7 :=
          Finset.sum_le_sum fun d _ => Finset.sum_le_sum fun s _ => hRecv d s
      _ = p.W * (p.W * (4 * p.M * p.H + 7)) := by simp
      _ = p.W * p.W * (4 * p.M * p.H + 7) := by ring
  unfold totalBudget
  calc _ ≤ p.W * p.W * (4 * p.M * p.H + 3) + p.W * p.W * (4 * p.M * p.H + 7) :=
        Nat.add_le_add hSumS hSumR
    _ = p.W * p.W * (8 * p.M * p.H + 10) := by ring

/-- Closed-form polynomial step bound for every finite S4 run of `launchCfg p cfg w`. -/
theorem run_length_le_closed (p : Params) (cap : p.FitsCapacity) (cfg : SyncConfig)
    (w : CellWrites) (init : DistState) {cs f}
    (run : Run (launchCfg p cfg w) ((launchCfg p cfg w).initial init) cs f) :
    cs.length ≤ p.W * p.W * (8 * p.M * p.H + 10) :=
  Nat.le_trans (run_length_le_budget p cfg w init run)
    (totalBudget_initial_le p cap cfg w init)

/-! ## 2. Headline universal S4 + S7 correctness bundle -/

/-- Universal S4 + S7 correctness judgment for TileScale `all_to_all_single_2d`
(`launch p w`), parametric in `W, M, H, count` (`p.FitsCapacity`, `0 < p.H`),
arbitrary `w : CellWrites`, and arbitrary `init : DistState` with cleared flags
(`FreshFlags p.W init`). Establishes `Safe`, `SoundLaunch`, `DRF`, fault freedom,
`CanCompleteFromEveryPrefix`, `Completes`, `ImplementsAll` against signed S7
`AllToAllV p.slottedLayout` and `AllToAllV p.compactLayout`, and the closed-form
step bound. `#print_trust_assumptions: none`. -/
theorem tilescale_all_to_all_single_2d_correct (p : Params) (cap : p.FitsCapacity)
    (hH : 0 < p.H) (w : CellWrites) (init : DistState) (hFresh : FreshFlags p.W init) :
    let l := launch p w
    l.reach = .global ∧
    Safe l init ∧
    SoundLaunch l ∧
    DRF l init ∧
    (∀ sched f, Run l (l.initial init) sched f → ¬ Fault l f) ∧
    CanCompleteFromEveryPrefix l init ∧
    Completes l init ∧
    ImplementsAll l init (Post p init) ∧
    (∀ sched f, Run l (l.initial init) sched f →
      sched.length ≤ p.W * p.W * (8 * p.M * p.H + 10)) := by
  obtain ⟨hSound, hDRF, hNoFault, hEvery, hComp, hImpl⟩ :=
    launch_correct p cap hH w init hFresh
  exact ⟨rfl, hImpl.1, hSound, hDRF, hNoFault, hEvery, hComp, hImpl,
    fun _ _ run => run_length_le_closed p cap defaultSyncConfig w init run⟩

/-! ## 3. Deterministic physical memory and S7 tensor uniqueness -/

/-- Every completed run of `launch p w` from `init` (`FreshFlags p.W init`) yields
the exact same physical `MemCell` at every address in distributed memory. -/
theorem launch_complete_cell_eq (p : Params) (cap : p.FitsCapacity) (hH : 0 < p.H)
    (w : CellWrites) (init : DistState) (hFresh : FreshFlags p.W init)
    {sched₁ sched₂ : Schedule} {f₁ f₂ : Config PC}
    (hrun₁ : Run (launch p w) ((launch p w).initial init) sched₁ f₁) (hdone₁ : Complete f₁)
    (hrun₂ : Run (launch p w) ((launch p w).initial init) sched₂ f₂) (hdone₂ : Complete f₂) :
    f₁.mem.cell = f₂.mem.cell := by
  obtain ⟨_, _, _, _, _, hImpl⟩ := launch_correct p cap hH w init hFresh
  obtain ⟨_, _, hRecv₁, hOut₁, hFlags₁, hFrame₁⟩ := hImpl.2 sched₁ f₁ hrun₁ hdone₁
  obtain ⟨_, _, hRecv₂, hOut₂, hFlags₂, hFrame₂⟩ := hImpl.2 sched₂ f₂ hrun₂ hdone₂
  funext q
  by_cases hT : IsTouched p q
  · rcases hT with ⟨s, d, k, hk, rfl⟩ | ⟨d, s, k, hk, rfl⟩ | ⟨d, s, rfl⟩ | ⟨d, s, rfl⟩
    · rw [hRecv₁ s d k hk, hRecv₂ s d k hk]
    · rw [hOut₁ d s k hk, hOut₂ d s k hk]
    · rw [(hFlags₁ d s).1, (hFlags₂ d s).1]
    · rw [(hFlags₁ d s).2, (hFlags₂ d s).2]
  · rw [hFrame₁ q hT, hFrame₂ q hT]

/-- Every completed run of `launch p w` yields identical S7 `"output"` and `"recv_buf"`
tensors across all `W` ranks and all rows (covered and uncovered). -/
theorem launch_output_unique (p : Params) (cap : p.FitsCapacity) (hH : 0 < p.H)
    (w : CellWrites) (init : DistState) (hFresh : FreshFlags p.W init)
    {sched₁ sched₂ : Schedule} {f₁ f₂ : Config PC}
    (hrun₁ : Run (launch p w) ((launch p w).initial init) sched₁ f₁) (hdone₁ : Complete f₁)
    (hrun₂ : Run (launch p w) ((launch p w).initial init) sched₂ f₂) (hdone₂ : Complete f₂) :
    tensor (W := p.W) (H := p.H) f₁.mem "output" =
      tensor (W := p.W) (H := p.H) f₂.mem "output" ∧
    tensor (W := p.W) (H := p.H) f₁.mem "recv_buf" =
      tensor (W := p.W) (H := p.H) f₂.mem "recv_buf" := by
  have hcell := launch_complete_cell_eq p cap hH w init hFresh hrun₁ hdone₁ hrun₂ hdone₂
  constructor <;> (funext r ij; simp only [tensor, hcell])

/-! ## 4. Negative controls: wait-removed and `gpu`-scope TileScale fail -/

theorem negParams_cap : negParams.FitsCapacity := by
  intro s d; fin_cases s <;> fin_cases d <;> decide

theorem negInit_fresh : FreshFlags 2 negInit := by
  intro d s; fin_cases d <;> fin_cases s <;> exact ⟨rfl, rfl⟩

/-- Required acceptance negative control: removing `T.wait_eq(sync_flags[pid], 1, ...)`
from TileScale `all_to_all_single_2d` (`noWaitLaunch negParams w`) preserves `SoundLaunch`
yet fails `DRF`, `Safe`, `ImplementsAll` (against both full `Post` and standalone signed
S7 `AllToAllV`), produces a concrete completed run with `DataRace` and stale output
`0 ≠ 17` on rank 1's `output[0]`, and breaks `DistEquiv` against standard `launch`. -/
theorem wait_removed_fails_all (w : CellWrites) :
    let l := launch negParams w
    let lBad := noWaitLaunch negParams w
    SoundLaunch lBad ∧
    (∃ sched final, Run lBad (lBad.initial negInit) sched final ∧
      Complete final ∧
      DataRace lBad final.history ∧
      tensor (W := 2) (H := 1) final.mem "output" ⟨1, by decide⟩ (0, ⟨0, by decide⟩) = 0 ∧
      tensor (W := 2) (H := 1) negInit "send_buf" ⟨0, by decide⟩ (1, ⟨0, by decide⟩) = 17 ∧
      ¬ AllToAllV negParams.compactLayout
          (tensor (W := 2) (H := 1) negInit "send_buf")
          (tensor (W := 2) (H := 1) final.mem "output")) ∧
    ¬ DRF lBad negInit ∧
    ¬ Safe lBad negInit ∧
    ¬ ImplementsAll lBad negInit (Post negParams negInit) ∧
    ¬ ImplementsAll lBad negInit
        (fun f => AllToAllV negParams.compactLayout
          (tensor (W := 2) (H := 1) negInit "send_buf")
          (tensor (W := 2) (H := 1) f.mem "output")) ∧
    ¬ DistEquiv l lBad negInit
        (fun mem => (mem ⟨.global 1, "output", 0⟩).readAs .bf16) := by
  intro l lBad
  have hSoundBad : SoundLaunch lBad := launchCfg_sound negParams noWaitSyncConfig w
  obtain ⟨sched, final, hrun, hdone, hrace, hnotDRF, hstale, hsend, hnotS7⟩ :=
    noWait_dataRace_and_wrong_output w
  have hnotSafe : ¬ Safe lBad negInit := fun hSafe => hnotDRF hSafe.2.1
  have hnotImplPost : ¬ ImplementsAll lBad negInit (Post negParams negInit) :=
    fun hImpl => hnotSafe hImpl.1
  have hnotImplS7 : ¬ ImplementsAll lBad negInit
      (fun f => AllToAllV negParams.compactLayout
        (tensor (W := 2) (H := 1) negInit "send_buf")
        (tensor (W := 2) (H := 1) f.mem "output")) :=
    fun hImpl => hnotS7 (hImpl.2 sched final hrun hdone)
  have hnotEquiv : ¬ DistEquiv l lBad negInit
      (fun mem => (mem ⟨.global 1, "output", 0⟩).readAs .bf16) := by
    intro heq
    have hBadOut : CompleteOutput lBad negInit
        (fun mem => (mem ⟨.global 1, "output", 0⟩).readAs .bf16)
        ((final.mem.cell ⟨.global 1, "output", 0⟩).readAs .bf16) :=
      ⟨sched, final, hrun, hdone, rfl⟩
    obtain ⟨schedG, finalG, hrunG, hdoneG, hcellG⟩ := (heq _).mpr hBadOut
    obtain ⟨_, _, _, _, _, hImplG⟩ :=
      launch_correct negParams negParams_cap (by decide) w negInit negInit_fresh
    have hGoodS7 := (hImplG.2 schedG finalG hrunG hdoneG).2.1
    have hGoodVal : tensor (W := 2) (H := 1) finalG.mem "output"
        ⟨1, by decide⟩ (0, ⟨0, by decide⟩) = 17 := by
      have h01 := hGoodS7 ⟨0, by decide⟩ ⟨1, by decide⟩ 0 (by decide) ⟨0, by decide⟩
      simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
        negParams, tensor, negInit, MemCell.readAs, MemCell.of] using h01
    have hSameTensor : tensor (W := 2) (H := 1) finalG.mem "output"
        ⟨1, by decide⟩ (0, ⟨0, by decide⟩) =
        tensor (W := 2) (H := 1) final.mem "output"
        ⟨1, by decide⟩ (0, ⟨0, by decide⟩) := by
      dsimp only at hcellG
      simp only [tensor, Nat.zero_mul, Nat.add_zero]
      rw [hcellG]
    rw [hGoodVal, hstale] at hSameTensor
    norm_num at hSameTensor
  exact ⟨hSoundBad, ⟨sched, final, hrun, hdone, hrace, hstale, hsend, hnotS7⟩,
    hnotDRF, hnotSafe, hnotImplPost, hnotImplS7, hnotEquiv⟩

/-- Secondary negative control: weakening `scope="sys"` to `scope="gpu"` on
TileScale `sync_flags`/`done_flags` preserves `SoundLaunch` yet breaks `DRF`,
`Safe`, and `ImplementsAll` even when every sender finishes before any receiver starts. -/
theorem gpu_scope_fails_drf_and_implementsAll (w : CellWrites) :
    let lGpu := gpuScopeLaunch negParams w
    SoundLaunch lGpu ∧
    (∃ sched final, Run lGpu (lGpu.initial negInit) sched final ∧
      Complete final ∧
      DataRace lGpu final.history) ∧
    ¬ DRF lGpu negInit ∧
    ¬ Safe lGpu negInit ∧
    ¬ ImplementsAll lGpu negInit (Post negParams negInit) := by
  intro lGpu
  have hSound : SoundLaunch lGpu := launchCfg_sound negParams gpuScopeSyncConfig w
  obtain ⟨sched, final, hrun, hdone, hrace, hnotDRF⟩ :=
    gpuScope_no_syncEdge_and_dataRace w
  have hnotSafe : ¬ Safe lGpu negInit := fun hSafe => hnotDRF hSafe.2.1
  have hnotImpl : ¬ ImplementsAll lGpu negInit (Post negParams negInit) :=
    fun hImpl => hnotSafe hImpl.1
  exact ⟨hSound, ⟨sched, final, hrun, hdone, hrace⟩, hnotDRF, hnotSafe, hnotImpl⟩

/-! ## 5. Axiom and trust-assumption audits -/

#axiomsClean run_length_le_budget
#axiomsClean run_length_le_closed
#axiomsClean tilescale_all_to_all_single_2d_correct
#axiomsClean launch_complete_cell_eq
#axiomsClean launch_output_unique
#axiomsClean wait_removed_fails_all
#axiomsClean gpu_scope_fails_drf_and_implementsAll

/--
info: Trust assumptions used by run_length_le_closed:
  none
-/
#guard_msgs in #print_trust_assumptions run_length_le_closed

/--
info: Trust assumptions used by tilescale_all_to_all_single_2d_correct:
  none
-/
#guard_msgs in #print_trust_assumptions tilescale_all_to_all_single_2d_correct

/--
info: Trust assumptions used by launch_output_unique:
  none
-/
#guard_msgs in #print_trust_assumptions launch_output_unique

/--
info: Trust assumptions used by wait_removed_fails_all:
  none
-/
#guard_msgs in #print_trust_assumptions wait_removed_fails_all

/--
info: Trust assumptions used by gpu_scope_fails_drf_and_implementsAll:
  none
-/
#guard_msgs in #print_trust_assumptions gpu_scope_fails_drf_and_implementsAll

end VeriTile.Bench.TileScaleAllToAllSingle2DProof
