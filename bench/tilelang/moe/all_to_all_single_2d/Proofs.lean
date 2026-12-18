import bench.tilelang.moe.all_to_all_single_2d.Kernels
import Mathlib.Tactic.FinCases

/-! S4 + S7 correctness bundle and negative controls for TileScale `all_to_all_single_2d`
(K-M.14, `#193`).

1. `launch_correct`: for arbitrary `p : Params` (`p.FitsCapacity`, `0 < p.H`), arbitrary
   `w : CellWrites`, and arbitrary `init : DistState` with cleared flags (`FreshFlags p.W init`),
   proves:
   - `SoundLaunch (launch p w)`
   - `DRF (launch p w) init` (zero `CountingEdge`s; pure §5.5 `sys`-scope release/acquire)
   - `∀ sched f, Run (launch p w) ((launch p w).initial init) sched f → ¬ Fault (launch p w) f`
   - `CanCompleteFromEveryPrefix (launch p w) init`
   - `Completes (launch p w) init`
   - `ImplementsAll (launch p w) init (Post p init)` establishing signed S7
     `AllToAllV p.slottedLayout` (on `"recv_buf"`), signed S7 `AllToAllV p.compactLayout`
     (on `"output"`), exact physical cell equalities, `sync_flags`/`done_flags` completion (`= 1`),
     and frame preservation on every untouched cell.
2. Concrete two-rank asymmetric example (`twoRankParams`, `twoRankInit`, `twoRankSchedule`)
   plus direct interpreter execution witness.
3. Two negative controls (arbitrary `w : CellWrites`):
   - `noWait_dataRace_and_wrong_output`: dropping `T.wait_eq` on `sync_flags` yields a
     completed two-rank run with both `DataRace` (`¬ DRF`) and wrong output `0 ≠ 17`
     violating signed S7 `AllToAllV`.
   - `gpuScope_no_syncEdge_and_dataRace`: weakening `scope="sys"` to `scope="gpu"` yields
     a completed two-rank run with a concrete cross-rank `DataRace` (`¬ DRF`) even when all
     senders finish before any receiver starts.

Zero `open private`, zero staging imports, `#print_trust_assumptions: none`. -/

namespace VeriTile.Bench.TileScaleAllToAllSingle2D
open VeriTile.Dist VeriTile.Dist.Protocol
open VeriTile.Triton (MemCell RegionName)

/-! ## 1. Fresh flags, touched footprint, and postcondition -/

/-- Both per-peer synchronization flag arrays start cleared (`0`) on every rank. -/
def FreshFlags (W : Nat) (init : DistState) : Prop :=
  ∀ d s : Fin W,
    init.cell (syncFlagAddr d s) = .of .nat 0 ∧
    init.cell (doneFlagAddr d s) = .of .nat 0

/-- Addresses that `launch p w` may write. -/
def IsTouched (p : Params) (addr : Addr) : Prop :=
  (∃ s d : Fin p.W, ∃ k < p.count s d * p.H, addr = p.recvCell s d k) ∨
  (∃ d s : Fin p.W, ∃ k < p.count s d * p.H, addr = p.outCell d s k) ∨
  (∃ d s : Fin p.W, addr = syncFlagAddr d s) ∨
  (∃ d s : Fin p.W, addr = doneFlagAddr d s)

/-- Full S7 + physical-cell + signal-completion + frame postcondition for `launch p w`. -/
def Post (p : Params) (init : DistState) (final : Config PC) : Prop :=
  AllToAllV p.slottedLayout (tensor (W := p.W) (H := p.H) init "send_buf")
    (tensor (W := p.W) (H := p.H) final.mem "recv_buf") ∧
  AllToAllV p.compactLayout (tensor (W := p.W) (H := p.H) init "send_buf")
    (tensor (W := p.W) (H := p.H) final.mem "output") ∧
  (∀ s d : Fin p.W, ∀ k < p.count s d * p.H,
    final.mem.cell (p.recvCell s d k) = init.cell (p.sendCell s d k)) ∧
  (∀ d s : Fin p.W, ∀ k < p.count s d * p.H,
    final.mem.cell (p.outCell d s k) = init.cell (p.sendCell s d k)) ∧
  (∀ d s : Fin p.W,
    final.mem.cell (syncFlagAddr d s) = .of .nat 1 ∧
    final.mem.cell (doneFlagAddr d s) = .of .nat 1) ∧
  (∀ addr, ¬ IsTouched p addr → final.mem.cell addr = init.cell addr)

/-! ## 2. Address disjointness lemmas -/

private theorem sendAddr_not_touched (p : Params) (r : Fin p.W) (idx : Nat) :
    ¬ IsTouched p (sendAddr r idx) := by
  rintro (⟨_, _, _, _, h⟩ | ⟨_, _, _, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩) <;>
    (have := congrArg Addr.region h; simp [sendAddr, Params.recvCell, recvAddr,
      Params.outCell, outAddr, syncFlagAddr, doneFlagAddr] at this)

private theorem syncFlagAddr_inj {W : Nat} {d₁ s₁ d₂ s₂ : Fin W}
    (h : syncFlagAddr d₁ s₁ = syncFlagAddr d₂ s₂) : d₁ = d₂ ∧ s₁ = s₂ := by
  simp only [syncFlagAddr, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2.2⟩

private theorem doneFlagAddr_inj {W : Nat} {d₁ s₁ d₂ s₂ : Fin W}
    (h : doneFlagAddr d₁ s₁ = doneFlagAddr d₂ s₂) : d₁ = d₂ ∧ s₁ = s₂ := by
  simp only [doneFlagAddr, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2.2⟩

/-! ## 3. Inductive run invariant for `launch p w` -/

/-- Exact abstract phase of sender CTA `sendAgent p s d` in `launch p w`. -/
inductive SendPhase (p : Params) (s d : Fin p.W) (init : DistState) : Option (Cursor PC) → Prop where
  | readyLoad (k : Nat) (hk : k < p.count s d * p.H) :
      SendPhase p s d init (some (.ready (.sendLoad s.val d.val k)))
  | waitLoad (k : Nat) (hk : k < p.count s d * p.H) :
      SendPhase p s d init (some (.waiting
        ⟨sendAgent p s d, .access .load (p.sendCell s d k) .plain, .noValue⟩ []
        fun vs => match vs with | [some v] => .sendStore s.val d.val k v | _ => .done))
  | readyStore (k : Nat) (hk : k < p.count s d * p.H) :
      SendPhase p s d init (some (.ready (.sendStore s.val d.val k (init.cell (p.sendCell s d k)))))
  | waitStore (k : Nat) (hk : k < p.count s d * p.H) :
      SendPhase p s d init (some (.waiting
        ⟨sendAgent p s d, .access .store (p.recvCell s d k) .plain, .store (init.cell (p.sendCell s d k))⟩ []
        fun _ => if k + 1 < p.count s d * p.H then .sendLoad s.val d.val (k + 1) else .sendRelease s.val d.val))
  | readyRel :
      SendPhase p s d init (some (.ready (.sendRelease s.val d.val)))
  | waitRel :
      SendPhase p s d init (some (.waiting
        ⟨sendAgent p s d, .access .store (syncFlagAddr d s) (.atomic .sys .release), .store (.of .nat 1)⟩ []
        fun _ => .done))
  | readyDone :
      SendPhase p s d init (some (.ready .done))
  | finished :
      SendPhase p s d init none

/-- Exact abstract phase of receiver CTA `recvAgent p d s` in `launch p w`. -/
inductive RecvPhase (p : Params) (d s : Fin p.W) (init : DistState) : Option (Cursor PC) → Prop where
  | readyWaitSync :
      RecvPhase p d s init (some (.ready (.recvWaitSync d.val s.val)))
  | waitSync :
      RecvPhase p d s init (some (.waiting
        ⟨recvAgent p d s, .wait (.word (syncFlagAddr d s)) .eq 1 (.atomic .sys .acquire), .noValue⟩ []
        fun _ => if 0 < p.count s d * p.H then .recvLoad d.val s.val 0 else .recvReleaseDone d.val s.val))
  | readyLoad (k : Nat) (hk : k < p.count s d * p.H) :
      RecvPhase p d s init (some (.ready (.recvLoad d.val s.val k)))
  | waitLoad (k : Nat) (hk : k < p.count s d * p.H) :
      RecvPhase p d s init (some (.waiting
        ⟨recvAgent p d s, .access .load (p.recvCell s d k) .plain, .noValue⟩ []
        fun vs => match vs with | [some v] => .recvStore d.val s.val k v | _ => .done))
  | readyStore (k : Nat) (hk : k < p.count s d * p.H) :
      RecvPhase p d s init (some (.ready (.recvStore d.val s.val k (init.cell (p.sendCell s d k)))))
  | waitStore (k : Nat) (hk : k < p.count s d * p.H) :
      RecvPhase p d s init (some (.waiting
        ⟨recvAgent p d s, .access .store (p.outCell d s k) .plain, .store (init.cell (p.sendCell s d k))⟩ []
        fun _ => if k + 1 < p.count s d * p.H then .recvLoad d.val s.val (k + 1) else .recvReleaseDone d.val s.val))
  | readyRelDone :
      RecvPhase p d s init (some (.ready (.recvReleaseDone d.val s.val)))
  | waitRelDone :
      RecvPhase p d s init (some (.waiting
        ⟨recvAgent p d s, .access .store (doneFlagAddr s d) (.atomic .sys .release), .store (.of .nat 1)⟩ []
        fun _ => .recvWaitDone d.val s.val))
  | readyWaitDone :
      RecvPhase p d s init (some (.ready (.recvWaitDone d.val s.val)))
  | waitDone :
      RecvPhase p d s init (some (.waiting
        ⟨recvAgent p d s, .wait (.word (doneFlagAddr d s)) .eq 1 (.atomic .sys .acquire), .noValue⟩ []
        fun _ => .done))
  | readyDone :
      RecvPhase p d s init (some (.ready .done))
  | finished :
      RecvPhase p d s init none

/-- Classification of every memory access recorded in `c.history` of `launch p w`. -/
inductive AccessClass (p : Params) (h : History) (i : Nat) (occ : Occurrence)
    (addr : Addr) (k : AccessKind) (m : Dist.Mode) : Prop where
  | sendRead (r : Fin p.W) (idx : Nat) (ha : addr = sendAddr r idx) (hk : k = .load) (hm : m = .plain)
  | syncFlag (d s : Fin p.W) (ha : addr = syncFlagAddr d s)
      (hm : m = .atomic .sys (if k.writes then .release else .acquire))
  | doneFlag (d s : Fin p.W) (ha : addr = doneFlagAddr d s)
      (hm : m = .atomic .sys (if k.writes then .release else .acquire))
  | outWrite (d s : Fin p.W) (idx : Nat) (hidx : idx < p.count s d * p.H)
      (ha : addr = p.outCell d s idx) (hp : occ.program? = some (recvAgent p d s))
      (hk : k = .store) (hm : m = .plain)
  | recvWrite (s d : Fin p.W) (idx : Nat) (hidx : idx < p.count s d * p.H)
      (ha : addr = p.recvCell s d idx) (hp : occ.program? = some (sendAgent p s d))
      (hk : k = .store) (hm : m = .plain)
  | recvRead (s d : Fin p.W) (idx : Nat) (hidx : idx < p.count s d * p.H)
      (ha : addr = p.recvCell s d idx) (hp : occ.program? = some (recvAgent p d s))
      (hk : k = .load) (hm : m = .plain)
      (iRel iWait : Nat) (hRelW : iRel < iWait) (hWi : iWait < i)
      (hAtRel : h[iRel]? = some (.issued (sendAgent p s d)
        ⟨sendAgent p s d, .access .store (syncFlagAddr d s) (.atomic .sys .release),
         .store (.of .nat 1)⟩))
      (hAtW : h[iWait]? = some (.issued (recvAgent p d s)
        ⟨recvAgent p d s, .wait (.word (syncFlagAddr d s)) .eq 1 (.atomic .sys .acquire),
         .noValue⟩))

private theorem AccessClass.append {p : Params} {h : History} {x : Occurrence}
    {i : Nat} {occ : Occurrence} {addr : Addr} {k : AccessKind} {m : Dist.Mode}
    (hlt : i < h.length) (hc : AccessClass p h i occ addr k m) :
    AccessClass p (h ++ [x]) i occ addr k m := by
  cases hc with
  | sendRead r idx ha hk hm => exact .sendRead r idx ha hk hm
  | syncFlag d s ha hm => exact .syncFlag d s ha hm
  | doneFlag d s ha hm => exact .doneFlag d s ha hm
  | outWrite d s idx hidx ha hp hk hm => exact .outWrite d s idx hidx ha hp hk hm
  | recvWrite s d idx hidx ha hp hk hm => exact .recvWrite s d idx hidx ha hp hk hm
  | recvRead s d idx hidx ha hp hk hm iRel iWait hRW hWi hR hW =>
    exact .recvRead s d idx hidx ha hp hk hm iRel iWait hRW hWi
      (by rw [List.getElem?_append_left (by omega)]; exact hR)
      (by rw [List.getElem?_append_left (by omega)]; exact hW)

/-- Has `sendAgent p s d` already fired its `sync_flags` release? -/
def sendReleased (cur : Option (Cursor PC)) : Prop :=
  cur = some (.ready .done) ∨ cur = none

/-- Number of `recvCell`s already written by `sendAgent p s d`. -/
def sendWrittenCount (p : Params) (s d : Fin p.W) : Option (Cursor PC) → Nat
  | some (.ready (.sendLoad _ _ k)) => k
  | some (.ready (.sendStore _ _ k _)) => k
  | some (.waiting ⟨_, .access .load addr _, _⟩ [] _) => addr.offset - p.sendOffset s d * p.H
  | some (.waiting ⟨_, .access .store addr .plain, _⟩ [] _) => addr.offset - s.val * p.M * p.H
  | _ => p.count s d * p.H

/-- Has `recvAgent p d s` already fired its `sync_flags` acquire wait? -/
def recvSynced (cur : Option (Cursor PC)) : Prop :=
  match cur with
  | some (.ready (.recvWaitSync _ _)) => False
  | some (.waiting ⟨_, .wait (.word ⟨_, { name := "sync_flags" }, _⟩) _ _ _, _⟩ _ _) => False
  | _ => True

/-- Has `recvAgent p d s` already fired its `done_flags` release? -/
def recvReleasedDone (cur : Option (Cursor PC)) : Prop :=
  match cur with
  | some (.ready (.recvWaitDone _ _))
  | some (.waiting ⟨_, .wait (.word ⟨_, { name := "done_flags" }, _⟩) _ _ _, _⟩ _ _)
  | some (.ready .done)
  | none => True
  | _ => False

/-- Number of `outCell`s already written by `recvAgent p d s`. -/
def recvWrittenCount (p : Params) (d s : Fin p.W) : Option (Cursor PC) → Nat
  | some (.ready (.recvWaitSync _ _)) => 0
  | some (.waiting ⟨_, .wait (.word ⟨_, { name := "sync_flags" }, _⟩) _ _ _, _⟩ _ _) => 0
  | some (.ready (.recvLoad _ _ k)) => k
  | some (.ready (.recvStore _ _ k _)) => k
  | some (.waiting ⟨_, .access .load addr _, _⟩ [] _) => addr.offset - s.val * p.M * p.H
  | some (.waiting ⟨_, .access .store addr .plain, _⟩ [] _) => addr.offset - p.recvOffset d s * p.H
  | _ => p.count s d * p.H

/-- Remaining step budget for a single `SendPhase` cursor (decreases by 1 per step). -/
def sendBudget (p : Params) (s d : Fin p.W) : Option (Cursor PC) → Nat
  | some (.ready (.sendLoad _ _ k)) => 4 * (p.count s d * p.H - k) + 3
  | some (.waiting ⟨_, .access .load addr _, _⟩ [] _) =>
      4 * (p.count s d * p.H - (addr.offset - p.sendOffset s d * p.H)) + 2
  | some (.ready (.sendStore _ _ k _)) => 4 * (p.count s d * p.H - k) + 1
  | some (.waiting ⟨_, .access .store addr .plain, _⟩ [] _) =>
      4 * (p.count s d * p.H - (addr.offset - s.val * p.M * p.H))
  | some (.ready (.sendRelease _ _)) => 3
  | some (.waiting ⟨_, .access .store _ (.atomic _ _), _⟩ [] _) => 2
  | some (.ready .done) => 1
  | _ => 0

/-- Remaining step budget for a single `RecvPhase` cursor (decreases by 1 per step). -/
def recvBudget (p : Params) (d s : Fin p.W) : Option (Cursor PC) → Nat
  | some (.ready (.recvWaitSync _ _)) => 4 * (p.count s d * p.H) + 7
  | some (.waiting ⟨_, .wait (.word ⟨_, { name := "sync_flags" }, _⟩) _ _ _, _⟩ _ _) =>
      4 * (p.count s d * p.H) + 6
  | some (.ready (.recvLoad _ _ k)) => 4 * (p.count s d * p.H - k) + 5
  | some (.waiting ⟨_, .access .load addr _, _⟩ [] _) =>
      4 * (p.count s d * p.H - (addr.offset - s.val * p.M * p.H)) + 4
  | some (.ready (.recvStore _ _ k _)) => 4 * (p.count s d * p.H - k) + 3
  | some (.waiting ⟨_, .access .store addr .plain, _⟩ [] _) =>
      4 * (p.count s d * p.H - (addr.offset - p.recvOffset d s * p.H)) + 2
  | some (.ready (.recvReleaseDone _ _)) => 5
  | some (.waiting ⟨_, .access .store _ (.atomic _ _), _⟩ [] _) => 4
  | some (.ready (.recvWaitDone _ _)) => 3
  | some (.waiting ⟨_, .wait (.word ⟨_, { name := "done_flags" }, _⟩) _ _ _, _⟩ _ _) => 2
  | some (.ready .done) => 1
  | _ => 0

/-- Total step budget across all `W × W` senders and `W × W` receivers. -/
def totalBudget (p : Params) (c : Config PC) : Nat :=
  (Finset.univ.sum fun s : Fin p.W => Finset.univ.sum fun d : Fin p.W =>
    sendBudget p s d (c.pc (sendAgent p s d))) +
  (Finset.univ.sum fun d : Fin p.W => Finset.univ.sum fun s : Fin p.W =>
    recvBudget p d s (c.pc (recvAgent p d s)))

noncomputable local instance (priority := low) instDecidableSendReleased (cur : Option (Cursor PC)) :
    Decidable (sendReleased cur) :=
  Classical.propDecidable _

noncomputable local instance (priority := low) instDecidableRecvReleasedDone (cur : Option (Cursor PC)) :
    Decidable (recvReleasedDone cur) :=
  Classical.propDecidable _

/-- Full reachable-state invariant for `launch p w`. -/
structure RunInv (p : Params) (init : DistState) (c : Config PC) : Prop where
  pending_empty : c.pending = []
  no_init : NoInitiates c.history
  send_phase : ∀ s d : Fin p.W, SendPhase p s d init (c.pc (sendAgent p s d))
  recv_phase : ∀ d s : Fin p.W, RecvPhase p d s init (c.pc (recvAgent p d s))
  other_none : ∀ a, (∀ s d : Fin p.W, a ≠ sendAgent p s d) →
    (∀ d s : Fin p.W, a ≠ recvAgent p d s) → c.pc a = none
  frame : ∀ addr, ¬ IsTouched p addr → c.mem.cell addr = init.cell addr
  recv_mem : ∀ s d : Fin p.W, ∀ k < sendWrittenCount p s d (c.pc (sendAgent p s d)),
    k < p.count s d * p.H → c.mem.cell (p.recvCell s d k) = init.cell (p.sendCell s d k)
  out_mem : ∀ d s : Fin p.W, ∀ k < recvWrittenCount p d s (c.pc (recvAgent p d s)),
    k < p.count s d * p.H → c.mem.cell (p.outCell d s k) = init.cell (p.sendCell s d k)
  sync_flag_mem : ∀ d s : Fin p.W,
    if sendReleased (c.pc (sendAgent p s d)) then
      c.mem.cell (syncFlagAddr d s) = .of .nat 1
    else
      c.mem.cell (syncFlagAddr d s) = .of .nat 0
  done_flag_mem : ∀ s d : Fin p.W,
    if recvReleasedDone (c.pc (recvAgent p d s)) then
      c.mem.cell (doneFlagAddr s d) = .of .nat 1
    else
      c.mem.cell (doneFlagAddr s d) = .of .nat 0
  sync_rel_hist : ∀ d s : Fin p.W,
    sendReleased (c.pc (sendAgent p s d)) →
    ∃ iRel < c.history.length,
      c.history[iRel]? = some (.issued (sendAgent p s d)
        ⟨sendAgent p s d, .access .store (syncFlagAddr d s) (.atomic .sys .release),
         .store (.of .nat 1)⟩) ∧
      (∀ (i : Nat) (occ : Occurrence), c.history[i]? = some occ → ∀ k < p.count s d * p.H,
        occ.access (p.recvCell s d k) .store .plain → i < iRel) ∧
      (∀ (i : Nat) (occ : Occurrence) (k : AccessKind) (m : Dist.Mode),
        c.history[i]? = some occ → i ≠ iRel →
        occ.access (syncFlagAddr d s) k m → k.writes = Bool.false)
  sync_not_written : ∀ d s : Fin p.W,
    ¬ sendReleased (c.pc (sendAgent p s d)) →
    ∀ (i : Nat) (occ : Occurrence) (k : AccessKind) (m : Dist.Mode),
      c.history[i]? = some occ →
      occ.access (syncFlagAddr d s) k m → k.writes = Bool.false
  recv_synced_hist : ∀ d s : Fin p.W,
    recvSynced (c.pc (recvAgent p d s)) →
    sendReleased (c.pc (sendAgent p s d)) ∧
    ∃ iRel iWait, iRel < iWait ∧ iWait < c.history.length ∧
      c.history[iRel]? = some (.issued (sendAgent p s d)
        ⟨sendAgent p s d, .access .store (syncFlagAddr d s) (.atomic .sys .release),
         .store (.of .nat 1)⟩) ∧
      c.history[iWait]? = some (.issued (recvAgent p d s)
        ⟨recvAgent p d s, .wait (.word (syncFlagAddr d s)) .eq 1 (.atomic .sys .acquire),
         .noValue⟩)
  hist_access : ∀ i occ addr k m, c.history[i]? = some occ → occ.access addr k m →
    AccessClass p c.history i occ addr k m

private theorem RunInv.init {p : Params} {w : CellWrites}
    {init : DistState} (hFresh : FreshFlags p.W init) :
    RunInv p init ((launch p w).initial init) where
  pending_empty := rfl
  no_init := by simp [NoInitiates, Launch.initial]
  send_phase s d := by
    simp only [Launch.initial, launch, launchCfg, defaultSyncConfig, startPC, sendAgent, s.isLt, d.isLt, dite_true]
    split
    · rename_i hpos; exact .readyLoad 0 hpos
    · exact .readyRel
  recv_phase d s := by
    have hge : ¬ p.W + s.val < p.W := by omega
    have hlt2 : p.W + s.val < 2 * p.W := by omega
    have hsub : p.W + s.val - p.W = s.val := by omega
    simp only [Launch.initial, launch, launchCfg, defaultSyncConfig, startPC, recvAgent, d.isLt, hge, hlt2, hsub,
      dite_true, dite_false, Bool.false_eq_true, ↓reduceIte]
    exact .readyWaitSync
  other_none a hs hr := by
    simp only [Launch.initial, launch, launchCfg, defaultSyncConfig, startPC]
    cases a with
    | cta c =>
      cases c with
      | mk r pid =>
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
  frame _ _ := rfl
  recv_mem s d k hk hlt := by
    simp only [Launch.initial, launch, launchCfg, defaultSyncConfig, startPC, sendAgent, s.isLt, d.isLt, dite_true,
      Option.map_some] at hk
    by_cases hpos : 0 < p.count s d * p.H <;> (simp [hpos, sendWrittenCount] at hk; try omega)
  out_mem d s k hk _ := by
    have hge : ¬ p.W + s.val < p.W := by omega
    have hlt2 : p.W + s.val < 2 * p.W := by omega
    simp only [Launch.initial, launch, launchCfg, defaultSyncConfig, startPC, recvAgent, d.isLt, hge, hlt2,
      dite_true, dite_false, Bool.false_eq_true, ↓reduceIte, Option.map_some, recvWrittenCount] at hk
    omega
  sync_flag_mem d s := by
    have hnr : ¬ sendReleased (((launch p w).initial init).pc (sendAgent p s d)) := by
      simp only [Launch.initial, launch, launchCfg, defaultSyncConfig, startPC, sendAgent, s.isLt, d.isLt, dite_true,
        Option.map_some]
      split <;> simp [sendReleased]
    rw [if_neg hnr]; exact (hFresh d s).1
  done_flag_mem s d := by
    have hnr : ¬ recvReleasedDone (((launch p w).initial init).pc (recvAgent p d s)) := by
      have hge : ¬ p.W + s.val < p.W := by omega
      have hlt2 : p.W + s.val < 2 * p.W := by omega
      simp [Launch.initial, launch, launchCfg, defaultSyncConfig, startPC, recvAgent, d.isLt, hge, hlt2,
        Option.map_some, recvReleasedDone]
    rw [if_neg hnr]; exact (hFresh s d).2
  sync_rel_hist d s hrel := by
    simp only [Launch.initial, launch, launchCfg, defaultSyncConfig, startPC, sendAgent, s.isLt, d.isLt, dite_true] at hrel
    split at hrel <;> simp [sendReleased] at hrel
  sync_not_written _ _ _ _ _ _ _ h := by simp [Launch.initial] at h
  recv_synced_hist d s hsy := by
    have hge : ¬ p.W + s.val < p.W := by omega
    have hlt2 : p.W + s.val < 2 * p.W := by omega
    simp [Launch.initial, launch, launchCfg, defaultSyncConfig, startPC, recvAgent, d.isLt, hge, hlt2, recvSynced] at hsy
  hist_access _ _ _ _ _ h := by simp [Launch.initial] at h

private theorem getElem?_append_of_lt {α : Type} {l : List α} {x : α} {i : Nat}
    (h : i < l.length) : (l ++ [x])[i]? = l[i]? :=
  List.getElem?_append_left h

private theorem getElem?_append_last {α : Type} (l : List α) (x : α) :
    (l ++ [x])[l.length]? = some x := by
  simp

private theorem getElem?_append_cases {α : Type} {l : List α} {x y : α} {i : Nat}
    (h : (l ++ [x])[i]? = some y) :
    (i < l.length ∧ l[i]? = some y) ∨ (i = l.length ∧ y = x) := by
  by_cases hi : i < l.length
  · rw [List.getElem?_append_left hi] at h
    exact Or.inl ⟨hi, h⟩
  · by_cases heq : i = l.length
    · subst heq; simp at h; exact Or.inr ⟨rfl, h.symm⟩
    · have hgt : l.length + 1 ≤ i := by omega
      have : (l ++ [x]).length ≤ i := by simpa using hgt
      rw [List.getElem?_eq_none this] at h
      cases h

private theorem sum_update_lt {W : Nat} (f g : Fin W → Fin W → Nat) (a b : Fin W)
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

private theorem RunInv.agent_cases {p : Params} {init : DistState} {c : Config PC}
    (inv : RunInv p init c) {a : Agent} {cur : Cursor PC} (hpc : c.pc a = some cur) :
    (∃ s d : Fin p.W, a = sendAgent p s d) ∨ (∃ d s : Fin p.W, a = recvAgent p d s) := by
  by_contra hneither
  push Not at hneither
  have hnone := inv.other_none a hneither.1 hneither.2
  rw [hnone] at hpc
  cases hpc

private theorem RunInv.step {p : Params} {w : CellWrites}
    {init : DistState} {c u : Config PC} {ch : Choice}
    (cap : p.FitsCapacity) (hH : 0 < p.H)
    (inv : RunInv p init c) (mv : VeriTile.Dist.step (launch p w) c ch u) :
    RunInv p init u ∧ totalBudget p u < totalBudget p c := by
  have helper_frame_segment : ∀ (a : Agent) (i : Nat) (occ : Occurrence) (addr : Addr) (k : AccessKind) (m : Dist.Mode),
      (c.history ++ [.segment a ∅ ∅])[i]? = some occ → occ.access addr k m →
      i < c.history.length ∧ c.history[i]? = some occ := by
    intro a i occ addr k m hi hacc
    rcases getElem?_append_cases hi with ⟨hlt, hget⟩ | ⟨_, rfl⟩
    · exact ⟨hlt, hget⟩
    · cases k <;> cases m <;> simp [Occurrence.access] at hacc
  cases mv with
  | @deliver pre post o b old outstanding =>
    rw [inv.pending_empty] at outstanding; simp at outstanding
  | @segment a pc seg mem atPC segEq hmem hacc hrun =>
    simp only [launch, launchCfg, idleSegment] at segEq
    subst segEq
    simp only [Option.some.injEq] at hrun
    subst hrun
    rcases inv.agent_cases atPC with ⟨s, d, rfl⟩ | ⟨d, s, rfl⟩
    · -- Sender segment step
      have hph := inv.send_phase s d
      rw [atPC] at hph
      have hnoInit : NoInitiates (c.history ++ [.segment (sendAgent p s d) ∅ ∅]) := by
        intro x hx b t hev
        simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact inv.no_init x hx b t hev
        · simp [Occurrence.event?] at hev
      have hhistAcc : ∀ i occ addr k m,
          (c.history ++ [.segment (sendAgent p s d) ∅ ∅])[i]? = some occ → occ.access addr k m →
          AccessClass p (c.history ++ [.segment (sendAgent p s d) ∅ ∅]) i occ addr k m := by
        intro i occ addr k m hi hacc'
        obtain ⟨hlt, hget⟩ := helper_frame_segment (sendAgent p s d) i occ addr k m hi hacc'
        exact (inv.hist_access i occ addr k m hget hacc').append hlt
      have mkSendSeg : ∀ (cur' : Option (Cursor PC)),
          (stepNext p defaultSyncConfig (sendAgent p s d) pc).cursor = cur' →
          SendPhase p s d init cur' →
          sendWrittenCount p s d cur' = sendWrittenCount p s d (c.pc (sendAgent p s d)) →
          (sendReleased cur' ↔ sendReleased (c.pc (sendAgent p s d))) →
          sendBudget p s d cur' < sendBudget p s d (c.pc (sendAgent p s d)) →
          RunInv p init {
            mem := c.mem
            history := c.history ++ [.segment (sendAgent p s d) ∅ ∅]
            pending := c.pending,
            pc := Function.update c.pc (sendAgent p s d)
              ((stepNext p defaultSyncConfig (sendAgent p s d) pc).cursor)
          } ∧ totalBudget p {
            mem := c.mem
            history := c.history ++ [.segment (sendAgent p s d) ∅ ∅]
            pending := c.pending,
            pc := Function.update c.pc (sendAgent p s d)
              ((stepNext p defaultSyncConfig (sendAgent p s d) pc).cursor)
          } < totalBudget p c := by
        intro cur' hcur hph' hwc hrelEq hbdg
        refine ⟨{
          pending_empty := inv.pending_empty
          no_init := hnoInit
          send_phase := fun s' d' => by
            by_cases h : s' = s ∧ d' = d
            · rcases h with ⟨h1', h2'⟩; subst s'; subst d'; simp only [Function.update_self, hcur]; exact hph'
            · have hne : sendAgent p s' d' ≠ sendAgent p s d := fun heq => h (sendAgent_inj heq)
              simp only [Function.update_of_ne hne]; exact inv.send_phase s' d'
          recv_phase := fun d' s' => by
            simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s d d' s').symm]
            exact inv.recv_phase d' s'
          other_none := fun b hs hr => by
            simp only [Function.update_of_ne (hs s d)]; exact inv.other_none b hs hr
          frame := inv.frame
          recv_mem := fun s' d' k' hk' hlt' => by
            by_cases h : s' = s ∧ d' = d
            · rcases h with ⟨h1', h2'⟩; subst s'; subst d'
              simp only [Function.update_self, hcur, hwc] at hk'
              exact inv.recv_mem s d k' hk' hlt'
            · have hne : sendAgent p s' d' ≠ sendAgent p s d := fun heq => h (sendAgent_inj heq)
              simp only [Function.update_of_ne hne] at hk'
              exact inv.recv_mem s' d' k' hk' hlt'
          out_mem := fun d' s' k' hk' hlt' => by
            simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s d d' s').symm] at hk'
            exact inv.out_mem d' s' k' hk' hlt'
          sync_flag_mem := fun d' s' => by
            by_cases h : s' = s ∧ d' = d
            · rcases h with ⟨h1', h2'⟩; subst s'; subst d'
              simp only [Function.update_self, hcur]
              have := inv.sync_flag_mem d s
              by_cases hr : sendReleased (c.pc (sendAgent p s d))
              · simp [hr] at this; simp [hrelEq.mpr hr, this]
              · simp [hr] at this; simp [show ¬ sendReleased cur' from fun hx => hr (hrelEq.mp hx), this]
            · have hne : sendAgent p s' d' ≠ sendAgent p s d := fun heq => h (sendAgent_inj heq)
              simp only [Function.update_of_ne hne]; exact inv.sync_flag_mem d' s'
          done_flag_mem := fun s' d' => by
            simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s d d' s').symm]
            exact inv.done_flag_mem s' d'
          sync_rel_hist := fun d' s' hrel => by
            have hrel0 : sendReleased (c.pc (sendAgent p s' d')) := by
              by_cases h : s' = s ∧ d' = d
              · rcases h with ⟨h1', h2'⟩; subst s'; subst d'; simp only [Function.update_self, hcur] at hrel; exact hrelEq.mp hrel
              · have hne : sendAgent p s' d' ≠ sendAgent p s d := fun heq => h (sendAgent_inj heq)
                simp only [Function.update_of_ne hne] at hrel; exact hrel
            obtain ⟨iRel, hlt, hget, hbef, huniq⟩ := inv.sync_rel_hist d' s' hrel0
            refine ⟨iRel, by simp; omega, by rw [getElem?_append_of_lt hlt]; exact hget,
              fun i occ hi k' hk' hacc' => ?_, fun i occ km md hi hne' hacc' => ?_⟩
            · obtain ⟨_, hgeti⟩ := helper_frame_segment _ i occ _ _ _ hi hacc'
              exact hbef i occ hgeti k' hk' hacc'
            · obtain ⟨_, hgeti⟩ := helper_frame_segment _ i occ _ _ _ hi hacc'
              exact huniq i occ km md hgeti hne' hacc'
          sync_not_written := fun d' s' hnr i occ km md hi hacc' => by
            obtain ⟨_, hgeti⟩ := helper_frame_segment _ i occ _ _ _ hi hacc'
            have hnr0 : ¬ sendReleased (c.pc (sendAgent p s' d')) := by
              by_cases h : s' = s ∧ d' = d
              · rcases h with ⟨h1', h2'⟩; subst s'; subst d'; simp only [Function.update_self, hcur] at hnr
                exact fun hx => hnr (hrelEq.mpr hx)
              · have hne : sendAgent p s' d' ≠ sendAgent p s d := fun heq => h (sendAgent_inj heq)
                simp only [Function.update_of_ne hne] at hnr; exact hnr
            exact inv.sync_not_written d' s' hnr0 i occ km md hgeti hacc'
          recv_synced_hist := fun d' s' hsy => by
            simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s d d' s').symm] at hsy
            obtain ⟨hrel, iRel, iWait, h1, h2, hR, hW⟩ := inv.recv_synced_hist d' s' hsy
            have hrel' : sendReleased ((Function.update c.pc (sendAgent p s d)
                (stepNext p defaultSyncConfig (sendAgent p s d) pc).cursor) (sendAgent p s' d')) := by
              by_cases h : s' = s ∧ d' = d
              · rcases h with ⟨h1', h2'⟩; subst s'; subst d'; simp only [Function.update_self, hcur]; exact hrelEq.mpr hrel
              · have hne : sendAgent p s' d' ≠ sendAgent p s d := fun heq => h (sendAgent_inj heq)
                rw [Function.update_of_ne hne]; exact hrel
            refine ⟨hrel', iRel, iWait, h1, by simp; omega,
              by rw [getElem?_append_of_lt (by omega)]; exact hR,
              by rw [getElem?_append_of_lt h2]; exact hW⟩
          hist_access := hhistAcc
        }, ?_⟩
        unfold totalBudget
        have hsumRecv : ∀ v, (Finset.univ.sum fun d' : Fin p.W => Finset.univ.sum fun s' : Fin p.W =>
            recvBudget p d' s' ((Function.update c.pc (sendAgent p s d) v) (recvAgent p d' s'))) =
            (Finset.univ.sum fun d' : Fin p.W => Finset.univ.sum fun s' : Fin p.W =>
            recvBudget p d' s' (c.pc (recvAgent p d' s'))) := fun v => by
          apply Finset.sum_congr rfl; intro d' _; apply Finset.sum_congr rfl; intro s' _
          rw [Function.update_of_ne (sendAgent_ne_recvAgent p s d d' s').symm]
        dsimp only; rw [hsumRecv]
        apply Nat.add_lt_add_right
        apply sum_update_lt _ _ s d
        · intro s' d' hne
          have hne' : sendAgent p s' d' ≠ sendAgent p s d := fun heq => by
            obtain ⟨rfl, rfl⟩ := sendAgent_inj heq; tauto
          rw [Function.update_of_ne hne']
        · simp only [Function.update_self, hcur]; exact hbdg
      cases hph with
      | readyLoad k hk =>
        exact mkSendSeg _ (by simp [stepNext, s.isLt, d.isLt, hk, Next.cursor]; rfl)
          (.waitLoad k hk)
          (by rw [atPC]; simp [sendWrittenCount, Params.sendCell, sendAddr])
          (by rw [atPC]; simp [sendReleased])
          (by rw [atPC]; simp [sendBudget, Params.sendCell, sendAddr])
      | readyStore k hk =>
        exact mkSendSeg _ (by simp [stepNext, s.isLt, d.isLt, Next.cursor])
          (.waitStore k hk)
          (by rw [atPC]; simp [sendWrittenCount, Params.recvCell, recvAddr])
          (by rw [atPC]; simp [sendReleased])
          (by rw [atPC]; simp [sendBudget, Params.recvCell, recvAddr])
      | readyRel =>
        exact mkSendSeg _ (by simp [stepNext, defaultSyncConfig, s.isLt, d.isLt, Next.cursor])
          .waitRel
          (by rw [atPC]; simp [sendWrittenCount])
          (by rw [atPC]; simp [sendReleased])
          (by rw [atPC]; simp [sendBudget])
      | readyDone =>
        exact mkSendSeg none rfl .finished
          (by rw [atPC]; simp [sendWrittenCount])
          (by rw [atPC]; simp [sendReleased])
          (by rw [atPC]; simp [sendBudget])
    · -- Receiver segment step
      have hph := inv.recv_phase d s
      rw [atPC] at hph
      have hnoInit : NoInitiates (c.history ++ [.segment (recvAgent p d s) ∅ ∅]) := by
        intro x hx b t hev
        simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact inv.no_init x hx b t hev
        · simp [Occurrence.event?] at hev
      have hhistAcc : ∀ i occ addr k m,
          (c.history ++ [.segment (recvAgent p d s) ∅ ∅])[i]? = some occ → occ.access addr k m →
          AccessClass p (c.history ++ [.segment (recvAgent p d s) ∅ ∅]) i occ addr k m := by
        intro i occ addr k m hi hacc'
        obtain ⟨hlt, hget⟩ := helper_frame_segment (recvAgent p d s) i occ addr k m hi hacc'
        exact (inv.hist_access i occ addr k m hget hacc').append hlt
      have mkRecvSeg : ∀ (cur' : Option (Cursor PC)),
          (stepNext p defaultSyncConfig (recvAgent p d s) pc).cursor = cur' →
          RecvPhase p d s init cur' →
          recvWrittenCount p d s cur' = recvWrittenCount p d s (c.pc (recvAgent p d s)) →
          (recvSynced cur' ↔ recvSynced (c.pc (recvAgent p d s))) →
          (recvReleasedDone cur' ↔ recvReleasedDone (c.pc (recvAgent p d s))) →
          recvBudget p d s cur' < recvBudget p d s (c.pc (recvAgent p d s)) →
          RunInv p init {
            mem := c.mem
            history := c.history ++ [.segment (recvAgent p d s) ∅ ∅]
            pending := c.pending,
            pc := Function.update c.pc (recvAgent p d s)
              ((stepNext p defaultSyncConfig (recvAgent p d s) pc).cursor)
          } ∧ totalBudget p {
            mem := c.mem
            history := c.history ++ [.segment (recvAgent p d s) ∅ ∅]
            pending := c.pending,
            pc := Function.update c.pc (recvAgent p d s)
              ((stepNext p defaultSyncConfig (recvAgent p d s) pc).cursor)
          } < totalBudget p c := by
        intro cur' hcur hph' hwc hsyEq hrdEq hbdg
        refine ⟨{
          pending_empty := inv.pending_empty
          no_init := hnoInit
          send_phase := fun s' d' => by
            simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)]
            exact inv.send_phase s' d'
          recv_phase := fun d' s' => by
            by_cases h : d' = d ∧ s' = s
            · rcases h with ⟨h1', h2'⟩; subst d'; subst s'
              simp only [Function.update_self, hcur]; exact hph'
            · have hne : recvAgent p d' s' ≠ recvAgent p d s := fun heq => h (recvAgent_inj heq)
              simp only [Function.update_of_ne hne]; exact inv.recv_phase d' s'
          other_none := fun b hs hr => by
            simp only [Function.update_of_ne (hr d s)]; exact inv.other_none b hs hr
          frame := inv.frame
          recv_mem := fun s' d' k' hk' hlt' => by
            simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)] at hk'
            exact inv.recv_mem s' d' k' hk' hlt'
          out_mem := fun d' s' k' hk' hlt' => by
            by_cases h : d' = d ∧ s' = s
            · rcases h with ⟨h1', h2'⟩; subst d'; subst s'
              simp only [Function.update_self, hcur, hwc] at hk'
              exact inv.out_mem d s k' hk' hlt'
            · have hne : recvAgent p d' s' ≠ recvAgent p d s := fun heq => h (recvAgent_inj heq)
              simp only [Function.update_of_ne hne] at hk'
              exact inv.out_mem d' s' k' hk' hlt'
          sync_flag_mem := fun d' s' => by
            simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)]
            exact inv.sync_flag_mem d' s'
          done_flag_mem := fun s' d' => by
            by_cases h : d' = d ∧ s' = s
            · rcases h with ⟨h1', h2'⟩; subst d'; subst s'
              simp only [Function.update_self, hcur]
              have := inv.done_flag_mem s d
              by_cases hrd : recvReleasedDone (c.pc (recvAgent p d s))
              · simp [hrd] at this; simp [hrdEq.mpr hrd, this]
              · simp [hrd] at this; simp [show ¬ recvReleasedDone cur' from fun hx => hrd (hrdEq.mp hx), this]
            · have hne : recvAgent p d' s' ≠ recvAgent p d s := fun heq => h (recvAgent_inj heq)
              simp only [Function.update_of_ne hne]; exact inv.done_flag_mem s' d'
          sync_rel_hist := fun d' s' hrel => by
            simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)] at hrel
            obtain ⟨iRel, hlt, hget, hbef, huniq⟩ := inv.sync_rel_hist d' s' hrel
            refine ⟨iRel, by simp; omega, by rw [getElem?_append_of_lt hlt]; exact hget,
              fun i occ hi k' hk' hacc' => ?_, fun i occ km md hi hne' hacc' => ?_⟩
            · obtain ⟨_, hgeti⟩ := helper_frame_segment _ i occ _ _ _ hi hacc'
              exact hbef i occ hgeti k' hk' hacc'
            · obtain ⟨_, hgeti⟩ := helper_frame_segment _ i occ _ _ _ hi hacc'
              exact huniq i occ km md hgeti hne' hacc'
          sync_not_written := fun d' s' hnr i occ km md hi hacc' => by
            obtain ⟨_, hgeti⟩ := helper_frame_segment _ i occ _ _ _ hi hacc'
            simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)] at hnr
            exact inv.sync_not_written d' s' hnr i occ km md hgeti hacc'
          recv_synced_hist := fun d' s' hsy => by
            have hsy0 : recvSynced (c.pc (recvAgent p d' s')) := by
              by_cases h : d' = d ∧ s' = s
              · rcases h with ⟨h1', h2'⟩; subst d'; subst s'; simp only [Function.update_self, hcur] at hsy; exact hsyEq.mp hsy
              · have hne : recvAgent p d' s' ≠ recvAgent p d s := fun heq => h (recvAgent_inj heq)
                simp only [Function.update_of_ne hne] at hsy; exact hsy
            obtain ⟨hrel, iRel, iWait, h1, h2, hR, hW⟩ := inv.recv_synced_hist d' s' hsy0
            refine ⟨by dsimp only; rw [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)]; exact hrel,
              iRel, iWait, h1, by simp; omega,
              by rw [getElem?_append_of_lt (by omega)]; exact hR,
              by rw [getElem?_append_of_lt h2]; exact hW⟩
          hist_access := hhistAcc
        }, ?_⟩
        unfold totalBudget
        have hsumSend : ∀ v, (Finset.univ.sum fun s' : Fin p.W => Finset.univ.sum fun d' : Fin p.W =>
            sendBudget p s' d' ((Function.update c.pc (recvAgent p d s) v) (sendAgent p s' d'))) =
            (Finset.univ.sum fun s' : Fin p.W => Finset.univ.sum fun d' : Fin p.W =>
            sendBudget p s' d' (c.pc (sendAgent p s' d'))) := fun v => by
          apply Finset.sum_congr rfl; intro s' _; apply Finset.sum_congr rfl; intro d' _
          rw [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)]
        dsimp only; rw [hsumSend]
        apply Nat.add_lt_add_left
        apply sum_update_lt _ _ d s
        · intro d' s' hne
          have hne' : recvAgent p d' s' ≠ recvAgent p d s := fun heq => by
            obtain ⟨rfl, rfl⟩ := recvAgent_inj heq; tauto
          rw [Function.update_of_ne hne']
        · simp only [Function.update_self, hcur]; exact hbdg
      cases hph with
      | readyWaitSync =>
        exact mkRecvSeg _ (by simp [stepNext, defaultSyncConfig, d.isLt, s.isLt, Next.cursor]) .waitSync
          (by rw [atPC]; simp [recvWrittenCount, syncFlagAddr])
          (by rw [atPC]; simp [recvSynced, syncFlagAddr])
          (by rw [atPC]; simp [recvReleasedDone, syncFlagAddr])
          (by rw [atPC]; simp [recvBudget, syncFlagAddr])
      | readyLoad k hk =>
        exact mkRecvSeg _ (by simp [stepNext, d.isLt, s.isLt, Next.cursor]; rfl) (.waitLoad k hk)
          (by rw [atPC]; simp [recvWrittenCount, Params.recvCell, recvAddr])
          (by rw [atPC]; simp [recvSynced])
          (by rw [atPC]; simp [recvReleasedDone])
          (by rw [atPC]; simp [recvBudget, Params.recvCell, recvAddr])
      | readyStore k hk =>
        exact mkRecvSeg _ (by simp [stepNext, d.isLt, s.isLt, Next.cursor]) (.waitStore k hk)
          (by rw [atPC]; simp [recvWrittenCount, Params.outCell, outAddr])
          (by rw [atPC]; simp [recvSynced])
          (by rw [atPC]; simp [recvReleasedDone])
          (by rw [atPC]; simp [recvBudget, Params.outCell, outAddr])
      | readyRelDone =>
        exact mkRecvSeg _ (by simp [stepNext, defaultSyncConfig, d.isLt, s.isLt, Next.cursor]) .waitRelDone
          (by rw [atPC]; simp [recvWrittenCount])
          (by rw [atPC]; simp [recvSynced])
          (by rw [atPC]; simp [recvReleasedDone])
          (by rw [atPC]; simp [recvBudget])
      | readyWaitDone =>
        exact mkRecvSeg _ (by simp [stepNext, defaultSyncConfig, d.isLt, s.isLt, Next.cursor]) .waitDone
          (by rw [atPC]; simp [recvWrittenCount, doneFlagAddr])
          (by rw [atPC]; simp [recvSynced, doneFlagAddr])
          (by rw [atPC]; simp [recvReleasedDone, doneFlagAddr])
          (by rw [atPC]; simp [recvBudget, doneFlagAddr])
      | readyDone =>
        exact mkRecvSeg none rfl .finished
          (by rw [atPC]; simp [recvWrittenCount])
          (by rw [atPC]; simp [recvSynced])
          (by rw [atPC]; simp [recvReleasedDone])
          (by rw [atPC]; simp [recvBudget])
  | @fire a h tail k mFinal values atPC owned events =>
    rcases inv.agent_cases atPC with ⟨s, d, rfl⟩ | ⟨d, s, rfl⟩
    · -- Sender fire step
      have hph := inv.send_phase s d
      rw [atPC] at hph
      cases hph with
      | waitLoad idx hk =>
        cases events with
        | cons _ _ _ fire rest =>
          cases rest with
          | nil =>
            cases fire with
            | load =>
              have hval : c.mem.cell (p.sendCell s d idx) = init.cell (p.sendCell s d idx) :=
                inv.frame _ (sendAddr_not_touched p s _)
              have hnext : (some (.ready (.sendStore s.val d.val idx (c.mem.cell (p.sendCell s d idx)))) : Option (Cursor PC)) =
                  some (.ready (.sendStore s.val d.val idx (init.cell (p.sendCell s d idx)))) := by
                rw [hval]
              have hnoNewAcc : ∀ addr km md,
                  (Occurrence.issued (sendAgent p s d)
                    ⟨sendAgent p s d, .access .load (p.sendCell s d idx) .plain, .noValue⟩).access addr km md →
                  addr = p.sendCell s d idx ∧ km = .load ∧ md = .plain := by
                intro addr km md hacc'
                simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc'
                exact ⟨hacc'.2.1, hacc'.1, hacc'.2.2⟩
              refine ⟨{
                pending_empty := inv.pending_empty
                no_init := fun x hx b t hev => by
                  simp only [List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact inv.no_init x hx b t hev
                  · simp [Occurrence.event?] at hev
                send_phase := fun s' d' => by
                  by_cases heq : s' = s ∧ d' = d
                  · rcases heq with ⟨h1', h2'⟩; subst s'; subst d'
                    simp only [Function.update_self, hnext]; exact .readyStore idx hk
                  · have hne : sendAgent p s' d' ≠ sendAgent p s d := fun h0 => heq (sendAgent_inj h0)
                    simp only [Function.update_of_ne hne]; exact inv.send_phase s' d'
                recv_phase := fun d' s' => by
                  simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s d d' s').symm]
                  exact inv.recv_phase d' s'
                other_none := fun b hs hr => by
                  simp only [Function.update_of_ne (hs s d)]; exact inv.other_none b hs hr
                frame := inv.frame
                recv_mem := fun s' d' k' hk' hlt' => by
                  by_cases heq : s' = s ∧ d' = d
                  · rcases heq with ⟨h1', h2'⟩; subst s'; subst d'
                    simp only [Function.update_self, hnext, sendWrittenCount] at hk'
                    exact inv.recv_mem s d k' (by rw [atPC]; simpa [sendWrittenCount, Params.sendCell, sendAddr] using hk') hlt'
                  · have hne : sendAgent p s' d' ≠ sendAgent p s d := fun h0 => heq (sendAgent_inj h0)
                    simp only [Function.update_of_ne hne] at hk'
                    exact inv.recv_mem s' d' k' hk' hlt'
                out_mem := fun d' s' k' hk' hlt' => by
                  simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s d d' s').symm] at hk'
                  exact inv.out_mem d' s' k' hk' hlt'
                sync_flag_mem := fun d' s' => by
                  by_cases heq : s' = s ∧ d' = d
                  · rcases heq with ⟨h1', h2'⟩; subst s'; subst d'
                    have h1 : ¬ sendReleased (c.pc (sendAgent p s d)) := by rw [atPC]; simp [sendReleased]
                    have := inv.sync_flag_mem d s; simp [h1] at this
                    simp [Function.update_self, hnext, sendReleased, this]
                  · have hne : sendAgent p s' d' ≠ sendAgent p s d := fun h0 => heq (sendAgent_inj h0)
                    simp only [Function.update_of_ne hne]; exact inv.sync_flag_mem d' s'
                done_flag_mem := fun s' d' => by
                  simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s d d' s').symm]
                  exact inv.done_flag_mem s' d'
                sync_rel_hist := fun d' s' hrel => by
                  by_cases heq : s' = s ∧ d' = d
                  · rcases heq with ⟨h1', h2'⟩; subst s'; subst d'; simp [Function.update_self, hnext, sendReleased] at hrel
                  · have hne : sendAgent p s' d' ≠ sendAgent p s d := fun h0 => heq (sendAgent_inj h0)
                    simp only [Function.update_of_ne hne] at hrel
                    obtain ⟨iRel, hlt, hget, hbef, huniq⟩ := inv.sync_rel_hist d' s' hrel
                    refine ⟨iRel, by simp; omega, by rw [getElem?_append_of_lt hlt]; exact hget,
                      fun i occ hi k' hk' hacc' => ?_, fun i occ km md hi hne' hacc' => ?_⟩
                    · rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
                      · exact hbef i occ hgeti k' hk' hacc'
                      · obtain ⟨_, hkm, _⟩ := hnoNewAcc _ _ _ hacc'; cases hkm
                    · rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
                      · exact huniq i occ km md hgeti hne' hacc'
                      · obtain ⟨_, rfl, _⟩ := hnoNewAcc _ _ _ hacc'; rfl
                sync_not_written := fun d' s' hnr i occ km md hi hacc' => by
                  rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
                  · by_cases heq : s' = s ∧ d' = d
                    · rcases heq with ⟨h1', h2'⟩; subst s'; subst d'
                      exact inv.sync_not_written d s (by rw [atPC]; simp [sendReleased]) i occ km md hgeti hacc'
                    · have hne : sendAgent p s' d' ≠ sendAgent p s d := fun h0 => heq (sendAgent_inj h0)
                      simp only [Function.update_of_ne hne] at hnr
                      exact inv.sync_not_written d' s' hnr i occ km md hgeti hacc'
                  · obtain ⟨_, rfl, _⟩ := hnoNewAcc _ _ _ hacc'; rfl
                recv_synced_hist := fun d' s' hsy => by
                  simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s d d' s').symm] at hsy
                  obtain ⟨hrel, iRel, iWait, h1, h2, hR, hW⟩ := inv.recv_synced_hist d' s' hsy
                  have hne : sendAgent p s' d' ≠ sendAgent p s d := by
                    intro h0; obtain ⟨rfl, rfl⟩ := sendAgent_inj h0; rw [atPC] at hrel; simp [sendReleased] at hrel
                  refine ⟨by dsimp only; rw [Function.update_of_ne hne]; exact hrel, iRel, iWait, h1, by simp; omega,
                    by rw [getElem?_append_of_lt (by omega)]; exact hR,
                    by rw [getElem?_append_of_lt h2]; exact hW⟩
                hist_access := fun i occ addr km md hi hacc' => by
                  rcases getElem?_append_cases hi with ⟨hlt, hgeti⟩ | ⟨_, rfl⟩
                  · exact (inv.hist_access i occ addr km md hgeti hacc').append hlt
                  · obtain ⟨rfl, rfl, rfl⟩ := hnoNewAcc _ _ _ hacc'
                    exact .sendRead s (p.sendOffset s d * p.H + idx) rfl rfl rfl
              }, ?_⟩
              unfold totalBudget
              have hsumRecv : ∀ v, (Finset.univ.sum fun d' : Fin p.W => Finset.univ.sum fun s' : Fin p.W =>
                  recvBudget p d' s' ((Function.update c.pc (sendAgent p s d) v) (recvAgent p d' s'))) =
                  (Finset.univ.sum fun d' : Fin p.W => Finset.univ.sum fun s' : Fin p.W =>
                  recvBudget p d' s' (c.pc (recvAgent p d' s'))) := fun v => by
                apply Finset.sum_congr rfl; intro d' _; apply Finset.sum_congr rfl; intro s' _
                rw [Function.update_of_ne (sendAgent_ne_recvAgent p s d d' s').symm]
              dsimp only; rw [hsumRecv]
              apply Nat.add_lt_add_right
              apply sum_update_lt _ _ s d
              · intro s' d' hne
                have hne' : sendAgent p s' d' ≠ sendAgent p s d := fun h0 => by
                  obtain ⟨rfl, rfl⟩ := sendAgent_inj h0; tauto
                rw [Function.update_of_ne hne']
              · rw [Function.update_self, hnext, atPC]; simp [sendBudget, Params.sendCell, sendAddr]
      | waitStore idx hk =>
        cases events with
        | cons _ _ _ fire rest =>
          cases rest with
          | nil =>
            cases fire with
            | store =>
              have hnoNewAcc : ∀ addr km md,
                  (Occurrence.issued (sendAgent p s d)
                    ⟨sendAgent p s d, .access .store (p.recvCell s d idx) .plain,
                      .store (init.cell (p.sendCell s d idx))⟩).access addr km md →
                  addr = p.recvCell s d idx ∧ km = .store ∧ md = .plain := by
                intro addr km md hacc'
                simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc'
                exact ⟨hacc'.2.1, hacc'.1, hacc'.2.2⟩
              have hnextPhase : SendPhase p s d init
                  (some (.ready (if idx + 1 < p.count s d * p.H then .sendLoad s.val d.val (idx + 1)
                    else .sendRelease s.val d.val))) := by
                split
                · rename_i hlt; exact .readyLoad (idx + 1) hlt
                · exact .readyRel
              have hnextNR : ¬ sendReleased
                  (some (.ready (if idx + 1 < p.count s d * p.H then .sendLoad s.val d.val (idx + 1)
                    else .sendRelease s.val d.val))) := by
                split <;> simp [sendReleased]
              have hnextWC : sendWrittenCount p s d
                  (some (.ready (if idx + 1 < p.count s d * p.H then .sendLoad s.val d.val (idx + 1)
                    else .sendRelease s.val d.val))) = idx + 1 := by
                split
                · rfl
                · simp only [sendWrittenCount]; omega
              have hnextBdg : sendBudget p s d
                  (some (.ready (if idx + 1 < p.count s d * p.H then .sendLoad s.val d.val (idx + 1)
                    else .sendRelease s.val d.val))) < sendBudget p s d (c.pc (sendAgent p s d)) := by
                by_cases hlt : idx + 1 < p.count s d * p.H <;>
                  (simp [hlt, atPC, sendBudget, Params.recvCell, recvAddr]; omega)
              refine ⟨{
                pending_empty := inv.pending_empty
                no_init := fun x hx b t hev => by
                  simp only [List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact inv.no_init x hx b t hev
                  · simp [Occurrence.event?] at hev
                send_phase := fun s' d' => by
                  by_cases heq : s' = s ∧ d' = d
                  · rcases heq with ⟨h1', h2'⟩; subst s'; subst d'; simp only [Function.update_self]; exact hnextPhase
                  · have hne : sendAgent p s' d' ≠ sendAgent p s d := fun h0 => heq (sendAgent_inj h0)
                    simp only [Function.update_of_ne hne]; exact inv.send_phase s' d'
                recv_phase := fun d' s' => by
                  simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s d d' s').symm]
                  exact inv.recv_phase d' s'
                other_none := fun b hs hr => by
                  simp only [Function.update_of_ne (hs s d)]; exact inv.other_none b hs hr
                frame := fun addr hnt => by
                  have hne : addr ≠ p.recvCell s d idx := fun h0 =>
                    hnt (Or.inl ⟨s, d, idx, hk, h0⟩)
                  dsimp only [launch, launchCfg]; rw [w.read_other _ _ _ _ hne]
                  exact inv.frame addr hnt
                recv_mem := fun s' d' k' hk' hlt' => by
                  by_cases heq : s' = s ∧ d' = d
                  · rcases heq with ⟨h1', h2'⟩; subst s'; subst d'
                    simp only [Function.update_self, hnextWC] at hk'
                    by_cases hkk : k' = idx
                    · subst hkk; dsimp only [launch, launchCfg]; exact w.read_same _ _ _
                    · have hne : p.recvCell s d k' ≠ p.recvCell s d idx := fun h0 =>
                        hkk (p.recvCell_inj cap hlt' hk h0).2.2
                      dsimp only [launch, launchCfg]; rw [w.read_other _ _ _ _ hne]
                      exact inv.recv_mem s d k' (by rw [atPC]; simp [sendWrittenCount, Params.recvCell, recvAddr]; omega) hlt'
                  · have hneA : sendAgent p s' d' ≠ sendAgent p s d := fun h0 => heq (sendAgent_inj h0)
                    simp only [Function.update_of_ne hneA] at hk'
                    have hne : p.recvCell s' d' k' ≠ p.recvCell s d idx := fun h0 => by
                      obtain ⟨rfl, rfl, _⟩ := p.recvCell_inj cap hlt' hk h0; exact heq ⟨rfl, rfl⟩
                    dsimp only [launch, launchCfg]; rw [w.read_other _ _ _ _ hne]
                    exact inv.recv_mem s' d' k' hk' hlt'
                out_mem := fun d' s' k' hk' hlt' => by
                  simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s d d' s').symm] at hk'
                  have hne : p.outCell d' s' k' ≠ p.recvCell s d idx := fun h0 => by
                    have := congrArg Addr.region h0; simp [Params.outCell, outAddr, Params.recvCell, recvAddr] at this
                  dsimp only [launch, launchCfg]; rw [w.read_other _ _ _ _ hne]
                  exact inv.out_mem d' s' k' hk' hlt'
                sync_flag_mem := fun d' s' => by
                  have hne : syncFlagAddr d' s' ≠ p.recvCell s d idx := fun h0 => by
                    have := congrArg Addr.region h0; simp [syncFlagAddr, Params.recvCell, recvAddr] at this
                  dsimp only [launch, launchCfg]; rw [w.read_other _ _ _ _ hne]
                  by_cases heq : s' = s ∧ d' = d
                  · rcases heq with ⟨h1', h2'⟩; subst s'; subst d'
                    have h1 : ¬ sendReleased (c.pc (sendAgent p s d)) := by rw [atPC]; simp [sendReleased]
                    have := inv.sync_flag_mem d s; simp [h1] at this
                    simp [Function.update_self, hnextNR, this]
                  · have hneA : sendAgent p s' d' ≠ sendAgent p s d := fun h0 => heq (sendAgent_inj h0)
                    simp only [Function.update_of_ne hneA]; exact inv.sync_flag_mem d' s'
                done_flag_mem := fun s' d' => by
                  have hne : doneFlagAddr s' d' ≠ p.recvCell s d idx := fun h0 => by
                    have := congrArg Addr.region h0; simp [doneFlagAddr, Params.recvCell, recvAddr] at this
                  dsimp only [launch, launchCfg]; rw [w.read_other _ _ _ _ hne]
                  simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s d d' s').symm]
                  exact inv.done_flag_mem s' d'
                sync_rel_hist := fun d' s' hrel => by
                  by_cases heq : s' = s ∧ d' = d
                  · rcases heq with ⟨h1', h2'⟩; subst s'; subst d'; simp only [Function.update_self] at hrel; exact (hnextNR hrel).elim
                  · have hneA : sendAgent p s' d' ≠ sendAgent p s d := fun h0 => heq (sendAgent_inj h0)
                    simp only [Function.update_of_ne hneA] at hrel
                    obtain ⟨iRel, hlt, hget, hbef, huniq⟩ := inv.sync_rel_hist d' s' hrel
                    refine ⟨iRel, by simp; omega, by rw [getElem?_append_of_lt hlt]; exact hget,
                      fun i occ hi k' hk' hacc' => ?_, fun i occ km md hi hne' hacc' => ?_⟩
                    · rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
                      · exact hbef i occ hgeti k' hk' hacc'
                      · obtain ⟨haddr, _, _⟩ := hnoNewAcc _ _ _ hacc'
                        obtain ⟨rfl, rfl, _⟩ := p.recvCell_inj cap hk' hk haddr
                        exact (heq ⟨rfl, rfl⟩).elim
                    · rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
                      · exact huniq i occ km md hgeti hne' hacc'
                      · obtain ⟨haddr, _, _⟩ := hnoNewAcc _ _ _ hacc'
                        have := congrArg Addr.region haddr; simp [syncFlagAddr, Params.recvCell, recvAddr] at this
                sync_not_written := fun d' s' hnr i occ km md hi hacc' => by
                  rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
                  · by_cases heq : s' = s ∧ d' = d
                    · rcases heq with ⟨h1', h2'⟩; subst s'; subst d'
                      exact inv.sync_not_written d s (by rw [atPC]; simp [sendReleased]) i occ km md hgeti hacc'
                    · have hneA : sendAgent p s' d' ≠ sendAgent p s d := fun h0 => heq (sendAgent_inj h0)
                      simp only [Function.update_of_ne hneA] at hnr
                      exact inv.sync_not_written d' s' hnr i occ km md hgeti hacc'
                  · obtain ⟨haddr, _, _⟩ := hnoNewAcc _ _ _ hacc'
                    have := congrArg Addr.region haddr; simp [syncFlagAddr, Params.recvCell, recvAddr] at this
                recv_synced_hist := fun d' s' hsy => by
                  simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s d d' s').symm] at hsy
                  obtain ⟨hrel, iRel, iWait, h1, h2, hR, hW⟩ := inv.recv_synced_hist d' s' hsy
                  have hneA : sendAgent p s' d' ≠ sendAgent p s d := by
                    intro h0; obtain ⟨rfl, rfl⟩ := sendAgent_inj h0; rw [atPC] at hrel; simp [sendReleased] at hrel
                  refine ⟨by dsimp only; rw [Function.update_of_ne hneA]; exact hrel, iRel, iWait, h1, by simp; omega,
                    by rw [getElem?_append_of_lt (by omega)]; exact hR,
                    by rw [getElem?_append_of_lt h2]; exact hW⟩
                hist_access := fun i occ addr km md hi hacc' => by
                  rcases getElem?_append_cases hi with ⟨hlt, hgeti⟩ | ⟨_, rfl⟩
                  · exact (inv.hist_access i occ addr km md hgeti hacc').append hlt
                  · obtain ⟨rfl, rfl, rfl⟩ := hnoNewAcc _ _ _ hacc'
                    exact .recvWrite s d idx hk rfl rfl rfl rfl
              }, ?_⟩
              unfold totalBudget
              have hsumRecv : ∀ v, (Finset.univ.sum fun d' : Fin p.W => Finset.univ.sum fun s' : Fin p.W =>
                  recvBudget p d' s' ((Function.update c.pc (sendAgent p s d) v) (recvAgent p d' s'))) =
                  (Finset.univ.sum fun d' : Fin p.W => Finset.univ.sum fun s' : Fin p.W =>
                  recvBudget p d' s' (c.pc (recvAgent p d' s'))) := fun v => by
                apply Finset.sum_congr rfl; intro d' _; apply Finset.sum_congr rfl; intro s' _
                rw [Function.update_of_ne (sendAgent_ne_recvAgent p s d d' s').symm]
              dsimp only; rw [hsumRecv]
              apply Nat.add_lt_add_right
              apply sum_update_lt _ _ s d
              · intro s' d' hne
                have hne' : sendAgent p s' d' ≠ sendAgent p s d := fun h0 => by
                  obtain ⟨rfl, rfl⟩ := sendAgent_inj h0; tauto
                rw [Function.update_of_ne hne']
              · rw [Function.update_self]; exact hnextBdg
      | waitRel =>
        cases events with
        | cons _ _ _ fire rest =>
          cases rest with
          | nil =>
            cases fire with
            | store =>
              have hnoNewAcc : ∀ addr km md,
                  (Occurrence.issued (sendAgent p s d)
                    ⟨sendAgent p s d, .access .store (syncFlagAddr d s) (.atomic .sys .release),
                      .store (.of .nat 1)⟩).access addr km md →
                  addr = syncFlagAddr d s ∧ km = .store ∧ md = .atomic .sys .release := by
                intro addr km md hacc'
                simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc'
                exact ⟨hacc'.2.1, hacc'.1, hacc'.2.2⟩
              refine ⟨{
                pending_empty := inv.pending_empty
                no_init := fun x hx b t hev => by
                  simp only [List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact inv.no_init x hx b t hev
                  · simp [Occurrence.event?] at hev
                send_phase := fun s' d' => by
                  by_cases heq : s' = s ∧ d' = d
                  · rcases heq with ⟨h1', h2'⟩; subst s'; subst d'; simp only [Function.update_self]; exact .readyDone
                  · have hne : sendAgent p s' d' ≠ sendAgent p s d := fun h0 => heq (sendAgent_inj h0)
                    simp only [Function.update_of_ne hne]; exact inv.send_phase s' d'
                recv_phase := fun d' s' => by
                  simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s d d' s').symm]
                  exact inv.recv_phase d' s'
                other_none := fun b hs hr => by
                  simp only [Function.update_of_ne (hs s d)]; exact inv.other_none b hs hr
                frame := fun addr hnt => by
                  have hne : addr ≠ syncFlagAddr d s := fun h0 => hnt (Or.inr (Or.inr (Or.inl ⟨d, s, h0⟩)))
                  dsimp only [launch, launchCfg]; rw [w.read_other _ _ _ _ hne]; exact inv.frame addr hnt
                recv_mem := fun s' d' k' hk' hlt' => by
                  have hne : p.recvCell s' d' k' ≠ syncFlagAddr d s := fun h0 => by
                    have := congrArg Addr.region h0; simp [Params.recvCell, recvAddr, syncFlagAddr] at this
                  dsimp only [launch, launchCfg]; rw [w.read_other _ _ _ _ hne]
                  by_cases heq : s' = s ∧ d' = d
                  · rcases heq with ⟨h1', h2'⟩; subst s'; subst d'
                    exact inv.recv_mem s d k' (by rw [atPC]; simpa [sendWrittenCount] using hlt') hlt'
                  · have hneA : sendAgent p s' d' ≠ sendAgent p s d := fun h0 => heq (sendAgent_inj h0)
                    simp only [Function.update_of_ne hneA] at hk'
                    exact inv.recv_mem s' d' k' hk' hlt'
                out_mem := fun d' s' k' hk' hlt' => by
                  have hne : p.outCell d' s' k' ≠ syncFlagAddr d s := fun h0 => by
                    have := congrArg Addr.region h0; simp [Params.outCell, outAddr, syncFlagAddr] at this
                  dsimp only [launch, launchCfg]; rw [w.read_other _ _ _ _ hne]
                  simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s d d' s').symm] at hk'
                  exact inv.out_mem d' s' k' hk' hlt'
                sync_flag_mem := fun d' s' => by
                  by_cases heq : s' = s ∧ d' = d
                  · rcases heq with ⟨h1', h2'⟩; subst s'; subst d'
                    simp only [Function.update_self, sendReleased, true_or, ↓reduceIte]
                    dsimp only [launch, launchCfg]; exact w.read_same _ _ _
                  · have hneA : sendAgent p s' d' ≠ sendAgent p s d := fun h0 => heq (sendAgent_inj h0)
                    have hneAddr : syncFlagAddr d' s' ≠ syncFlagAddr d s := fun h0 => by
                      obtain ⟨rfl, rfl⟩ := syncFlagAddr_inj h0; exact heq ⟨rfl, rfl⟩
                    simp only [launch, launchCfg, Function.update_of_ne hneA, w.read_other _ _ _ _ hneAddr]
                    exact inv.sync_flag_mem d' s'
                done_flag_mem := fun s' d' => by
                  have hne : doneFlagAddr s' d' ≠ syncFlagAddr d s := fun h0 => by
                    have := congrArg Addr.region h0; simp [doneFlagAddr, syncFlagAddr] at this
                  dsimp only [launch, launchCfg]; rw [w.read_other _ _ _ _ hne]
                  simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s d d' s').symm]
                  exact inv.done_flag_mem s' d'
                sync_rel_hist := fun d' s' hrel => by
                  by_cases heq : s' = s ∧ d' = d
                  · rcases heq with ⟨h1', h2'⟩; subst s'; subst d'
                    refine ⟨c.history.length, by simp, getElem?_append_last _ _,
                      fun i occ hi k' hk' hacc' => ?_, fun i occ km md hi hne' hacc' => ?_⟩
                    · rcases getElem?_append_cases hi with ⟨hlt, _⟩ | ⟨_, rfl⟩
                      · exact hlt
                      · obtain ⟨haddr, _, _⟩ := hnoNewAcc _ _ _ hacc'
                        have := congrArg Addr.region haddr; simp [syncFlagAddr, Params.recvCell, recvAddr] at this
                    · rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨heqi, _⟩
                      · exact inv.sync_not_written d s (by rw [atPC]; simp [sendReleased]) i occ km md hgeti hacc'
                      · exact (hne' heqi).elim
                  · have hneA : sendAgent p s' d' ≠ sendAgent p s d := fun h0 => heq (sendAgent_inj h0)
                    simp only [Function.update_of_ne hneA] at hrel
                    obtain ⟨iRel, hlt, hget, hbef, huniq⟩ := inv.sync_rel_hist d' s' hrel
                    refine ⟨iRel, by simp; omega, by rw [getElem?_append_of_lt hlt]; exact hget,
                      fun i occ hi k' hk' hacc' => ?_, fun i occ km md hi hne' hacc' => ?_⟩
                    · rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
                      · exact hbef i occ hgeti k' hk' hacc'
                      · obtain ⟨haddr, _, _⟩ := hnoNewAcc _ _ _ hacc'
                        have := congrArg Addr.region haddr; simp [syncFlagAddr, Params.recvCell, recvAddr] at this
                    · rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
                      · exact huniq i occ km md hgeti hne' hacc'
                      · obtain ⟨haddr, _, _⟩ := hnoNewAcc _ _ _ hacc'
                        obtain ⟨rfl, rfl⟩ := syncFlagAddr_inj haddr
                        exact (heq ⟨rfl, rfl⟩).elim
                sync_not_written := fun d' s' hnr i occ km md hi hacc' => by
                  rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
                  · by_cases heq : s' = s ∧ d' = d
                    · rcases heq with ⟨h1', h2'⟩; subst s'; subst d'; simp [Function.update_self, sendReleased] at hnr
                    · have hneA : sendAgent p s' d' ≠ sendAgent p s d := fun h0 => heq (sendAgent_inj h0)
                      simp only [Function.update_of_ne hneA] at hnr
                      exact inv.sync_not_written d' s' hnr i occ km md hgeti hacc'
                  · obtain ⟨haddr, _, _⟩ := hnoNewAcc _ _ _ hacc'
                    obtain ⟨rfl, rfl⟩ := syncFlagAddr_inj haddr
                    simp [Function.update_self, sendReleased] at hnr
                recv_synced_hist := fun d' s' hsy => by
                  simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s d d' s').symm] at hsy
                  obtain ⟨hrel, iRel, iWait, h1, h2, hR, hW⟩ := inv.recv_synced_hist d' s' hsy
                  have hrel' : sendReleased ((Function.update c.pc (sendAgent p s d) (some (.ready .done)))
                      (sendAgent p s' d')) := by
                    by_cases heq : s' = s ∧ d' = d
                    · rcases heq with ⟨h1', h2'⟩; subst s'; subst d'; simp [sendReleased]
                    · have hneA : sendAgent p s' d' ≠ sendAgent p s d := fun h0 => heq (sendAgent_inj h0)
                      rw [Function.update_of_ne hneA]; exact hrel
                  refine ⟨hrel', iRel, iWait, h1, by simp; omega,
                    by rw [getElem?_append_of_lt (by omega)]; exact hR,
                    by rw [getElem?_append_of_lt h2]; exact hW⟩
                hist_access := fun i occ addr km md hi hacc' => by
                  rcases getElem?_append_cases hi with ⟨hlt, hgeti⟩ | ⟨_, rfl⟩
                  · exact (inv.hist_access i occ addr km md hgeti hacc').append hlt
                  · obtain ⟨rfl, rfl, rfl⟩ := hnoNewAcc _ _ _ hacc'
                    exact .syncFlag d s rfl rfl
              }, ?_⟩
              unfold totalBudget
              have hsumRecv : ∀ v, (Finset.univ.sum fun d' : Fin p.W => Finset.univ.sum fun s' : Fin p.W =>
                  recvBudget p d' s' ((Function.update c.pc (sendAgent p s d) v) (recvAgent p d' s'))) =
                  (Finset.univ.sum fun d' : Fin p.W => Finset.univ.sum fun s' : Fin p.W =>
                  recvBudget p d' s' (c.pc (recvAgent p d' s'))) := fun v => by
                apply Finset.sum_congr rfl; intro d' _; apply Finset.sum_congr rfl; intro s' _
                rw [Function.update_of_ne (sendAgent_ne_recvAgent p s d d' s').symm]
              dsimp only; rw [hsumRecv]
              apply Nat.add_lt_add_right
              apply sum_update_lt _ _ s d
              · intro s' d' hne
                have hne' : sendAgent p s' d' ≠ sendAgent p s d := fun h0 => by
                  obtain ⟨rfl, rfl⟩ := sendAgent_inj h0; tauto
                rw [Function.update_of_ne hne']
              · rw [Function.update_self, atPC]; simp [sendBudget]
    · -- Receiver fire step
      have hph := inv.recv_phase d s
      rw [atPC] at hph
      cases hph with
      | waitSync =>
        cases events with
        | cons _ _ _ fire rest =>
          cases rest with
          | nil =>
            cases fire with
            | wait _ _ _ _ _ old hread henb =>
              simp only [Cmp.holds] at henb
              subst henb
              have hrel : sendReleased (c.pc (sendAgent p s d)) := by
                by_contra hnr
                have hzero := inv.sync_flag_mem d s
                simp [hnr] at hzero
                simp only [Machine.count?] at hread; rw [hzero] at hread; simp [MemCell.readAs, MemCell.of] at hread
              obtain ⟨iRel, hltRel, hAtRel, _, _⟩ := inv.sync_rel_hist d s hrel
              have hnoNewAcc : ∀ addr km md,
                  (Occurrence.issued (recvAgent p d s)
                    ⟨recvAgent p d s, .wait (.word (syncFlagAddr d s)) .eq 1 (.atomic .sys .acquire),
                      .noValue⟩).access addr km md →
                  addr = syncFlagAddr d s ∧ km = .load ∧ md = .atomic .sys .acquire := by
                intro addr km md hacc'
                simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc'
                exact ⟨hacc'.2.1, hacc'.1, hacc'.2.2⟩
              have hnextPhase : RecvPhase p d s init
                  (some (.ready (if 0 < p.count s d * p.H then .recvLoad d.val s.val 0
                    else .recvReleaseDone d.val s.val))) := by
                split
                · rename_i hpos; exact .readyLoad 0 hpos
                · exact .readyRelDone
              have hnextWC : recvWrittenCount p d s
                  (some (.ready (if 0 < p.count s d * p.H then .recvLoad d.val s.val 0
                    else .recvReleaseDone d.val s.val))) = 0 := by
                split
                · rfl
                · simp only [recvWrittenCount]; omega
              have hnextNRD : ¬ recvReleasedDone
                  (some (.ready (if 0 < p.count s d * p.H then .recvLoad d.val s.val 0
                    else .recvReleaseDone d.val s.val))) := by
                split <;> simp [recvReleasedDone]
              have hnextBdg : recvBudget p d s
                  (some (.ready (if 0 < p.count s d * p.H then .recvLoad d.val s.val 0
                    else .recvReleaseDone d.val s.val))) < recvBudget p d s (c.pc (recvAgent p d s)) := by
                by_cases hpos : 0 < p.count s d * p.H <;>
                  simp [hpos, atPC, recvBudget, syncFlagAddr]
              refine ⟨{
                pending_empty := inv.pending_empty
                no_init := fun x hx b t hev => by
                  simp only [List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact inv.no_init x hx b t hev
                  · simp [Occurrence.event?] at hev
                send_phase := fun s' d' => by
                  simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)]
                  exact inv.send_phase s' d'
                recv_phase := fun d' s' => by
                  by_cases heq : d' = d ∧ s' = s
                  · rcases heq with ⟨h1', h2'⟩; subst d'; subst s'; simp only [Function.update_self]; exact hnextPhase
                  · have hne : recvAgent p d' s' ≠ recvAgent p d s := fun h0 => heq (recvAgent_inj h0)
                    simp only [Function.update_of_ne hne]; exact inv.recv_phase d' s'
                other_none := fun b hs hr => by
                  simp only [Function.update_of_ne (hr d s)]; exact inv.other_none b hs hr
                frame := inv.frame
                recv_mem := fun s' d' k' hk' hlt' => by
                  simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)] at hk'
                  exact inv.recv_mem s' d' k' hk' hlt'
                out_mem := fun d' s' k' hk' hlt' => by
                  by_cases heq : d' = d ∧ s' = s
                  · rcases heq with ⟨h1', h2'⟩; subst d'; subst s'
                    simp only [Function.update_self, hnextWC] at hk'; omega
                  · have hne : recvAgent p d' s' ≠ recvAgent p d s := fun h0 => heq (recvAgent_inj h0)
                    simp only [Function.update_of_ne hne] at hk'
                    exact inv.out_mem d' s' k' hk' hlt'
                sync_flag_mem := fun d' s' => by
                  simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)]
                  exact inv.sync_flag_mem d' s'
                done_flag_mem := fun s' d' => by
                  by_cases heq : d' = d ∧ s' = s
                  · rcases heq with ⟨h1', h2'⟩; subst d'; subst s'
                    have h1 : ¬ recvReleasedDone (c.pc (recvAgent p d s)) := by
                      rw [atPC]; simp [recvReleasedDone, syncFlagAddr]
                    have := inv.done_flag_mem s d; simp [h1] at this
                    simp only [Function.update_self]; rw [if_neg hnextNRD]; exact this
                  · have hne : recvAgent p d' s' ≠ recvAgent p d s := fun h0 => heq (recvAgent_inj h0)
                    simp only [Function.update_of_ne hne]; exact inv.done_flag_mem s' d'
                sync_rel_hist := fun d' s' hrel' => by
                  simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)] at hrel'
                  obtain ⟨iR, hlt, hget, hbef, huniq⟩ := inv.sync_rel_hist d' s' hrel'
                  refine ⟨iR, by simp; omega, by rw [getElem?_append_of_lt hlt]; exact hget,
                    fun i occ hi k' hk' hacc' => ?_, fun i occ km md hi hne' hacc' => ?_⟩
                  · rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
                    · exact hbef i occ hgeti k' hk' hacc'
                    · obtain ⟨_, hkm, _⟩ := hnoNewAcc _ _ _ hacc'; cases hkm
                  · rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
                    · exact huniq i occ km md hgeti hne' hacc'
                    · obtain ⟨_, rfl, _⟩ := hnoNewAcc _ _ _ hacc'; rfl
                sync_not_written := fun d' s' hnr i occ km md hi hacc' => by
                  rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
                  · simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)] at hnr
                    exact inv.sync_not_written d' s' hnr i occ km md hgeti hacc'
                  · obtain ⟨_, rfl, _⟩ := hnoNewAcc _ _ _ hacc'; rfl
                recv_synced_hist := fun d' s' hsy => by
                  by_cases heq : d' = d ∧ s' = s
                  · rcases heq with ⟨h1', h2'⟩; subst d'; subst s'
                    refine ⟨by dsimp only; rw [Function.update_of_ne (sendAgent_ne_recvAgent p s d d s)]; exact hrel,
                      iRel, c.history.length, hltRel, by simp,
                      by rw [getElem?_append_of_lt hltRel]; exact hAtRel,
                      getElem?_append_last _ _⟩
                  · have hne : recvAgent p d' s' ≠ recvAgent p d s := fun h0 => heq (recvAgent_inj h0)
                    simp only [Function.update_of_ne hne] at hsy
                    obtain ⟨hrel', iR, iW, h1, h2, hR, hW⟩ := inv.recv_synced_hist d' s' hsy
                    refine ⟨by dsimp only; rw [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)]; exact hrel',
                      iR, iW, h1, by simp; omega,
                      by rw [getElem?_append_of_lt (by omega)]; exact hR,
                      by rw [getElem?_append_of_lt h2]; exact hW⟩
                hist_access := fun i occ addr km md hi hacc' => by
                  rcases getElem?_append_cases hi with ⟨hlt, hgeti⟩ | ⟨_, rfl⟩
                  · exact (inv.hist_access i occ addr km md hgeti hacc').append hlt
                  · obtain ⟨rfl, rfl, rfl⟩ := hnoNewAcc _ _ _ hacc'
                    exact .syncFlag d s rfl rfl
              }, ?_⟩
              unfold totalBudget
              have hsumSend : ∀ v, (Finset.univ.sum fun s' : Fin p.W => Finset.univ.sum fun d' : Fin p.W =>
                  sendBudget p s' d' ((Function.update c.pc (recvAgent p d s) v) (sendAgent p s' d'))) =
                  (Finset.univ.sum fun s' : Fin p.W => Finset.univ.sum fun d' : Fin p.W =>
                  sendBudget p s' d' (c.pc (sendAgent p s' d'))) := fun v => by
                apply Finset.sum_congr rfl; intro s' _; apply Finset.sum_congr rfl; intro d' _
                rw [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)]
              dsimp only; rw [hsumSend]
              apply Nat.add_lt_add_left
              apply sum_update_lt _ _ d s
              · intro d' s' hne
                have hne' : recvAgent p d' s' ≠ recvAgent p d s := fun h0 => by
                  obtain ⟨rfl, rfl⟩ := recvAgent_inj h0; tauto
                rw [Function.update_of_ne hne']
              · rw [Function.update_self]; exact hnextBdg
      | waitLoad idx hk =>
        cases events with
        | cons _ _ _ fire rest =>
          cases rest with
          | nil =>
            cases fire with
            | load =>
              have hsy : recvSynced (c.pc (recvAgent p d s)) := by rw [atPC]; simp [recvSynced]
              obtain ⟨hrel, iRel, iWait, hRelW, hWlt, hAtRel, hAtW⟩ := inv.recv_synced_hist d s hsy
              have hwcSend : sendWrittenCount p s d (c.pc (sendAgent p s d)) = p.count s d * p.H := by
                rcases hrel with h | h <;> simp [h, sendWrittenCount]
              have hval : c.mem.cell (p.recvCell s d idx) = init.cell (p.sendCell s d idx) :=
                inv.recv_mem s d idx (by rw [hwcSend]; exact hk) hk
              have hnext : (some (.ready (.recvStore d.val s.val idx (c.mem.cell (p.recvCell s d idx)))) : Option (Cursor PC)) =
                  some (.ready (.recvStore d.val s.val idx (init.cell (p.sendCell s d idx)))) := by
                rw [hval]
              have hnoNewAcc : ∀ addr km md,
                  (Occurrence.issued (recvAgent p d s)
                    ⟨recvAgent p d s, .access .load (p.recvCell s d idx) .plain, .noValue⟩).access addr km md →
                  addr = p.recvCell s d idx ∧ km = .load ∧ md = .plain := by
                intro addr km md hacc'
                simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc'
                exact ⟨hacc'.2.1, hacc'.1, hacc'.2.2⟩
              refine ⟨{
                pending_empty := inv.pending_empty
                no_init := fun x hx b t hev => by
                  simp only [List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact inv.no_init x hx b t hev
                  · simp [Occurrence.event?] at hev
                send_phase := fun s' d' => by
                  simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)]
                  exact inv.send_phase s' d'
                recv_phase := fun d' s' => by
                  by_cases heq : d' = d ∧ s' = s
                  · rcases heq with ⟨h1', h2'⟩; subst d'; subst s'; simp only [Function.update_self, hnext]; exact .readyStore idx hk
                  · have hne : recvAgent p d' s' ≠ recvAgent p d s := fun h0 => heq (recvAgent_inj h0)
                    simp only [Function.update_of_ne hne]; exact inv.recv_phase d' s'
                other_none := fun b hs hr => by
                  simp only [Function.update_of_ne (hr d s)]; exact inv.other_none b hs hr
                frame := inv.frame
                recv_mem := fun s' d' k' hk' hlt' => by
                  simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)] at hk'
                  exact inv.recv_mem s' d' k' hk' hlt'
                out_mem := fun d' s' k' hk' hlt' => by
                  by_cases heq : d' = d ∧ s' = s
                  · rcases heq with ⟨h1', h2'⟩; subst d'; subst s'
                    simp only [Function.update_self, hnext, recvWrittenCount] at hk'
                    exact inv.out_mem d s k' (by rw [atPC]; simpa [recvWrittenCount, Params.recvCell, recvAddr] using hk') hlt'
                  · have hne : recvAgent p d' s' ≠ recvAgent p d s := fun h0 => heq (recvAgent_inj h0)
                    simp only [Function.update_of_ne hne] at hk'
                    exact inv.out_mem d' s' k' hk' hlt'
                sync_flag_mem := fun d' s' => by
                  simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)]
                  exact inv.sync_flag_mem d' s'
                done_flag_mem := fun s' d' => by
                  by_cases heq : d' = d ∧ s' = s
                  · rcases heq with ⟨h1', h2'⟩; subst d'; subst s'
                    have h1 : ¬ recvReleasedDone (c.pc (recvAgent p d s)) := by rw [atPC]; simp [recvReleasedDone]
                    have := inv.done_flag_mem s d; simp [h1] at this
                    simp [Function.update_self, hnext, recvReleasedDone, this]
                  · have hne : recvAgent p d' s' ≠ recvAgent p d s := fun h0 => heq (recvAgent_inj h0)
                    simp only [Function.update_of_ne hne]; exact inv.done_flag_mem s' d'
                sync_rel_hist := fun d' s' hrel' => by
                  simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)] at hrel'
                  obtain ⟨iR, hlt, hget, hbef, huniq⟩ := inv.sync_rel_hist d' s' hrel'
                  refine ⟨iR, by simp; omega, by rw [getElem?_append_of_lt hlt]; exact hget,
                    fun i occ hi k' hk' hacc' => ?_, fun i occ km md hi hne' hacc' => ?_⟩
                  · rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
                    · exact hbef i occ hgeti k' hk' hacc'
                    · obtain ⟨_, hkm, _⟩ := hnoNewAcc _ _ _ hacc'; cases hkm
                  · rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
                    · exact huniq i occ km md hgeti hne' hacc'
                    · obtain ⟨_, rfl, _⟩ := hnoNewAcc _ _ _ hacc'; rfl
                sync_not_written := fun d' s' hnr i occ km md hi hacc' => by
                  rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
                  · simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)] at hnr
                    exact inv.sync_not_written d' s' hnr i occ km md hgeti hacc'
                  · obtain ⟨_, rfl, _⟩ := hnoNewAcc _ _ _ hacc'; rfl
                recv_synced_hist := fun d' s' hsy' => by
                  have hsy0 : recvSynced (c.pc (recvAgent p d' s')) := by
                    by_cases heq : d' = d ∧ s' = s
                    · rcases heq with ⟨h1', h2'⟩; subst d'; subst s'; exact hsy
                    · have hne : recvAgent p d' s' ≠ recvAgent p d s := fun h0 => heq (recvAgent_inj h0)
                      simp only [Function.update_of_ne hne] at hsy'; exact hsy'
                  obtain ⟨hrel', iR, iW, h1, h2, hR, hW⟩ := inv.recv_synced_hist d' s' hsy0
                  refine ⟨by dsimp only; rw [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)]; exact hrel',
                    iR, iW, h1, by simp; omega,
                    by rw [getElem?_append_of_lt (by omega)]; exact hR,
                    by rw [getElem?_append_of_lt h2]; exact hW⟩
                hist_access := fun i occ addr km md hi hacc' => by
                  rcases getElem?_append_cases hi with ⟨hlt, hgeti⟩ | ⟨rfl, rfl⟩
                  · exact (inv.hist_access i occ addr km md hgeti hacc').append hlt
                  · obtain ⟨rfl, rfl, rfl⟩ := hnoNewAcc _ _ _ hacc'
                    exact .recvRead s d idx hk rfl rfl rfl rfl iRel iWait hRelW hWlt
                      (by rw [getElem?_append_of_lt (by omega)]; exact hAtRel)
                      (by rw [getElem?_append_of_lt hWlt]; exact hAtW)
              }, ?_⟩
              unfold totalBudget
              have hsumSend : ∀ v, (Finset.univ.sum fun s' : Fin p.W => Finset.univ.sum fun d' : Fin p.W =>
                  sendBudget p s' d' ((Function.update c.pc (recvAgent p d s) v) (sendAgent p s' d'))) =
                  (Finset.univ.sum fun s' : Fin p.W => Finset.univ.sum fun d' : Fin p.W =>
                  sendBudget p s' d' (c.pc (sendAgent p s' d'))) := fun v => by
                apply Finset.sum_congr rfl; intro s' _; apply Finset.sum_congr rfl; intro d' _
                rw [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)]
              dsimp only; rw [hsumSend]
              apply Nat.add_lt_add_left
              apply sum_update_lt _ _ d s
              · intro d' s' hne
                have hne' : recvAgent p d' s' ≠ recvAgent p d s := fun h0 => by
                  obtain ⟨rfl, rfl⟩ := recvAgent_inj h0; tauto
                rw [Function.update_of_ne hne']
              · rw [Function.update_self, hnext, atPC]; simp [recvBudget, Params.recvCell, recvAddr]
      | waitStore idx hk =>
        cases events with
        | cons _ _ _ fire rest =>
          cases rest with
          | nil =>
            cases fire with
            | store =>
              have hsy : recvSynced (c.pc (recvAgent p d s)) := by rw [atPC]; simp [recvSynced]
              have hnoNewAcc : ∀ addr km md,
                  (Occurrence.issued (recvAgent p d s)
                    ⟨recvAgent p d s, .access .store (p.outCell d s idx) .plain,
                      .store (init.cell (p.sendCell s d idx))⟩).access addr km md →
                  addr = p.outCell d s idx ∧ km = .store ∧ md = .plain := by
                intro addr km md hacc'
                simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc'
                exact ⟨hacc'.2.1, hacc'.1, hacc'.2.2⟩
              have hnextPhase : RecvPhase p d s init
                  (some (.ready (if idx + 1 < p.count s d * p.H then .recvLoad d.val s.val (idx + 1)
                    else .recvReleaseDone d.val s.val))) := by
                split
                · rename_i hlt; exact .readyLoad (idx + 1) hlt
                · exact .readyRelDone
              have hnextWC : recvWrittenCount p d s
                  (some (.ready (if idx + 1 < p.count s d * p.H then .recvLoad d.val s.val (idx + 1)
                    else .recvReleaseDone d.val s.val))) = idx + 1 := by
                split
                · rfl
                · simp only [recvWrittenCount]; omega
              have hnextNRD : ¬ recvReleasedDone
                  (some (.ready (if idx + 1 < p.count s d * p.H then .recvLoad d.val s.val (idx + 1)
                    else .recvReleaseDone d.val s.val))) := by
                split <;> simp [recvReleasedDone]
              have hnextBdg : recvBudget p d s
                  (some (.ready (if idx + 1 < p.count s d * p.H then .recvLoad d.val s.val (idx + 1)
                    else .recvReleaseDone d.val s.val))) < recvBudget p d s (c.pc (recvAgent p d s)) := by
                by_cases hlt : idx + 1 < p.count s d * p.H <;>
                  (simp [hlt, atPC, recvBudget, Params.outCell, outAddr]; omega)
              refine ⟨{
                pending_empty := inv.pending_empty
                no_init := fun x hx b t hev => by
                  simp only [List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact inv.no_init x hx b t hev
                  · simp [Occurrence.event?] at hev
                send_phase := fun s' d' => by
                  simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)]
                  exact inv.send_phase s' d'
                recv_phase := fun d' s' => by
                  by_cases heq : d' = d ∧ s' = s
                  · rcases heq with ⟨h1', h2'⟩; subst d'; subst s'; simp only [Function.update_self]; exact hnextPhase
                  · have hne : recvAgent p d' s' ≠ recvAgent p d s := fun h0 => heq (recvAgent_inj h0)
                    simp only [Function.update_of_ne hne]; exact inv.recv_phase d' s'
                other_none := fun b hs hr => by
                  simp only [Function.update_of_ne (hr d s)]; exact inv.other_none b hs hr
                frame := fun addr hnt => by
                  have hne : addr ≠ p.outCell d s idx := fun h0 =>
                    hnt (Or.inr (Or.inl ⟨d, s, idx, hk, h0⟩))
                  dsimp only [launch, launchCfg]; rw [w.read_other _ _ _ _ hne]; exact inv.frame addr hnt
                recv_mem := fun s' d' k' hk' hlt' => by
                  have hne : p.recvCell s' d' k' ≠ p.outCell d s idx := fun h0 => by
                    have := congrArg Addr.region h0; simp [Params.recvCell, recvAddr, Params.outCell, outAddr] at this
                  dsimp only [launch, launchCfg]; rw [w.read_other _ _ _ _ hne]
                  simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)] at hk'
                  exact inv.recv_mem s' d' k' hk' hlt'
                out_mem := fun d' s' k' hk' hlt' => by
                  by_cases heq : d' = d ∧ s' = s
                  · rcases heq with ⟨h1', h2'⟩; subst d'; subst s'
                    simp only [Function.update_self, hnextWC] at hk'
                    by_cases hkk : k' = idx
                    · subst hkk; dsimp only [launch, launchCfg]; exact w.read_same _ _ _
                    · have hne : p.outCell d s k' ≠ p.outCell d s idx := fun h0 =>
                        hkk (p.outCell_inj hH hlt' hk h0).2.2
                      dsimp only [launch, launchCfg]; rw [w.read_other _ _ _ _ hne]
                      exact inv.out_mem d s k' (by rw [atPC]; simp [recvWrittenCount, Params.outCell, outAddr]; omega) hlt'
                  · have hneA : recvAgent p d' s' ≠ recvAgent p d s := fun h0 => heq (recvAgent_inj h0)
                    simp only [Function.update_of_ne hneA] at hk'
                    have hne : p.outCell d' s' k' ≠ p.outCell d s idx := fun h0 => by
                      obtain ⟨rfl, rfl, _⟩ := p.outCell_inj hH hlt' hk h0; exact heq ⟨rfl, rfl⟩
                    dsimp only [launch, launchCfg]; rw [w.read_other _ _ _ _ hne]
                    exact inv.out_mem d' s' k' hk' hlt'
                sync_flag_mem := fun d' s' => by
                  have hne : syncFlagAddr d' s' ≠ p.outCell d s idx := fun h0 => by
                    have := congrArg Addr.region h0; simp [syncFlagAddr, Params.outCell, outAddr] at this
                  dsimp only [launch, launchCfg]; rw [w.read_other _ _ _ _ hne]
                  simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)]
                  exact inv.sync_flag_mem d' s'
                done_flag_mem := fun s' d' => by
                  have hne : doneFlagAddr s' d' ≠ p.outCell d s idx := fun h0 => by
                    have := congrArg Addr.region h0; simp [doneFlagAddr, Params.outCell, outAddr] at this
                  dsimp only [launch, launchCfg]; rw [w.read_other _ _ _ _ hne]
                  by_cases heq : d' = d ∧ s' = s
                  · rcases heq with ⟨h1', h2'⟩; subst d'; subst s'
                    have h1 : ¬ recvReleasedDone (c.pc (recvAgent p d s)) := by rw [atPC]; simp [recvReleasedDone]
                    have := inv.done_flag_mem s d; simp [h1] at this
                    simp only [Function.update_self]; rw [if_neg hnextNRD]; exact this
                  · have hneA : recvAgent p d' s' ≠ recvAgent p d s := fun h0 => heq (recvAgent_inj h0)
                    simp only [Function.update_of_ne hneA]; exact inv.done_flag_mem s' d'
                sync_rel_hist := fun d' s' hrel' => by
                  simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)] at hrel'
                  obtain ⟨iR, hlt, hget, hbef, huniq⟩ := inv.sync_rel_hist d' s' hrel'
                  refine ⟨iR, by simp; omega, by rw [getElem?_append_of_lt hlt]; exact hget,
                    fun i occ hi k' hk' hacc' => ?_, fun i occ km md hi hne' hacc' => ?_⟩
                  · rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
                    · exact hbef i occ hgeti k' hk' hacc'
                    · obtain ⟨haddr, _, _⟩ := hnoNewAcc _ _ _ hacc'
                      have := congrArg Addr.region haddr; simp [Params.outCell, outAddr, Params.recvCell, recvAddr] at this
                  · rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
                    · exact huniq i occ km md hgeti hne' hacc'
                    · obtain ⟨haddr, _, _⟩ := hnoNewAcc _ _ _ hacc'
                      have := congrArg Addr.region haddr; simp [Params.outCell, outAddr, syncFlagAddr] at this
                sync_not_written := fun d' s' hnr i occ km md hi hacc' => by
                  rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
                  · simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)] at hnr
                    exact inv.sync_not_written d' s' hnr i occ km md hgeti hacc'
                  · obtain ⟨haddr, _, _⟩ := hnoNewAcc _ _ _ hacc'
                    have := congrArg Addr.region haddr; simp [Params.outCell, outAddr, syncFlagAddr] at this
                recv_synced_hist := fun d' s' hsy' => by
                  have hsy0 : recvSynced (c.pc (recvAgent p d' s')) := by
                    by_cases heq : d' = d ∧ s' = s
                    · rcases heq with ⟨h1', h2'⟩; subst d'; subst s'; exact hsy
                    · have hne : recvAgent p d' s' ≠ recvAgent p d s := fun h0 => heq (recvAgent_inj h0)
                      simp only [Function.update_of_ne hne] at hsy'; exact hsy'
                  obtain ⟨hrel', iR, iW, h1, h2, hR, hW⟩ := inv.recv_synced_hist d' s' hsy0
                  refine ⟨by dsimp only; rw [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)]; exact hrel',
                    iR, iW, h1, by simp; omega,
                    by rw [getElem?_append_of_lt (by omega)]; exact hR,
                    by rw [getElem?_append_of_lt h2]; exact hW⟩
                hist_access := fun i occ addr km md hi hacc' => by
                  rcases getElem?_append_cases hi with ⟨hlt, hgeti⟩ | ⟨_, rfl⟩
                  · exact (inv.hist_access i occ addr km md hgeti hacc').append hlt
                  · obtain ⟨rfl, rfl, rfl⟩ := hnoNewAcc _ _ _ hacc'
                    exact .outWrite d s idx hk rfl rfl rfl rfl
              }, ?_⟩
              unfold totalBudget
              have hsumSend : ∀ v, (Finset.univ.sum fun s' : Fin p.W => Finset.univ.sum fun d' : Fin p.W =>
                  sendBudget p s' d' ((Function.update c.pc (recvAgent p d s) v) (sendAgent p s' d'))) =
                  (Finset.univ.sum fun s' : Fin p.W => Finset.univ.sum fun d' : Fin p.W =>
                  sendBudget p s' d' (c.pc (sendAgent p s' d'))) := fun v => by
                apply Finset.sum_congr rfl; intro s' _; apply Finset.sum_congr rfl; intro d' _
                rw [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)]
              dsimp only; rw [hsumSend]
              apply Nat.add_lt_add_left
              apply sum_update_lt _ _ d s
              · intro d' s' hne
                have hne' : recvAgent p d' s' ≠ recvAgent p d s := fun h0 => by
                  obtain ⟨rfl, rfl⟩ := recvAgent_inj h0; tauto
                rw [Function.update_of_ne hne']
              · rw [Function.update_self]; exact hnextBdg
      | waitRelDone =>
        cases events with
        | cons _ _ _ fire rest =>
          cases rest with
          | nil =>
            cases fire with
            | store =>
              have hsy : recvSynced (c.pc (recvAgent p d s)) := by rw [atPC]; simp [recvSynced]
              have hnoNewAcc : ∀ addr km md,
                  (Occurrence.issued (recvAgent p d s)
                    ⟨recvAgent p d s, .access .store (doneFlagAddr s d) (.atomic .sys .release),
                      .store (.of .nat 1)⟩).access addr km md →
                  addr = doneFlagAddr s d ∧ km = .store ∧ md = .atomic .sys .release := by
                intro addr km md hacc'
                simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc'
                exact ⟨hacc'.2.1, hacc'.1, hacc'.2.2⟩
              refine ⟨{
                pending_empty := inv.pending_empty
                no_init := fun x hx b t hev => by
                  simp only [List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact inv.no_init x hx b t hev
                  · simp [Occurrence.event?] at hev
                send_phase := fun s' d' => by
                  simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)]
                  exact inv.send_phase s' d'
                recv_phase := fun d' s' => by
                  by_cases heq : d' = d ∧ s' = s
                  · rcases heq with ⟨h1', h2'⟩; subst d'; subst s'; simp only [Function.update_self]; exact .readyWaitDone
                  · have hne : recvAgent p d' s' ≠ recvAgent p d s := fun h0 => heq (recvAgent_inj h0)
                    simp only [Function.update_of_ne hne]; exact inv.recv_phase d' s'
                other_none := fun b hs hr => by
                  simp only [Function.update_of_ne (hr d s)]; exact inv.other_none b hs hr
                frame := fun addr hnt => by
                  have hne : addr ≠ doneFlagAddr s d := fun h0 => hnt (Or.inr (Or.inr (Or.inr ⟨s, d, h0⟩)))
                  dsimp only [launch, launchCfg]; rw [w.read_other _ _ _ _ hne]; exact inv.frame addr hnt
                recv_mem := fun s' d' k' hk' hlt' => by
                  have hne : p.recvCell s' d' k' ≠ doneFlagAddr s d := fun h0 => by
                    have := congrArg Addr.region h0; simp [Params.recvCell, recvAddr, doneFlagAddr] at this
                  dsimp only [launch, launchCfg]; rw [w.read_other _ _ _ _ hne]
                  simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)] at hk'
                  exact inv.recv_mem s' d' k' hk' hlt'
                out_mem := fun d' s' k' hk' hlt' => by
                  have hne : p.outCell d' s' k' ≠ doneFlagAddr s d := fun h0 => by
                    have := congrArg Addr.region h0; simp [Params.outCell, outAddr, doneFlagAddr] at this
                  dsimp only [launch, launchCfg]; rw [w.read_other _ _ _ _ hne]
                  by_cases heq : d' = d ∧ s' = s
                  · rcases heq with ⟨h1', h2'⟩; subst d'; subst s'
                    exact inv.out_mem d s k' (by rw [atPC]; simpa [recvWrittenCount] using hlt') hlt'
                  · have hneA : recvAgent p d' s' ≠ recvAgent p d s := fun h0 => heq (recvAgent_inj h0)
                    simp only [Function.update_of_ne hneA] at hk'
                    exact inv.out_mem d' s' k' hk' hlt'
                sync_flag_mem := fun d' s' => by
                  have hne : syncFlagAddr d' s' ≠ doneFlagAddr s d := fun h0 => by
                    have := congrArg Addr.region h0; simp [syncFlagAddr, doneFlagAddr] at this
                  dsimp only [launch, launchCfg]; rw [w.read_other _ _ _ _ hne]
                  simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)]
                  exact inv.sync_flag_mem d' s'
                done_flag_mem := fun s' d' => by
                  by_cases heq : d' = d ∧ s' = s
                  · rcases heq with ⟨h1', h2'⟩; subst d'; subst s'
                    simp only [Function.update_self, recvReleasedDone, ↓reduceIte]
                    dsimp only [launch, launchCfg]; exact w.read_same _ _ _
                  · have hneA : recvAgent p d' s' ≠ recvAgent p d s := fun h0 => heq (recvAgent_inj h0)
                    have hneAddr : doneFlagAddr s' d' ≠ doneFlagAddr s d := fun h0 => by
                      obtain ⟨rfl, rfl⟩ := doneFlagAddr_inj h0; exact heq ⟨rfl, rfl⟩
                    simp only [launch, launchCfg, Function.update_of_ne hneA, w.read_other _ _ _ _ hneAddr]
                    exact inv.done_flag_mem s' d'
                sync_rel_hist := fun d' s' hrel' => by
                  simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)] at hrel'
                  obtain ⟨iR, hlt, hget, hbef, huniq⟩ := inv.sync_rel_hist d' s' hrel'
                  refine ⟨iR, by simp; omega, by rw [getElem?_append_of_lt hlt]; exact hget,
                    fun i occ hi k' hk' hacc' => ?_, fun i occ km md hi hne' hacc' => ?_⟩
                  · rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
                    · exact hbef i occ hgeti k' hk' hacc'
                    · obtain ⟨haddr, _, _⟩ := hnoNewAcc _ _ _ hacc'
                      have := congrArg Addr.region haddr; simp [doneFlagAddr, Params.recvCell, recvAddr] at this
                  · rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
                    · exact huniq i occ km md hgeti hne' hacc'
                    · obtain ⟨haddr, _, _⟩ := hnoNewAcc _ _ _ hacc'
                      have := congrArg Addr.region haddr; simp [doneFlagAddr, syncFlagAddr] at this
                sync_not_written := fun d' s' hnr i occ km md hi hacc' => by
                  rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
                  · simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)] at hnr
                    exact inv.sync_not_written d' s' hnr i occ km md hgeti hacc'
                  · obtain ⟨haddr, _, _⟩ := hnoNewAcc _ _ _ hacc'
                    have := congrArg Addr.region haddr; simp [doneFlagAddr, syncFlagAddr] at this
                recv_synced_hist := fun d' s' hsy' => by
                  have hsy0 : recvSynced (c.pc (recvAgent p d' s')) := by
                    by_cases heq : d' = d ∧ s' = s
                    · rcases heq with ⟨h1', h2'⟩; subst d'; subst s'; exact hsy
                    · have hne : recvAgent p d' s' ≠ recvAgent p d s := fun h0 => heq (recvAgent_inj h0)
                      simp only [Function.update_of_ne hne] at hsy'; exact hsy'
                  obtain ⟨hrel', iR, iW, h1, h2, hR, hW⟩ := inv.recv_synced_hist d' s' hsy0
                  refine ⟨by dsimp only; rw [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)]; exact hrel',
                    iR, iW, h1, by simp; omega,
                    by rw [getElem?_append_of_lt (by omega)]; exact hR,
                    by rw [getElem?_append_of_lt h2]; exact hW⟩
                hist_access := fun i occ addr km md hi hacc' => by
                  rcases getElem?_append_cases hi with ⟨hlt, hgeti⟩ | ⟨_, rfl⟩
                  · exact (inv.hist_access i occ addr km md hgeti hacc').append hlt
                  · obtain ⟨rfl, rfl, rfl⟩ := hnoNewAcc _ _ _ hacc'
                    exact .doneFlag s d rfl rfl
              }, ?_⟩
              unfold totalBudget
              have hsumSend : ∀ v, (Finset.univ.sum fun s' : Fin p.W => Finset.univ.sum fun d' : Fin p.W =>
                  sendBudget p s' d' ((Function.update c.pc (recvAgent p d s) v) (sendAgent p s' d'))) =
                  (Finset.univ.sum fun s' : Fin p.W => Finset.univ.sum fun d' : Fin p.W =>
                  sendBudget p s' d' (c.pc (sendAgent p s' d'))) := fun v => by
                apply Finset.sum_congr rfl; intro s' _; apply Finset.sum_congr rfl; intro d' _
                rw [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)]
              dsimp only; rw [hsumSend]
              apply Nat.add_lt_add_left
              apply sum_update_lt _ _ d s
              · intro d' s' hne
                have hne' : recvAgent p d' s' ≠ recvAgent p d s := fun h0 => by
                  obtain ⟨rfl, rfl⟩ := recvAgent_inj h0; tauto
                rw [Function.update_of_ne hne']
              · rw [Function.update_self, atPC]; simp [recvBudget]
      | waitDone =>
        cases events with
        | cons _ _ _ fire rest =>
          cases rest with
          | nil =>
            cases fire with
            | wait =>
              have hsy : recvSynced (c.pc (recvAgent p d s)) := by rw [atPC]; simp [recvSynced, doneFlagAddr]
              have hnoNewAcc : ∀ addr km md,
                  (Occurrence.issued (recvAgent p d s)
                    ⟨recvAgent p d s, .wait (.word (doneFlagAddr d s)) .eq 1 (.atomic .sys .acquire),
                      .noValue⟩).access addr km md →
                  addr = doneFlagAddr d s ∧ km = .load ∧ md = .atomic .sys .acquire := by
                intro addr km md hacc'
                simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc'
                exact ⟨hacc'.2.1, hacc'.1, hacc'.2.2⟩
              refine ⟨{
                pending_empty := inv.pending_empty
                no_init := fun x hx b t hev => by
                  simp only [List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact inv.no_init x hx b t hev
                  · simp [Occurrence.event?] at hev
                send_phase := fun s' d' => by
                  simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)]
                  exact inv.send_phase s' d'
                recv_phase := fun d' s' => by
                  by_cases heq : d' = d ∧ s' = s
                  · rcases heq with ⟨h1', h2'⟩; subst d'; subst s'; simp only [Function.update_self]; exact .readyDone
                  · have hne : recvAgent p d' s' ≠ recvAgent p d s := fun h0 => heq (recvAgent_inj h0)
                    simp only [Function.update_of_ne hne]; exact inv.recv_phase d' s'
                other_none := fun b hs hr => by
                  simp only [Function.update_of_ne (hr d s)]; exact inv.other_none b hs hr
                frame := inv.frame
                recv_mem := fun s' d' k' hk' hlt' => by
                  simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)] at hk'
                  exact inv.recv_mem s' d' k' hk' hlt'
                out_mem := fun d' s' k' hk' hlt' => by
                  by_cases heq : d' = d ∧ s' = s
                  · rcases heq with ⟨h1', h2'⟩; subst d'; subst s'
                    exact inv.out_mem d s k' (by rw [atPC]; simpa [recvWrittenCount, doneFlagAddr] using hlt') hlt'
                  · have hneA : recvAgent p d' s' ≠ recvAgent p d s := fun h0 => heq (recvAgent_inj h0)
                    simp only [Function.update_of_ne hneA] at hk'
                    exact inv.out_mem d' s' k' hk' hlt'
                sync_flag_mem := fun d' s' => by
                  simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)]
                  exact inv.sync_flag_mem d' s'
                done_flag_mem := fun s' d' => by
                  by_cases heq : d' = d ∧ s' = s
                  · rcases heq with ⟨h1', h2'⟩; subst d'; subst s'
                    have h1 : recvReleasedDone (c.pc (recvAgent p d s)) := by
                      rw [atPC]; simp [recvReleasedDone, doneFlagAddr]
                    have := inv.done_flag_mem s d; simp [h1] at this
                    simp [Function.update_self, recvReleasedDone, this]
                  · have hneA : recvAgent p d' s' ≠ recvAgent p d s := fun h0 => heq (recvAgent_inj h0)
                    simp only [Function.update_of_ne hneA]; exact inv.done_flag_mem s' d'
                sync_rel_hist := fun d' s' hrel' => by
                  simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)] at hrel'
                  obtain ⟨iR, hlt, hget, hbef, huniq⟩ := inv.sync_rel_hist d' s' hrel'
                  refine ⟨iR, by simp; omega, by rw [getElem?_append_of_lt hlt]; exact hget,
                    fun i occ hi k' hk' hacc' => ?_, fun i occ km md hi hne' hacc' => ?_⟩
                  · rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
                    · exact hbef i occ hgeti k' hk' hacc'
                    · obtain ⟨_, hkm, _⟩ := hnoNewAcc _ _ _ hacc'; cases hkm
                  · rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
                    · exact huniq i occ km md hgeti hne' hacc'
                    · obtain ⟨_, rfl, _⟩ := hnoNewAcc _ _ _ hacc'; rfl
                sync_not_written := fun d' s' hnr i occ km md hi hacc' => by
                  rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
                  · simp only [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)] at hnr
                    exact inv.sync_not_written d' s' hnr i occ km md hgeti hacc'
                  · obtain ⟨_, rfl, _⟩ := hnoNewAcc _ _ _ hacc'; rfl
                recv_synced_hist := fun d' s' hsy' => by
                  have hsy0 : recvSynced (c.pc (recvAgent p d' s')) := by
                    by_cases heq : d' = d ∧ s' = s
                    · rcases heq with ⟨h1', h2'⟩; subst d'; subst s'; exact hsy
                    · have hne : recvAgent p d' s' ≠ recvAgent p d s := fun h0 => heq (recvAgent_inj h0)
                      simp only [Function.update_of_ne hne] at hsy'; exact hsy'
                  obtain ⟨hrel', iR, iW, h1, h2, hR, hW⟩ := inv.recv_synced_hist d' s' hsy0
                  refine ⟨by dsimp only; rw [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)]; exact hrel',
                    iR, iW, h1, by simp; omega,
                    by rw [getElem?_append_of_lt (by omega)]; exact hR,
                    by rw [getElem?_append_of_lt h2]; exact hW⟩
                hist_access := fun i occ addr km md hi hacc' => by
                  rcases getElem?_append_cases hi with ⟨hlt, hgeti⟩ | ⟨_, rfl⟩
                  · exact (inv.hist_access i occ addr km md hgeti hacc').append hlt
                  · obtain ⟨rfl, rfl, rfl⟩ := hnoNewAcc _ _ _ hacc'
                    exact .doneFlag d s rfl rfl
              }, ?_⟩
              unfold totalBudget
              have hsumSend : ∀ v, (Finset.univ.sum fun s' : Fin p.W => Finset.univ.sum fun d' : Fin p.W =>
                  sendBudget p s' d' ((Function.update c.pc (recvAgent p d s) v) (sendAgent p s' d'))) =
                  (Finset.univ.sum fun s' : Fin p.W => Finset.univ.sum fun d' : Fin p.W =>
                  sendBudget p s' d' (c.pc (sendAgent p s' d'))) := fun v => by
                apply Finset.sum_congr rfl; intro s' _; apply Finset.sum_congr rfl; intro d' _
                rw [Function.update_of_ne (sendAgent_ne_recvAgent p s' d' d s)]
              dsimp only; rw [hsumSend]
              apply Nat.add_lt_add_left
              apply sum_update_lt _ _ d s
              · intro d' s' hne
                have hne' : recvAgent p d' s' ≠ recvAgent p d s := fun h0 => by
                  obtain ⟨rfl, rfl⟩ := recvAgent_inj h0; tauto
                rw [Function.update_of_ne hne']
              · rw [Function.update_self, atPC]; simp [recvBudget, doneFlagAddr]

private theorem RunInv.run {p : Params} {w : CellWrites}
    {init : DistState} {sched : Schedule} {f : Config PC}
    (cap : p.FitsCapacity) (hH : 0 < p.H) (hFresh : FreshFlags p.W init)
    (run : Run (launch p w) ((launch p w).initial init) sched f) :
    RunInv p init f := by
  have hinit := RunInv.init (p := p) (w := w) hFresh
  generalize h0 : (launch p w).initial init = s0 at run hinit
  clear h0
  induction run with
  | nil => exact hinit
  | cons first _ ih => exact ih (RunInv.step cap hH hinit first).1

/-! ## 4. DRF, Fault freedom, Progress, and ImplementsAll (`launch_correct`) -/

private theorem extendsRelease_of_no_write {occ : Occurrence} {addr : Addr}
    (hno : ∀ k m, occ.access addr k m → k.writes = Bool.false) :
    occ.extendsRelease (.word addr) := by
  intro k m hacc hw
  have h0 := hno k m hacc
  rw [h0] at hw
  cases hw

/-- `RunInv` directly implies absence of `DataRace` on `c.history`. -/
private theorem RunInv.noDataRace {p : Params} {w : CellWrites}
    {init : DistState} {c : Config PC}
    (cap : p.FitsCapacity) (hH : 0 < p.H) (inv : RunInv p init c) :
    ¬ DataRace (launch p w) c.history := by
  rintro ⟨i, j, x, y, addr, k, k', m, m', hij, hx, hy, haccX, haccY, hwr, hnotAt, hnotHB⟩
  have hclsX := inv.hist_access i x addr k m hx haccX
  have hclsY := inv.hist_access j y addr k' m' hy haccY
  have poHB : ∀ a, x.program? = some a → y.program? = some a → HB (launch p w) c.history addr i j :=
    fun a hpx hpy => .single ⟨x, y, hx, hy, hij, Or.inl ⟨a, hpx, hpy⟩⟩
  cases hclsX with
  | sendRead r idx ha hk hm =>
    subst ha hk hm
    cases hclsY with
    | sendRead _ _ _ hk' _ => subst hk'; simp [AccessKind.writes] at hwr
    | syncFlag _ _ h _ | doneFlag _ _ h _ | outWrite _ _ _ _ h _ _ _
    | recvWrite _ _ _ _ h _ _ _ | recvRead _ _ _ _ h _ _ _ _ _ _ _ _ _ =>
      have := congrArg Addr.region h
      simp [sendAddr, syncFlagAddr, doneFlagAddr, Params.outCell, outAddr, Params.recvCell, recvAddr] at this
  | syncFlag d s ha hm =>
    subst ha hm
    cases hclsY with
    | syncFlag _ _ _ hm' => subst hm'; exact hnotAt ⟨by simp [Scope.covers], by simp [Scope.covers]⟩
    | sendRead _ _ h _ _ | doneFlag _ _ h _ | outWrite _ _ _ _ h _ _ _
    | recvWrite _ _ _ _ h _ _ _ | recvRead _ _ _ _ h _ _ _ _ _ _ _ _ _ =>
      have := congrArg Addr.region h
      simp [sendAddr, syncFlagAddr, doneFlagAddr, Params.outCell, outAddr, Params.recvCell, recvAddr] at this
  | doneFlag d s ha hm =>
    subst ha hm
    cases hclsY with
    | doneFlag _ _ _ hm' => subst hm'; exact hnotAt ⟨by simp [Scope.covers], by simp [Scope.covers]⟩
    | sendRead _ _ h _ _ | syncFlag _ _ h _ | outWrite _ _ _ _ h _ _ _
    | recvWrite _ _ _ _ h _ _ _ | recvRead _ _ _ _ h _ _ _ _ _ _ _ _ _ =>
      have := congrArg Addr.region h
      simp [sendAddr, syncFlagAddr, doneFlagAddr, Params.outCell, outAddr, Params.recvCell, recvAddr] at this
  | outWrite d s idx hidx ha hpx hk hm =>
    subst ha hk hm
    cases hclsY with
    | outWrite d' s' idx' hidx' h hpy _ _ =>
      obtain ⟨rfl, rfl, rfl⟩ := p.outCell_inj hH hidx hidx' h
      exact hnotHB (poHB (recvAgent p d s) hpx hpy)
    | sendRead _ _ h _ _ | syncFlag _ _ h _ | doneFlag _ _ h _
    | recvWrite _ _ _ _ h _ _ _ | recvRead _ _ _ _ h _ _ _ _ _ _ _ _ _ =>
      have := congrArg Addr.region h
      simp [sendAddr, syncFlagAddr, doneFlagAddr, Params.outCell, outAddr, Params.recvCell, recvAddr] at this
  | recvWrite s d idx hidx ha hpx hk hm =>
    subst ha hk hm
    cases hclsY with
    | recvWrite s' d' idx' hidx' h hpy hk' hm' =>
      subst hk' hm'
      obtain ⟨rfl, rfl, rfl⟩ := p.recvCell_inj cap hidx hidx' h
      exact hnotHB (poHB (sendAgent p s d) hpx hpy)
    | recvRead s' d' idx' hidx' h hpy _ _ iRel iWait hRelW hWj hAtRel hAtW =>
      obtain ⟨rfl, rfl, rfl⟩ := p.recvCell_inj cap hidx hidx' h
      have hrelStatus : sendReleased (c.pc (sendAgent p s d)) := by
        by_contra hnr
        have hnw := inv.sync_not_written d s hnr iRel _ .store (.atomic .sys .release) hAtRel
          (by simp [Occurrence.access, Event.accesses])
        simp [AccessKind.writes] at hnw
      obtain ⟨iRel', _, hAtRel', hBeforeRel, hUniqueRel⟩ := inv.sync_rel_hist d s hrelStatus
      have hiRelEq : iRel = iRel' := by
        by_contra hne
        have hnw := hUniqueRel iRel _ .store (.atomic .sys .release) hAtRel hne
          (by simp [Occurrence.access, Event.accesses])
        simp [AccessKind.writes] at hnw
      subst hiRelEq
      have hiLtRel : i < iRel := hBeforeRel i x hx idx hidx haccX
      have h1 : HB (launch p w) c.history (p.recvCell s d idx) i iRel :=
        .single ⟨x, _, hx, hAtRel, hiLtRel, Or.inl ⟨sendAgent p s d, hpx, rfl⟩⟩
      have hRF : ReadsFrom c.history iRel iWait (.word (syncFlagAddr d s)) :=
        ⟨hRelW, fun mid occ hlt1 _ hmid =>
          extendsRelease_of_no_write fun km md haccM =>
            hUniqueRel mid occ km md hmid (Nat.ne_of_gt hlt1) haccM,
         by simp [Counter.IsBarrier]⟩
      have h2 : HB (launch p w) c.history (p.recvCell s d idx) iRel iWait :=
        SyncEdge.hb_of_readsFrom (sys_st_wait_syncEdge .global _ _ _ _)
          (by rw [hAtRel]; rfl)
          (by rw [hAtW]; rfl) rfl hRF
      have h3 : HB (launch p w) c.history (p.recvCell s d idx) iWait j :=
        .single ⟨_, y, hAtW, hy, hWj, Or.inl ⟨recvAgent p d s, rfl, hpy⟩⟩
      exact hnotHB (h1.trans (h2.trans h3))
    | sendRead _ _ h _ _ | syncFlag _ _ h _ | doneFlag _ _ h _ | outWrite _ _ _ _ h _ _ _ =>
      have := congrArg Addr.region h
      simp [sendAddr, syncFlagAddr, doneFlagAddr, Params.outCell, outAddr, Params.recvCell, recvAddr] at this
  | recvRead s d idx hidx ha hpx hk hm iRel iWait hRelW hWi hAtRel hAtW =>
    subst ha hk hm
    cases hclsY with
    | recvRead s' d' idx' hidx' h hpy _ _ _ _ _ _ _ _ =>
      obtain ⟨rfl, rfl, rfl⟩ := p.recvCell_inj cap hidx hidx' h
      exact hnotHB (poHB (recvAgent p d s) hpx hpy)
    | recvWrite s' d' idx' hidx' h hpy hk' hm' =>
      subst hk' hm'
      obtain ⟨rfl, rfl, rfl⟩ := p.recvCell_inj cap hidx hidx' h
      have hrelStatus : sendReleased (c.pc (sendAgent p s d)) := by
        by_contra hnr
        have hnw := inv.sync_not_written d s hnr iRel _ .store (.atomic .sys .release) hAtRel
          (by simp [Occurrence.access, Event.accesses])
        simp [AccessKind.writes] at hnw
      obtain ⟨iRel', _, hAtRel', hBeforeRel, hUniqueRel⟩ := inv.sync_rel_hist d s hrelStatus
      have hiRelEq : iRel = iRel' := by
        by_contra hne
        have hnw := hUniqueRel iRel _ .store (.atomic .sys .release) hAtRel hne
          (by simp [Occurrence.access, Event.accesses])
        simp [AccessKind.writes] at hnw
      subst hiRelEq
      have hjLtRel : j < iRel := hBeforeRel j y hy idx hidx haccY
      omega
    | sendRead _ _ h _ _ | syncFlag _ _ h _ | doneFlag _ _ h _ | outWrite _ _ _ _ h _ _ _ =>
      have := congrArg Addr.region h
      simp [sendAddr, syncFlagAddr, doneFlagAddr, Params.outCell, outAddr, Params.recvCell, recvAddr] at this

private theorem cta_global_acc_own {r : Nat} {pid : List Nat} {reg : RegionName} {off : Nat} :
    AccessibleAt isSymm (.cta ⟨r, pid⟩) ⟨.global r, reg, off⟩ :=
  ⟨by simp [Accessible], Or.inl rfl⟩

private theorem cta_global_acc_symm {r r' : Nat} {pid : List Nat} {reg : RegionName} {off : Nat}
    (hsym : isSymm reg = Bool.true) :
    AccessibleAt isSymm (.cta ⟨r, pid⟩) ⟨.global r', reg, off⟩ :=
  ⟨by simp [Accessible], Or.inr hsym⟩

/-- Helper: every non-blocked step under `RunInv` is enabled, so `¬ Fault` and terminal ⟹ `Complete`. -/
private theorem RunInv.enabled_or_blocked {p : Params} {w : CellWrites}
    {init : DistState} {c : Config PC} (inv : RunInv p init c)
    {a : Agent} {cur : Cursor PC} (hpc : c.pc a = some cur) :
    (∃ next, VeriTile.Dist.step (launch p w) c (.agent a) next) ∨
    (∃ h k, cur = .waiting h [] k ∧
      ((∀ x ∈ [h], x.actor.within a) ∧ BlockedGroup (launch p w) a c.toMachine [h]) ∧
      ((∃ d s : Fin p.W, a = recvAgent p d s ∧ h.event = .wait (.word (syncFlagAddr d s)) .eq 1 (.atomic .sys .acquire) ∧
        ¬ sendReleased (c.pc (sendAgent p s d))) ∨
       (∃ d s : Fin p.W, a = recvAgent p d s ∧ h.event = .wait (.word (doneFlagAddr d s)) .eq 1 (.atomic .sys .acquire) ∧
        ¬ recvReleasedDone (c.pc (recvAgent p s d))))) := by
  have hnoPend : ∀ x, ¬ PendingFence c.toMachine x := fun x => by
    rintro (⟨old, hold, _⟩ | ⟨_, old, hold, _⟩) <;> simp [inv.pending_empty] at hold
  have hnoInf : ∀ (e : Event), ∀ k' q m, (k', q, m) ∈ e.accesses → ¬ InFlight c.toMachine.trace q :=
    fun _ _ q _ _ => not_inFlight_of_noInitiates inv.no_init q
  cases cur with
  | ready pc =>
    exact Or.inl ⟨_, VeriTile.Dist.step.segment (seg := idleSegment a) hpc rfl rfl
      (fun _ hp => by simp [idleSegment] at hp) rfl⟩
  | waiting h t k =>
    rcases inv.agent_cases hpc with ⟨s, d, rfl⟩ | ⟨d, s, rfl⟩
    · have hph := inv.send_phase s d; rw [hpc] at hph
      cases hph with
      | waitLoad idx _ =>
        have hacc : (Event.access .load (p.sendCell s d idx) .plain).AccessibleBy isSymm (sendAgent p s d) :=
          fun _ _ _ hm => by
            simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
            rcases hm with ⟨_, rfl, _⟩; exact cta_global_acc_own
        exact Or.inl ⟨_, VeriTile.Dist.step.fire hpc
          (fun x hx => by simp only [List.mem_singleton] at hx; subst hx; exact agent_within_self _)
          (.cons hacc (hnoInf _) (hnoPend _) (.load _ _ _) (.nil _))⟩
      | waitStore idx _ =>
        have hacc : (Event.access .store (p.recvCell s d idx) .plain).AccessibleBy isSymm (sendAgent p s d) :=
          fun _ _ _ hm => by
            simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
            rcases hm with ⟨_, rfl, _⟩; exact cta_global_acc_symm rfl
        exact Or.inl ⟨_, VeriTile.Dist.step.fire hpc
          (fun x hx => by simp only [List.mem_singleton] at hx; subst hx; exact agent_within_self _)
          (.cons hacc (hnoInf _) (hnoPend _) (.store _ _ _ _) (.nil _))⟩
      | waitRel =>
        have hacc : (Event.access .store (syncFlagAddr d s) (.atomic .sys .release)).AccessibleBy isSymm (sendAgent p s d) :=
          fun _ _ _ hm => by
            simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
            rcases hm with ⟨_, rfl, _⟩; exact cta_global_acc_symm rfl
        exact Or.inl ⟨_, VeriTile.Dist.step.fire hpc
          (fun x hx => by simp only [List.mem_singleton] at hx; subst hx; exact agent_within_self _)
          (.cons hacc (hnoInf _) (hnoPend _) (.store _ _ _ _) (.nil _))⟩
    · have hph := inv.recv_phase d s; rw [hpc] at hph
      cases hph with
      | waitSync =>
        have hacc : (Event.wait (.word (syncFlagAddr d s)) .eq 1 (.atomic .sys .acquire)).AccessibleBy isSymm (recvAgent p d s) :=
          fun _ _ _ hm => by
            simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
            rcases hm with ⟨_, rfl, _⟩; exact cta_global_acc_symm rfl
        by_cases hrel : sendReleased (c.pc (sendAgent p s d))
        · have h1 := inv.sync_flag_mem d s; simp [hrel] at h1
          exact Or.inl ⟨_, VeriTile.Dist.step.fire hpc
            (fun x hx => by simp only [List.mem_singleton] at hx; subst hx; exact agent_within_self _)
            (.cons hacc (hnoInf _) (hnoPend _)
              (.wait _ (.word (syncFlagAddr d s)) .eq 1 (.atomic .sys .acquire) 1
                (by simp only [Machine.count?]; rw [h1]; rfl) (by simp [Cmp.holds])) (.nil _))⟩
        · have h0 := inv.sync_flag_mem d s; simp [hrel] at h0
          refine Or.inr ⟨_, _, rfl, ⟨fun x hx => by simp only [List.mem_singleton] at hx; subst hx; exact agent_within_self _,
            ⟨[], _, [], _, [], rfl, .nil _, ⟨hacc, hnoInf _, Or.inr ⟨_, _, _, _, 0, rfl, rfl,
              (by simp only [Machine.count?]; rw [h0]; rfl), (by simp [Cmp.holds])⟩⟩⟩⟩,
            Or.inl ⟨d, s, rfl, rfl, hrel⟩⟩
      | waitLoad idx _ =>
        have hacc : (Event.access .load (p.recvCell s d idx) .plain).AccessibleBy isSymm (recvAgent p d s) :=
          fun _ _ _ hm => by
            simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
            rcases hm with ⟨_, rfl, _⟩; exact cta_global_acc_symm rfl
        exact Or.inl ⟨_, VeriTile.Dist.step.fire hpc
          (fun x hx => by simp only [List.mem_singleton] at hx; subst hx; exact agent_within_self _)
          (.cons hacc (hnoInf _) (hnoPend _) (.load _ _ _) (.nil _))⟩
      | waitStore idx _ =>
        have hacc : (Event.access .store (p.outCell d s idx) .plain).AccessibleBy isSymm (recvAgent p d s) :=
          fun _ _ _ hm => by
            simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
            rcases hm with ⟨_, rfl, _⟩; exact cta_global_acc_own
        exact Or.inl ⟨_, VeriTile.Dist.step.fire hpc
          (fun x hx => by simp only [List.mem_singleton] at hx; subst hx; exact agent_within_self _)
          (.cons hacc (hnoInf _) (hnoPend _) (.store _ _ _ _) (.nil _))⟩
      | waitRelDone =>
        have hacc : (Event.access .store (doneFlagAddr s d) (.atomic .sys .release)).AccessibleBy isSymm (recvAgent p d s) :=
          fun _ _ _ hm => by
            simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
            rcases hm with ⟨_, rfl, _⟩; exact cta_global_acc_symm rfl
        exact Or.inl ⟨_, VeriTile.Dist.step.fire hpc
          (fun x hx => by simp only [List.mem_singleton] at hx; subst hx; exact agent_within_self _)
          (.cons hacc (hnoInf _) (hnoPend _) (.store _ _ _ _) (.nil _))⟩
      | waitDone =>
        have hacc : (Event.wait (.word (doneFlagAddr d s)) .eq 1 (.atomic .sys .acquire)).AccessibleBy isSymm (recvAgent p d s) :=
          fun _ _ _ hm => by
            simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
            rcases hm with ⟨_, rfl, _⟩; exact cta_global_acc_symm rfl
        by_cases hrd : recvReleasedDone (c.pc (recvAgent p s d))
        · have h1 := inv.done_flag_mem d s; simp [hrd] at h1
          exact Or.inl ⟨_, VeriTile.Dist.step.fire hpc
            (fun x hx => by simp only [List.mem_singleton] at hx; subst hx; exact agent_within_self _)
            (.cons hacc (hnoInf _) (hnoPend _)
              (.wait _ (.word (doneFlagAddr d s)) .eq 1 (.atomic .sys .acquire) 1
                (by simp only [Machine.count?]; rw [h1]; rfl) (by simp [Cmp.holds])) (.nil _))⟩
        · have h0 := inv.done_flag_mem d s; simp [hrd] at h0
          refine Or.inr ⟨_, _, rfl, ⟨fun x hx => by simp only [List.mem_singleton] at hx; subst hx; exact agent_within_self _,
            ⟨[], _, [], _, [], rfl, .nil _, ⟨hacc, hnoInf _, Or.inr ⟨_, _, _, _, 0, rfl, rfl,
              (by simp only [Machine.count?]; rw [h0]; rfl), (by simp [Cmp.holds])⟩⟩⟩⟩,
            Or.inr ⟨d, s, rfl, rfl, hrd⟩⟩

private theorem RunInv.noFault {p : Params} {w : CellWrites}
    {init : DistState} {c : Config PC} (inv : RunInv p init c) :
    ¬ Fault (launch p w) c := by
  rintro (⟨a, cur, hpc, hnoStep, hbad⟩ | ⟨o, ho, _⟩)
  · rcases inv.enabled_or_blocked hpc with ⟨next, hst⟩ | ⟨h, k, rfl, hblk, _⟩
    · exact hnoStep ⟨next, hst⟩
    · exact hbad hblk
  · rw [inv.pending_empty] at ho; simp at ho

private theorem RunInv.complete_of_terminal {p : Params} {w : CellWrites}
    {init : DistState} {c : Config PC} (inv : RunInv p init c)
    (hterm : ∀ ch g, ¬ VeriTile.Dist.step (launch p w) c ch g) :
    Complete c := by
  have hsendNone : ∀ s d : Fin p.W, c.pc (sendAgent p s d) = none := by
    intro s d
    cases hpc : c.pc (sendAgent p s d) with
    | none => rfl
    | some cur =>
      rcases inv.enabled_or_blocked hpc with ⟨next, hst⟩ | ⟨_, _, _, _, hblk⟩
      · exact (hterm _ next hst).elim
      · rcases hblk with ⟨d', s', heq, _⟩ | ⟨d', s', heq, _⟩ <;>
          exact (sendAgent_ne_recvAgent p s d d' s' heq).elim
  have hrecvRD : ∀ d s : Fin p.W, recvReleasedDone (c.pc (recvAgent p d s)) := by
    intro d s
    cases hpc : c.pc (recvAgent p d s) with
    | none => simp [recvReleasedDone]
    | some cur =>
      rcases inv.enabled_or_blocked hpc with ⟨next, hst⟩ | ⟨hEm, _, hcurEq, _, hblk⟩
      · exact (hterm _ next hst).elim
      · rcases hblk with ⟨d', s', heq, _, hnr⟩ | ⟨d', s', heq, hev, _⟩
        · obtain ⟨rfl, rfl⟩ := recvAgent_inj heq
          exact (hnr (Or.inr (hsendNone s d))).elim
        · obtain ⟨rfl, rfl⟩ := recvAgent_inj heq
          cases hEm; simp only at hev; subst hev
          rw [hcurEq]; simp [recvReleasedDone, doneFlagAddr]
  have hrecvNone : ∀ d s : Fin p.W, c.pc (recvAgent p d s) = none := by
    intro d s
    cases hpc : c.pc (recvAgent p d s) with
    | none => rfl
    | some cur =>
      rcases inv.enabled_or_blocked hpc with ⟨next, hst⟩ | ⟨_, _, _, _, hblk⟩
      · exact (hterm _ next hst).elim
      · rcases hblk with ⟨d', s', heq, _, hnr⟩ | ⟨d', s', heq, _, hnrd⟩
        · obtain ⟨rfl, rfl⟩ := recvAgent_inj heq
          exact (hnr (Or.inr (hsendNone s d))).elim
        · obtain ⟨rfl, rfl⟩ := recvAgent_inj heq
          exact (hnrd (hrecvRD s d)).elim
  refine ⟨fun a => ?_, by simp [inv.pending_empty]⟩
  cases hpc : c.pc a with
  | none => rfl
  | some cur =>
    rcases inv.agent_cases hpc with ⟨s, d, rfl⟩ | ⟨d, s, rfl⟩
    · rw [hsendNone s d] at hpc; cases hpc
    · rw [hrecvNone d s] at hpc; cases hpc

private theorem RunInv.post_of_complete {p : Params} {init : DistState} {f : Config PC}
    (inv : RunInv p init f) (hcomp : Complete f) : Post p init f := by
  have hrecvEq : ∀ s d : Fin p.W, ∀ k < p.count s d * p.H,
      f.mem.cell (p.recvCell s d k) = init.cell (p.sendCell s d k) := by
    intro s d k hk
    have hnone := hcomp.1 (sendAgent p s d)
    exact inv.recv_mem s d k (by simp [hnone, sendWrittenCount]; exact hk) hk
  have houtEq : ∀ d s : Fin p.W, ∀ k < p.count s d * p.H,
      f.mem.cell (p.outCell d s k) = init.cell (p.sendCell s d k) := by
    intro d s k hk
    have hnone := hcomp.1 (recvAgent p d s)
    exact inv.out_mem d s k (by simp [hnone, recvWrittenCount]; exact hk) hk
  have hflags : ∀ d s : Fin p.W,
      f.mem.cell (syncFlagAddr d s) = .of .nat 1 ∧ f.mem.cell (doneFlagAddr d s) = .of .nat 1 := by
    intro d s
    have hs := inv.sync_flag_mem d s
    have hd := inv.done_flag_mem d s
    have hns := hcomp.1 (sendAgent p s d)
    have hnr := hcomp.1 (recvAgent p s d)
    simp only [hns, sendReleased, or_true, ↓reduceIte] at hs
    simp only [hnr, recvReleasedDone, ↓reduceIte] at hd
    exact ⟨hs, hd⟩
  have hS7_slotted : AllToAllV p.slottedLayout (tensor (W := p.W) (H := p.H) init "send_buf") (tensor (W := p.W) (H := p.H) f.mem "recv_buf") := by
    intro s d i hi j
    have hk : i * p.H + j.val < p.count s d * p.H := by
      calc i * p.H + j.val < i * p.H + p.H := Nat.add_lt_add_left j.isLt _
        _ = (i + 1) * p.H := by ring
        _ ≤ p.count s d * p.H := Nat.mul_le_mul_right p.H hi
    have hcell := hrecvEq s d (i * p.H + j.val) hk
    simp only [tensor, Params.slottedLayout, Params.recvCell, Params.sendCell, recvAddr, sendAddr] at hcell ⊢
    have h1 : (s.val * p.M + i) * p.H + j.val = s.val * p.M * p.H + (i * p.H + j.val) := by ring
    have h2 : (p.sendOffset s d + i) * p.H + j.val = p.sendOffset s d * p.H + (i * p.H + j.val) := by ring
    rw [h1, h2, hcell]
  have hS7_compact : AllToAllV p.compactLayout (tensor (W := p.W) (H := p.H) init "send_buf") (tensor (W := p.W) (H := p.H) f.mem "output") := by
    intro s d i hi j
    have hk : i * p.H + j.val < p.count s d * p.H := by
      calc i * p.H + j.val < i * p.H + p.H := Nat.add_lt_add_left j.isLt _
        _ = (i + 1) * p.H := by ring
        _ ≤ p.count s d * p.H := Nat.mul_le_mul_right p.H hi
    have hcell := houtEq d s (i * p.H + j.val) hk
    simp only [tensor, Params.compactLayout, Params.outCell, Params.sendCell, outAddr, sendAddr] at hcell ⊢
    have h1 : (p.recvOffset d s + i) * p.H + j.val = p.recvOffset d s * p.H + (i * p.H + j.val) := by ring
    have h2 : (p.sendOffset s d + i) * p.H + j.val = p.sendOffset s d * p.H + (i * p.H + j.val) := by ring
    rw [h1, h2, hcell]
  exact ⟨hS7_slotted, hS7_compact, hrecvEq, houtEq, hflags, inv.frame⟩

/-- Complete S4 + S7 correctness bundle for the hand-written TileScale `all_to_all_single_2d`
transcription (`launch p w`), parametric in `W, M, H, count`, `w : CellWrites`, and
`init : DistState` with cleared flags. Zero `CountingEdge`s; `#print_trust_assumptions: none`. -/
theorem launch_correct (p : Params) (cap : p.FitsCapacity) (hH : 0 < p.H)
    (w : CellWrites) (init : DistState) (hFresh : FreshFlags p.W init) :
    let l := launch p w
    SoundLaunch l ∧
    DRF l init ∧
    (∀ sched f, Run l (l.initial init) sched f → ¬ Fault l f) ∧
    CanCompleteFromEveryPrefix l init ∧
    Completes l init ∧
    ImplementsAll l init (Post p init) := by
  have hSound : SoundLaunch (launch p w) := launchCfg_sound p defaultSyncConfig w
  have hDRF : DRF (launch p w) init := fun sched f run =>
    (RunInv.run cap hH hFresh run).noDataRace cap hH
  have hNoFault : ∀ sched f, Run (launch p w) ((launch p w).initial init) sched f →
      ¬ Fault (launch p w) f := fun sched f run =>
    (RunInv.run cap hH hFresh run).noFault
  have hCanComplete : CanCompleteFromEveryPrefix (launch p w) init := by
    apply canComplete_of_bounded (totalBudget p ((launch p w).initial init))
    · intro cs f run
      exact Run.length_le_of_decreasing (fun s n => RunInv p init s ∧ totalBudget p s = n)
        (fun {s n c t} hI hst => by
          obtain ⟨hinv', hlt⟩ := RunInv.step cap hH hI.1 hst
          exact ⟨totalBudget p t, hI.2 ▸ hlt, hinv', rfl⟩)
        run ⟨RunInv.init hFresh, rfl⟩
    · intro cs f run hterm
      exact (RunInv.run cap hH hFresh run).complete_of_terminal hterm
  have hCompletes : Completes (launch p w) init := by
    obtain ⟨sched, f, run, done⟩ := hCanComplete [] _ (.nil _)
    exact ⟨sched, f, run, done, hDRF sched f run⟩
  have hImpl : ImplementsAll (launch p w) init (Post p init) :=
    ⟨⟨hSound, hDRF, hNoFault⟩, fun sched f run done =>
      (RunInv.run cap hH hFresh run).post_of_complete done⟩
  exact ⟨hSound, hDRF, hNoFault, hCanComplete, hCompletes, hImpl⟩

/-! ## 5. Concrete two-rank asymmetric example (`W = 2, M = 3, H = 2`) -/

/-- Asymmetric 2-rank split matrix: rank 0 sends `[1, 2]`, rank 1 sends `[3, 0]`. -/
def twoRankCounts : Fin 2 → Fin 2 → Nat
  | ⟨0, _⟩, ⟨0, _⟩ => 1
  | ⟨0, _⟩, ⟨1, _⟩ => 2
  | ⟨1, _⟩, ⟨0, _⟩ => 3
  | ⟨1, _⟩, ⟨1, _⟩ => 0

def twoRankParams : Params := ⟨2, 3, 2, twoRankCounts⟩

theorem twoRankParams_cap : twoRankParams.FitsCapacity := by
  intro s d; fin_cases s <;> fin_cases d <;> decide

/-- Initial distributed state for the 2-rank asymmetric example. Every BF16 cell literal
(`0, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 97, 101`) is an integer in `[0, 128]`
and is exact in IEEE-754 `bf16`. -/
noncomputable def twoRankInit : DistState :=
  { (DistState.single default) with
    numRanks := 2
    cell := fun addr =>
      match addr.space, addr.region, addr.offset with
      | .global 0, { name := "send_buf" }, 0 => .of .bf16 (some 11)
      | .global 0, { name := "send_buf" }, 1 => .of .bf16 (some 13)
      | .global 0, { name := "send_buf" }, 2 => .of .bf16 (some 17)
      | .global 0, { name := "send_buf" }, 3 => .of .bf16 (some 19)
      | .global 0, { name := "send_buf" }, 4 => .of .bf16 (some 23)
      | .global 0, { name := "send_buf" }, 5 => .of .bf16 (some 29)
      | .global 1, { name := "send_buf" }, 0 => .of .bf16 (some 31)
      | .global 1, { name := "send_buf" }, 1 => .of .bf16 (some 37)
      | .global 1, { name := "send_buf" }, 2 => .of .bf16 (some 41)
      | .global 1, { name := "send_buf" }, 3 => .of .bf16 (some 43)
      | .global 1, { name := "send_buf" }, 4 => .of .bf16 (some 47)
      | .global 1, { name := "send_buf" }, 5 => .of .bf16 (some 53)
      | .global _, { name := "sync_flags" }, _ => .of .nat 0
      | .global _, { name := "done_flags" }, _ => .of .nat 0
      | .global 0, { name := "sentinel" }, 0 => .of .bf16 (some 97)
      | .global 1, { name := "sentinel" }, 0 => .of .bf16 (some 101)
      | _, _, _ => .of .bf16 (some 0) }

theorem twoRankInit_fresh : FreshFlags 2 twoRankInit := by
  intro d s; fin_cases d <;> fin_cases s <;> exact ⟨rfl, rfl⟩

/-! ## 6. Negative controls (arbitrary `w : CellWrites`) -/

private def AllGpuNoBar (h : History) : Prop :=
  ∀ (i : Nat) (occ : Occurrence), h[i]? = some occ →
    (∀ a, occ.program? = some a → occ.owner = a) ∧
    (∀ a t s, occ ≠ .delivered a t s) ∧
    (∀ a t, occ.event? ≠ some (a, .initiate t)) ∧
    (∀ (a : Agent) (ev : Event), occ.event? = some (a, ev) →
      ev.bump? = none ∧
      (∀ c m, ev.releaseOf? = some (c, m) → m = .plain ∨ ∃ o, m = .atomic .gpu o) ∧
      (∀ c m, ev.acquireOf? = some (c, m) → m = .plain ∨ ∃ o, m = .atomic .gpu o))

private theorem AllGpuNoBar.directHB_same_rank {l : Launch PC} {h : History} {p : Addr}
    {i j : Nat} {x y : Occurrence}
    (hinv : AllGpuNoBar h) (hx : h[i]? = some x) (hy : h[j]? = some y)
    (hdir : DirectHB l h p i j) : x.owner.rankOf = y.owner.rankOf := by
  obtain ⟨x', y', hx', hy', _, hcase⟩ := hdir
  rw [hx] at hx'; cases hx'
  rw [hy] at hy'; cases hy'
  rcases hinv i x hx with ⟨hownX, hndX, hniX, hevX⟩
  rcases hinv j y hy with ⟨hownY, hndY, _, hevY⟩
  rcases hcase with ⟨a, hpx, hpy⟩ | hround | ⟨a, t, hinit, _⟩ |
      ⟨a, b, c, m, hex, hey, _, _, hsync⟩ | hcnt | hbar | hquiet
  · rw [hownX a hpx, hownY a hpy]
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hAt, _⟩ := hround
    obtain ⟨occ, hocc, hev⟩ := Option.bind_eq_some_iff.mp hAt
    have hnb := (hinv _ occ hocc).2.2.2 _ _ hev
    simp [Event.bump?] at hnb
  · exact (hniX a t hinit).elim
  · obtain ⟨c', m1, m2, hr1, ha2, hp⟩ := hsync
    rcases hevX a.1 a.2 hex with ⟨_, hrG, _⟩
    rcases hevY b.1 b.2 hey with ⟨_, _, haG⟩
    have hownA : x.owner = a.1 := by
      cases x with
      | segment _ _ _ => simp [Occurrence.event?] at hex
      | issued _ em => simp [Occurrence.event?] at hex; rw [← hex]; rfl
      | delivered a' t' s' => exact (hndX a' t' s' rfl).elim
    have hownB : y.owner = b.1 := by
      cases y with
      | segment _ _ _ => simp [Occurrence.event?] at hey
      | issued _ em => simp [Occurrence.event?] at hey; rw [← hey]; rfl
      | delivered a' t' s' => exact (hndY a' t' s' rfl).elim
    rcases hrG c' m1 hr1 with rfl | ⟨o1, rfl⟩
    · simp [Mode.Pairs] at hp
    · rcases haG c' m2 ha2 with rfl | ⟨o2, rfl⟩
      · simp [Mode.Pairs] at hp
      · simp only [Mode.Pairs, Scope.covers] at hp
        rw [hownA, hownB]; exact hp.2.2.1
  · obtain ⟨a, ev, _, _, _, _, _, _, _, _, hAt, hbump, _⟩ := hcnt
    obtain ⟨occ, hocc, hev⟩ := Option.bind_eq_some_iff.mp hAt
    have hnb := ((hinv _ occ hocc).2.2.2 a ev hev).1
    rw [hnb] at hbump; cases hbump
  · obtain ⟨a, t, s, _, _, _, hdel, _⟩ := hbar
    exact ((hinv i _ hdel).2.1 a t s rfl).elim
  · obtain ⟨a, t, s, _, _, _, _, _, hdel, _⟩ := hquiet
    exact ((hinv i _ hdel).2.1 a t s rfl).elim

private theorem AllGpuNoBar.hb_same_rank {l : Launch PC} {h : History} {p : Addr}
    {i j : Nat} {x y : Occurrence}
    (hinv : AllGpuNoBar h) (hx : h[i]? = some x) (hy : h[j]? = some y)
    (hhb : HB l h p i j) : x.owner.rankOf = y.owner.rankOf := by
  induction hhb generalizing y with
  | single hdir => exact hinv.directHB_same_rank hx hy hdir
  | tail _ hbc ih =>
    have ⟨z, _, hz, _, _, _⟩ := hbc
    exact (ih hz).trans (hinv.directHB_same_rank hz hy hbc)

private theorem gpuScopeLaunch_allGpuNoBar {p : Params} {w : CellWrites}
    {init : DistState} {sched : Schedule} {f : Config PC}
    (run : Run (gpuScopeLaunch p w) ((gpuScopeLaunch p w).initial init) sched f) :
    AllGpuNoBar f.history := by
  have hgoalEv : ∀ ev : Event,
      ((∃ k q, ev = .access k q .plain) ∨
       (∃ k q o, ev = .access k q (.atomic .gpu o)) ∨
       (∃ q cmp n o, ev = .wait (.word q) cmp n (.atomic .gpu o))) →
      ev.bump? = none ∧
      (∀ tr, ev ≠ .initiate tr) ∧
      (∀ c m, ev.releaseOf? = some (c, m) → m = .plain ∨ ∃ o, m = .atomic .gpu o) ∧
      (∀ c m, ev.acquireOf? = some (c, m) → m = .plain ∨ ∃ o, m = .atomic .gpu o) := by
    rintro ev (⟨k, q, rfl⟩ | ⟨k, q, o, rfl⟩ | ⟨q, cmp, n, o, rfl⟩)
    · refine ⟨rfl, (fun _ h => by cases h), ?_, ?_⟩
      · intro c m hm; simp [Event.releaseOf?] at hm; exact Or.inl hm.2.2.symm
      · intro c m hm; simp [Event.acquireOf?] at hm; exact Or.inl hm.2.2.symm
    · refine ⟨rfl, (fun _ h => by cases h), ?_, ?_⟩
      · intro c m hm; simp [Event.releaseOf?] at hm; exact Or.inr ⟨o, hm.2.2.symm⟩
      · intro c m hm; simp [Event.acquireOf?] at hm; exact Or.inr ⟨o, hm.2.2.symm⟩
    · refine ⟨rfl, (fun _ h => by cases h), ?_, ?_⟩
      · intro c m hm; simp [Event.releaseOf?] at hm
      · intro c m hm; simp [Event.acquireOf?] at hm; exact Or.inr ⟨o, hm.2.symm⟩
  have hstepNextGpu : ∀ a pc h t k,
      stepNext p gpuScopeSyncConfig a pc = .emitGroup h t k →
      h.actor = a ∧ t = [] ∧ h.event.bump? = none ∧
      (∀ t', h.event ≠ .initiate t') ∧
      (∀ c m, h.event.releaseOf? = some (c, m) → m = .plain ∨ ∃ o, m = .atomic .gpu o) ∧
      (∀ c m, h.event.acquireOf? = some (c, m) → m = .plain ∨ ∃ o, m = .atomic .gpu o) := by
    intro a pc h t k heq
    have hshape : h.actor = a ∧ t = [] ∧
        ((∃ k' q, h.event = .access k' q .plain) ∨
         (∃ k' q o, h.event = .access k' q (.atomic .gpu o)) ∨
         (∃ q cmp n o, h.event = .wait (.word q) cmp n (.atomic .gpu o))) := by
      cases pc with
      | sendLoad s d idx =>
        simp only [stepNext, gpuScopeSyncConfig] at heq
        split at heq
        · split at heq
          · split at heq <;> cases heq
            · exact ⟨rfl, rfl, Or.inl ⟨_, _, rfl⟩⟩
            · exact ⟨rfl, rfl, Or.inr (Or.inl ⟨_, _, _, rfl⟩)⟩
          · cases heq
        · cases heq
      | sendStore s d idx val =>
        simp only [stepNext] at heq
        split at heq
        · split at heq
          · cases heq; exact ⟨rfl, rfl, Or.inl ⟨_, _, rfl⟩⟩
          · cases heq
        · cases heq
      | sendRelease s d =>
        simp only [stepNext, gpuScopeSyncConfig] at heq
        split at heq
        · split at heq
          · cases heq; exact ⟨rfl, rfl, Or.inr (Or.inl ⟨_, _, _, rfl⟩)⟩
          · cases heq
        · cases heq
      | recvWaitSync d s =>
        simp only [stepNext, gpuScopeSyncConfig] at heq
        split at heq
        · split at heq
          · cases heq; exact ⟨rfl, rfl, Or.inr (Or.inr ⟨_, _, _, _, rfl⟩)⟩
          · cases heq
        · cases heq
      | recvLoad d s idx =>
        simp only [stepNext] at heq
        split at heq
        · split at heq
          · cases heq; exact ⟨rfl, rfl, Or.inl ⟨_, _, rfl⟩⟩
          · cases heq
        · cases heq
      | recvStore d s idx val =>
        simp only [stepNext] at heq
        split at heq
        · split at heq
          · cases heq; exact ⟨rfl, rfl, Or.inl ⟨_, _, rfl⟩⟩
          · cases heq
        · cases heq
      | recvReleaseDone d s =>
        simp only [stepNext, gpuScopeSyncConfig] at heq
        split at heq
        · split at heq
          · cases heq; exact ⟨rfl, rfl, Or.inr (Or.inl ⟨_, _, _, rfl⟩)⟩
          · cases heq
        · cases heq
      | recvWaitDone d s =>
        simp only [stepNext, gpuScopeSyncConfig] at heq
        split at heq
        · split at heq
          · cases heq; exact ⟨rfl, rfl, Or.inr (Or.inr ⟨_, _, _, _, rfl⟩)⟩
          · cases heq
        · cases heq
      | done => cases heq
    obtain ⟨h1, h2, h3⟩ := hshape
    obtain ⟨g1, g2, g3, g4⟩ := hgoalEv h.event h3
    exact ⟨h1, h2, g1, g2, g3, g4⟩
  let Inv := fun (s : Config PC) =>
    AllGpuNoBar s.history ∧ s.pending = [] ∧
    ∀ a h t k, s.pc a = some (.waiting h t k) →
      h.actor = a ∧ t = [] ∧ h.event.bump? = none ∧
      (∀ t', h.event ≠ .initiate t') ∧
      (∀ c m, h.event.releaseOf? = some (c, m) → m = .plain ∨ ∃ o, m = .atomic .gpu o) ∧
      (∀ c m, h.event.acquireOf? = some (c, m) → m = .plain ∨ ∃ o, m = .atomic .gpu o)
  have hinit : Inv ((gpuScopeLaunch p w).initial init) := by
    refine ⟨fun i occ hi => by simp [Launch.initial] at hi, rfl, fun a h t k hp => ?_⟩
    simp only [Launch.initial, gpuScopeLaunch, launchCfg] at hp
    cases hs : startPC p gpuScopeSyncConfig a <;> simp [hs] at hp
  have hpres : ∀ {s u : Config PC} {c}, Inv s →
      VeriTile.Dist.step (gpuScopeLaunch p w) s c u → Inv u := by
    intro s u c ⟨hG, hP, hW⟩ mv
    cases mv with
    | @deliver _ _ _ _ _ hout => rw [hP] at hout; simp at hout
    | @segment a pc seg _ atPC segEq _ _ _ =>
      simp only [gpuScopeLaunch, launchCfg, idleSegment] at segEq; subst segEq
      refine ⟨fun i occ hi => ?_, hP, fun b h t k hp => ?_⟩
      · rcases getElem?_append_cases hi with ⟨_, hgi⟩ | ⟨_, rfl⟩
        · exact hG i occ hgi
        · exact ⟨(fun b hb => by simp [Occurrence.program?] at hb; exact hb),
            (fun _ _ _ h0 => by cases h0),
            (fun _ _ h0 => by simp [Occurrence.event?] at h0),
            (fun _ _ h0 => by simp [Occurrence.event?] at h0)⟩
      · by_cases hba : b = a
        · subst hba
          simp only [Function.update_self] at hp
          cases hnx : stepNext p gpuScopeSyncConfig b pc with
          | emitGroup h0 t0 k0 =>
            simp [gpuScopeLaunch, launchCfg, hnx, Next.cursor] at hp
            rcases hp with ⟨rfl, rfl, rfl⟩
            exact hstepNextGpu b pc h0 t0 k0 hnx
          | finish =>
            simp [gpuScopeLaunch, launchCfg, hnx, Next.cursor] at hp
        · simp only [Function.update_of_ne hba] at hp; exact hW b h t k hp
    | @fire a h t k _ _ atPC _ events =>
      obtain ⟨hact, rfl, hnb, hni, hrg, hag⟩ := hW a h t k atPC
      cases events with
      | @cons _ _ _ pend' _ _ _ _ _ _ _ fire rest =>
        cases rest with
        | nil =>
          have hP' : pend' = [] := by
            cases fire with
            | initiate _ tr _ => exact (hni tr rfl).elim
            | _ => exact hP
          refine ⟨fun i occ hi => ?_, hP', fun b h' t' k' hp => ?_⟩
          · rcases getElem?_append_cases hi with ⟨_, hgi⟩ | ⟨_, rfl⟩
            · exact hG i occ hgi
            · exact ⟨(fun b hb => by simp [Occurrence.program?] at hb; subst hb; exact hact),
                (fun _ _ _ h0 => by cases h0),
                (fun b t' h0 => by
                  simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at h0
                  exact hni t' h0.2),
                (fun b ev h0 => by
                  simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at h0
                  rcases h0 with ⟨_, rfl⟩; exact ⟨hnb, hrg, hag⟩)⟩
          · by_cases hba : b = a
            · subst hba; simp at hp
            · simp only [Function.update_of_ne hba] at hp; exact hW b h' t' k' hp
  suffices h : Inv f from h.1
  generalize h0 : (gpuScopeLaunch p w).initial init = s0 at run hinit
  clear h0
  induction run with
  | nil => exact hinit
  | cons first _ ih => exact ih (hpres hinit first)

private def PlainPrefix (h : History) (bound : Nat) : Prop :=
  ∀ i occ, i ≤ bound → h[i]? = some occ →
    (∀ a, occ.program? = some a → occ.owner = a) ∧
    (∀ a t s, occ ≠ .delivered a t s) ∧
    (∀ a t, occ.event? ≠ some (a, .initiate t)) ∧
    (∀ a ev, occ.event? = some (a, ev) →
      ev.bump? = none ∧
      (∀ c m, ev.releaseOf? = some (c, m) → m = .plain) ∧
      (∀ c m, ev.acquireOf? = some (c, m) → m = .plain))

private theorem PlainPrefix.directHB_same_owner {l : Launch PC} {h : History} {p : Addr}
    {bound i j : Nat} {x y : Occurrence}
    (hpre : PlainPrefix h bound) (hj : j ≤ bound)
    (hx : h[i]? = some x) (hy : h[j]? = some y)
    (hdir : DirectHB l h p i j) : x.owner = y.owner := by
  obtain ⟨x', y', hx', hy', hij, hcase⟩ := hdir
  rw [hx] at hx'; cases hx'
  rw [hy] at hy'; cases hy'
  have hi : i ≤ bound := by omega
  rcases hpre i x hi hx with ⟨hownX, _, hniX, hevX⟩
  rcases hpre j y hj hy with ⟨hownY, _, _, _⟩
  rcases hcase with ⟨a, hpx, hpy⟩ | hround | ⟨a, t, hinit, _⟩ |
      ⟨a, b, c, m, hex, _, _, _, hsync⟩ | hcnt | hbar | hquiet
  · rw [hownX a hpx, hownY a hpy]
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hAt, _⟩ := hround
    obtain ⟨occ, hocc, hev⟩ := Option.bind_eq_some_iff.mp hAt
    have hnb := (hpre i occ hi hocc).2.2.2 _ _ hev
    simp [Event.bump?] at hnb
  · exact (hniX a t hinit).elim
  · obtain ⟨c', m1, m2, hr1, _, hp⟩ := hsync
    have hm1 := (hevX a.1 a.2 hex).2.1 c' m1 hr1
    subst hm1; simp [Mode.Pairs] at hp
  · obtain ⟨a, ev, _, _, _, _, _, _, _, _, hAt, hbump, _⟩ := hcnt
    obtain ⟨occ, hocc, hev⟩ := Option.bind_eq_some_iff.mp hAt
    have hnb := ((hpre i occ hi hocc).2.2.2 a ev hev).1
    rw [hnb] at hbump; cases hbump
  · obtain ⟨a, t, s, _, _, _, hdel, _⟩ := hbar
    exact ((hpre i _ hi hdel).2.1 a t s rfl).elim
  · obtain ⟨a, t, s, _, _, _, _, _, hdel, _⟩ := hquiet
    exact ((hpre i _ hi hdel).2.1 a t s rfl).elim

private theorem PlainPrefix.hb_same_owner {l : Launch PC} {h : History} {p : Addr}
    {bound i j : Nat} {x y : Occurrence}
    (hpre : PlainPrefix h bound) (hj : j ≤ bound)
    (hx : h[i]? = some x) (hy : h[j]? = some y)
    (hhb : HB l h p i j) : x.owner = y.owner := by
  induction hhb generalizing y with
  | single hdir => exact hpre.directHB_same_owner hj hx hy hdir
  | tail _ hbc ih =>
    have ⟨z, _, hz, _, hlt, _⟩ := hbc
    exact (ih (by omega) hz).trans (hpre.directHB_same_owner hj hz hy hbc)

/-! ### Minimal 2-rank unit geometry (`W = 2, M = 1, H = 1`) for sharp negative controls -/

/-- Minimal 2-rank all-to-all geometry (`W = 2, M = 1, H = 1`, `count s d = 1` for all `s, d`). -/
def negParams : Params := ⟨2, 1, 1, fun _ _ => 1⟩

/-- Initial state for the 2-rank negative controls: rank 0 sends `[11, 17]`, rank 1 sends `[31, 41]`,
`recv_buf` and `output` start at `0`, flags start at `0`. All values are exact in `bf16`. -/
noncomputable def negInit : DistState :=
  { (DistState.single default) with
    numRanks := 2
    cell := fun addr =>
      match addr.space, addr.region, addr.offset with
      | .global 0, { name := "send_buf" }, 0 => .of .bf16 (some 11)
      | .global 0, { name := "send_buf" }, 1 => .of .bf16 (some 17)
      | .global 1, { name := "send_buf" }, 0 => .of .bf16 (some 31)
      | .global 1, { name := "send_buf" }, 1 => .of .bf16 (some 41)
      | .global _, { name := "sync_flags" }, _ => .of .nat 0
      | .global _, { name := "done_flags" }, _ => .of .nat 0
      | _, _, _ => .of .bf16 (some 0) }

private theorem run_seg {p : Params} {cfg : SyncConfig} {w : CellWrites}
    {c : Config PC} {a : Agent} {pc : PC}
    (hpc : c.pc a = some (.ready pc)) :
    VeriTile.Dist.step (launchCfg p cfg w) c (.agent a)
      { mem := c.mem
        history := c.history ++ [.segment a ∅ ∅]
        pending := c.pending,
        pc := Function.update c.pc a (stepNext p cfg a pc).cursor } :=
  VeriTile.Dist.step.segment (seg := idleSegment a) hpc rfl rfl
    (fun _ hp => by simp [idleSegment] at hp) rfl

private theorem run_fire_load {p : Params} {cfg : SyncConfig} {w : CellWrites}
    {c : Config PC} {a : Agent} {addr : Addr} {k : List (Option MemCell) → PC}
    (hpc : c.pc a = some (.waiting ⟨a, .access .load addr .plain, .noValue⟩ [] k))
    (hpend : c.pending = []) (hno : NoInitiates c.history)
    (hacc : AccessibleAt isSymm a addr) :
    VeriTile.Dist.step (launchCfg p cfg w) c (.agent a)
      { mem := c.mem
        history := c.history ++ [.issued a ⟨a, .access .load addr .plain, .noValue⟩]
        pending := c.pending,
        pc := Function.update c.pc a (some (.ready (k [some (c.mem.cell addr)]))) } := by
  have haccE : (Event.access .load addr .plain).AccessibleBy isSymm a := fun _ _ _ hm => by
    simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
    rcases hm with ⟨_, rfl, _⟩; exact hacc
  exact VeriTile.Dist.step.fire hpc
    (fun x hx => by simp only [List.mem_singleton] at hx; subst hx; exact agent_within_self _)
    (.cons haccE (fun _ q _ _ => not_inFlight_of_noInitiates hno q)
      (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [hpend] at ho)
      (.load a addr .plain) (.nil _))

private theorem run_fire_store {p : Params} {cfg : SyncConfig} {w : CellWrites}
    {c : Config PC} {a : Agent} {addr : Addr} {m : Dist.Mode} {v : MemCell} {k : List (Option MemCell) → PC}
    (hpc : c.pc a = some (.waiting ⟨a, .access .store addr m, .store v⟩ [] k))
    (hpend : c.pending = []) (hno : NoInitiates c.history)
    (hacc : AccessibleAt isSymm a addr) :
    VeriTile.Dist.step (launchCfg p cfg w) c (.agent a)
      { mem := w.put c.mem addr v
        history := c.history ++ [.issued a ⟨a, .access .store addr m, .store v⟩]
        pending := c.pending,
        pc := Function.update c.pc a (some (.ready (k [none]))) } := by
  have haccE : (Event.access .store addr m).AccessibleBy isSymm a := fun _ _ _ hm => by
    simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
    rcases hm with ⟨_, rfl, _⟩; exact hacc
  exact VeriTile.Dist.step.fire hpc
    (fun x hx => by simp only [List.mem_singleton] at hx; subst hx; exact agent_within_self _)
    (.cons haccE (fun _ q _ _ => not_inFlight_of_noInitiates hno q)
      (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [hpend] at ho)
      (.store a addr m v) (.nil _))

private theorem run_fire_wait_eq {p : Params} {cfg : SyncConfig} {w : CellWrites}
    {c : Config PC} {a : Agent} {addr : Addr} {n : Nat} {m : Dist.Mode} {k : List (Option MemCell) → PC}
    (hpc : c.pc a = some (.waiting ⟨a, .wait (.word addr) .eq n m, .noValue⟩ [] k))
    (hpend : c.pending = []) (hno : NoInitiates c.history)
    (hacc : AccessibleAt isSymm a addr)
    (hval : c.mem.cell addr = .of .nat n) :
    VeriTile.Dist.step (launchCfg p cfg w) c (.agent a)
      { mem := c.mem
        history := c.history ++ [.issued a ⟨a, .wait (.word addr) .eq n m, .noValue⟩]
        pending := c.pending,
        pc := Function.update c.pc a (some (.ready (k [some (.of .nat n)]))) } := by
  have haccE : (Event.wait (.word addr) .eq n m).AccessibleBy isSymm a := fun _ _ _ hm => by
    simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
    rcases hm with ⟨_, rfl, _⟩; exact hacc
  exact VeriTile.Dist.step.fire hpc
    (fun x hx => by simp only [List.mem_singleton] at hx; subst hx; exact agent_within_self _)
    (.cons haccE (fun _ q _ _ => not_inFlight_of_noInitiates hno q)
      (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [hpend] at ho)
      (.wait a (.word addr) .eq n m n
        (by simp only [Machine.count?]; rw [hval]; rfl) (by simp [Cmp.holds]))
      (.nil _))

private theorem runTrans {l : Launch P} {s t u : Config P} {cs₁ cs₂ : Schedule}
    (r₁ : Run l s cs₁ t) (r₂ : Run l t cs₂ u) : Run l s (cs₁ ++ cs₂) u := by
  induction r₁ with
  | nil => exact r₂
  | cons h _ ih => exact .cons h (ih r₂)

private theorem noInit_append_seg {h : History} {a : Agent} (hno : NoInitiates h) :
    NoInitiates (h ++ [.segment a ∅ ∅]) := by
  intro x hx b t hev
  simp only [List.mem_append, List.mem_singleton] at hx
  rcases hx with hx | rfl
  · exact hno x hx b t hev
  · simp [Occurrence.event?] at hev

private theorem noInit_append_ev {h : History} {a : Agent} {em : Emission}
    (hno : NoInitiates h) (hni : ∀ t, em.event ≠ .initiate t) :
    NoInitiates (h ++ [.issued a em]) := by
  intro x hx b t hev
  simp only [List.mem_append, List.mem_singleton] at hx
  rcases hx with hx | rfl
  · exact hno x hx b t hev
  · simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hev
    exact hni t hev.2

private theorem run_neg_sender {cfg : SyncConfig} {w : CellWrites}
    {c : Config PC} {s d : Fin 2}
    (hpend : c.pending = []) (hno : NoInitiates c.history)
    (hpc : c.pc (sendAgent negParams s d) = some (.ready (.sendLoad s.val d.val 0))) :
    ∃ (v : MemCell) (cs : Schedule),
      let a := sendAgent negParams s d
      let emLoad : Emission := ⟨a, .access .load (negParams.sendCell s d 0) .plain, .noValue⟩
      let emStore : Emission := ⟨a, .access .store (negParams.recvCell s d 0) .plain, .store v⟩
      let emRel : Emission := ⟨a, .access .store (syncFlagAddr d s) (.atomic cfg.flagScope .release),
        .store (.of .nat 1)⟩
      let c' : Config PC := {
        mem := w.put (w.put c.mem (negParams.recvCell s d 0) v) (syncFlagAddr d s) (.of .nat 1)
        history := c.history ++ [.segment a ∅ ∅, .issued a emLoad, .segment a ∅ ∅, .issued a emStore,
          .segment a ∅ ∅, .issued a emRel, .segment a ∅ ∅]
        pending := [],
        pc := Function.update c.pc a none
      }
      Run (launchCfg negParams cfg w) c cs c' ∧ NoInitiates c'.history := by
  let a := sendAgent negParams s d
  let v := c.mem.cell (negParams.sendCell s d 0)
  let emLoad : Emission := ⟨a, .access .load (negParams.sendCell s d 0) .plain, .noValue⟩
  let emStore : Emission := ⟨a, .access .store (negParams.recvCell s d 0) .plain, .store v⟩
  let emRel : Emission := ⟨a, .access .store (syncFlagAddr d s) (.atomic cfg.flagScope .release),
    .store (.of .nat 1)⟩
  let c' : Config PC := {
    mem := w.put (w.put c.mem (negParams.recvCell s d 0) v) (syncFlagAddr d s) (.of .nat 1)
    history := c.history ++ [.segment a ∅ ∅, .issued a emLoad, .segment a ∅ ∅, .issued a emStore,
      .segment a ∅ ∅, .issued a emRel, .segment a ∅ ∅]
    pending := [],
    pc := Function.update c.pc a none
  }
  refine ⟨v, ?_⟩
  let c1 : Config PC :=
    { mem := c.mem, history := c.history ++ [.segment a ∅ ∅], pending := c.pending,
      pc := Function.update c.pc a (stepNext negParams cfg a (.sendLoad s.val d.val 0)).cursor }
  have h1 : VeriTile.Dist.step (launchCfg negParams cfg w) c (.agent a) c1 := run_seg hpc
  have hpc1 : c1.pc a =
      some (.waiting emLoad [] fun vs => match vs with | [some v] => .sendStore s.val d.val 0 v | _ => .done) := by
    simp only [c1, Function.update_self, stepNext, s.isLt, d.isLt, ↓reduceDIte, negParams,
      Nat.mul_one, Nat.zero_lt_one, ↓reduceIte, Next.cursor, emLoad]
    rfl
  have hno1 : NoInitiates c1.history := noInit_append_seg (a := a) hno
  let c2 : Config PC :=
    { mem := c1.mem, history := c1.history ++ [.issued a emLoad], pending := c1.pending,
      pc := Function.update c1.pc a (some (.ready (.sendStore s.val d.val 0 v))) }
  have h2 : VeriTile.Dist.step (launchCfg negParams cfg w) c1 (.agent a) c2 :=
    run_fire_load (p := negParams) (cfg := cfg) (w := w) (c := c1) hpc1 hpend hno1 cta_global_acc_own
  have hpc2 : c2.pc a = some (.ready (.sendStore s.val d.val 0 v)) := by simp [c2, Function.update_self]
  have hno2 : NoInitiates c2.history := noInit_append_ev (a := a) (em := emLoad) hno1 (fun _ h => by cases h)
  let c3 : Config PC :=
    { mem := c2.mem, history := c2.history ++ [.segment a ∅ ∅], pending := c2.pending,
      pc := Function.update c2.pc a (stepNext negParams cfg a (.sendStore s.val d.val 0 v)).cursor }
  have h3 : VeriTile.Dist.step (launchCfg negParams cfg w) c2 (.agent a) c3 :=
    run_seg (p := negParams) (cfg := cfg) (w := w) (c := c2) hpc2
  have hpc3 : c3.pc a = some (.waiting emStore [] fun _ => .sendRelease s.val d.val) := by
    simp only [c3, Function.update_self, stepNext, s.isLt, d.isLt, ↓reduceDIte, negParams,
      Nat.mul_one, Nat.zero_add, lt_self_iff_false, ↓reduceIte, Next.cursor, emStore]
  have hno3 : NoInitiates c3.history := noInit_append_seg (a := a) hno2
  let c4 : Config PC :=
    { mem := w.put c3.mem (negParams.recvCell s d 0) v,
      history := c3.history ++ [.issued a emStore], pending := c3.pending,
      pc := Function.update c3.pc a (some (.ready (.sendRelease s.val d.val))) }
  have h4 : VeriTile.Dist.step (launchCfg negParams cfg w) c3 (.agent a) c4 :=
    run_fire_store (p := negParams) (cfg := cfg) (w := w) (c := c3) hpc3 hpend hno3 (cta_global_acc_symm rfl)
  have hpc4 : c4.pc a = some (.ready (.sendRelease s.val d.val)) := by simp [c4, Function.update_self]
  have hno4 : NoInitiates c4.history := noInit_append_ev (a := a) (em := emStore) hno3 (fun _ h => by cases h)
  let c5 : Config PC :=
    { mem := c4.mem, history := c4.history ++ [.segment a ∅ ∅], pending := c4.pending,
      pc := Function.update c4.pc a (stepNext negParams cfg a (.sendRelease s.val d.val)).cursor }
  have h5 : VeriTile.Dist.step (launchCfg negParams cfg w) c4 (.agent a) c5 :=
    run_seg (p := negParams) (cfg := cfg) (w := w) (c := c4) hpc4
  have hpc5 : c5.pc a = some (.waiting emRel [] fun _ => .done) := by
    simp [c5, Function.update_self, stepNext, s.isLt, d.isLt, negParams, Next.cursor, emRel]
  have hno5 : NoInitiates c5.history := noInit_append_seg (a := a) hno4
  let c6 : Config PC :=
    { mem := w.put c5.mem (syncFlagAddr d s) (.of .nat 1),
      history := c5.history ++ [.issued a emRel], pending := c5.pending,
      pc := Function.update c5.pc a (some (.ready .done)) }
  have h6 : VeriTile.Dist.step (launchCfg negParams cfg w) c5 (.agent a) c6 :=
    run_fire_store (p := negParams) (cfg := cfg) (w := w) (c := c5) hpc5 hpend hno5 (cta_global_acc_symm rfl)
  have hpc6 : c6.pc a = some (.ready .done) := by simp [c6, Function.update_self]
  have hno6 : NoInitiates c6.history := noInit_append_ev (a := a) (em := emRel) hno5 (fun _ h => by cases h)
  let c7 : Config PC :=
    { mem := c6.mem, history := c6.history ++ [.segment a ∅ ∅], pending := c6.pending,
      pc := Function.update c6.pc a (stepNext negParams cfg a .done).cursor }
  have h7 : VeriTile.Dist.step (launchCfg negParams cfg w) c6 (.agent a) c7 :=
    run_seg (p := negParams) (cfg := cfg) (w := w) (c := c6) hpc6
  have hno7 : NoInitiates c7.history := noInit_append_seg (a := a) hno6
  have hrun : Run (launchCfg negParams cfg w) c _ c7 :=
    .cons h1 (.cons h2 (.cons h3 (.cons h4 (.cons h5 (.cons h6 (.cons h7 (.nil _)))))))
  have hcfgEq : c7 = c' := by
    simp only [c7, c6, c5, c4, c3, c2, c1, c', hpend, stepNext, Next.cursor, List.append_assoc,
      List.cons_append, List.nil_append, Function.update_idem]
  rw [hcfgEq] at hrun hno7
  exact ⟨_, hrun, hno7⟩

private theorem run_neg_recv_body {cfg : SyncConfig} {w : CellWrites}
    {c : Config PC} {d s : Fin 2}
    (hpend : c.pending = []) (hno : NoInitiates c.history)
    (hpc : c.pc (recvAgent negParams d s) = some (.ready (.recvLoad d.val s.val 0))) :
    ∃ (v : MemCell) (cs : Schedule),
      let a := recvAgent negParams d s
      let emLoad : Emission := ⟨a, .access .load (negParams.recvCell s d 0) .plain, .noValue⟩
      let emStore : Emission := ⟨a, .access .store (negParams.outCell d s 0) .plain, .store v⟩
      let emRel : Emission := ⟨a, .access .store (doneFlagAddr s d) (.atomic cfg.flagScope .release),
        .store (.of .nat 1)⟩
      let c' : Config PC := {
        mem := w.put (w.put c.mem (negParams.outCell d s 0) v) (doneFlagAddr s d) (.of .nat 1)
        history := c.history ++ [.segment a ∅ ∅, .issued a emLoad, .segment a ∅ ∅, .issued a emStore,
          .segment a ∅ ∅, .issued a emRel]
        pending := [],
        pc := Function.update c.pc a (some (.ready (.recvWaitDone d.val s.val)))
      }
      Run (launchCfg negParams cfg w) c cs c' ∧ NoInitiates c'.history := by
  let a := recvAgent negParams d s
  let v := c.mem.cell (negParams.recvCell s d 0)
  let emLoad : Emission := ⟨a, .access .load (negParams.recvCell s d 0) .plain, .noValue⟩
  let emStore : Emission := ⟨a, .access .store (negParams.outCell d s 0) .plain, .store v⟩
  let emRel : Emission := ⟨a, .access .store (doneFlagAddr s d) (.atomic cfg.flagScope .release),
    .store (.of .nat 1)⟩
  let c' : Config PC := {
    mem := w.put (w.put c.mem (negParams.outCell d s 0) v) (doneFlagAddr s d) (.of .nat 1)
    history := c.history ++ [.segment a ∅ ∅, .issued a emLoad, .segment a ∅ ∅, .issued a emStore,
      .segment a ∅ ∅, .issued a emRel]
    pending := [],
    pc := Function.update c.pc a (some (.ready (.recvWaitDone d.val s.val)))
  }
  refine ⟨v, ?_⟩
  let c1 : Config PC :=
    { mem := c.mem, history := c.history ++ [.segment a ∅ ∅], pending := c.pending,
      pc := Function.update c.pc a (stepNext negParams cfg a (.recvLoad d.val s.val 0)).cursor }
  have h1 : VeriTile.Dist.step (launchCfg negParams cfg w) c (.agent a) c1 :=
    run_seg (p := negParams) (cfg := cfg) (w := w) (c := c) hpc
  have hpc1 : c1.pc a =
      some (.waiting emLoad [] fun vs => match vs with | [some v] => .recvStore d.val s.val 0 v | _ => .done) := by
    simp [c1, Function.update_self, stepNext, d.isLt, s.isLt, negParams, Next.cursor, emLoad]; rfl
  have hno1 : NoInitiates c1.history := noInit_append_seg (a := a) hno
  let c2 : Config PC :=
    { mem := c1.mem, history := c1.history ++ [.issued a emLoad], pending := c1.pending,
      pc := Function.update c1.pc a (some (.ready (.recvStore d.val s.val 0 v))) }
  have h2 : VeriTile.Dist.step (launchCfg negParams cfg w) c1 (.agent a) c2 :=
    run_fire_load (p := negParams) (cfg := cfg) (w := w) (c := c1) hpc1 hpend hno1 (cta_global_acc_symm rfl)
  have hpc2 : c2.pc a = some (.ready (.recvStore d.val s.val 0 v)) := by simp [c2, Function.update_self]
  have hno2 : NoInitiates c2.history := noInit_append_ev (a := a) (em := emLoad) hno1 (fun _ h => by cases h)
  let c3 : Config PC :=
    { mem := c2.mem, history := c2.history ++ [.segment a ∅ ∅], pending := c2.pending,
      pc := Function.update c2.pc a (stepNext negParams cfg a (.recvStore d.val s.val 0 v)).cursor }
  have h3 : VeriTile.Dist.step (launchCfg negParams cfg w) c2 (.agent a) c3 :=
    run_seg (p := negParams) (cfg := cfg) (w := w) (c := c2) hpc2
  have hpc3 : c3.pc a = some (.waiting emStore [] fun _ => .recvReleaseDone d.val s.val) := by
    simp only [c3, Function.update_self, stepNext, d.isLt, s.isLt, ↓reduceDIte, negParams,
      Nat.mul_one, Nat.zero_add, lt_self_iff_false, ↓reduceIte, Next.cursor, emStore]
  have hno3 : NoInitiates c3.history := noInit_append_seg (a := a) hno2
  let c4 : Config PC :=
    { mem := w.put c3.mem (negParams.outCell d s 0) v,
      history := c3.history ++ [.issued a emStore], pending := c3.pending,
      pc := Function.update c3.pc a (some (.ready (.recvReleaseDone d.val s.val))) }
  have h4 : VeriTile.Dist.step (launchCfg negParams cfg w) c3 (.agent a) c4 :=
    run_fire_store (p := negParams) (cfg := cfg) (w := w) (c := c3) hpc3 hpend hno3 cta_global_acc_own
  have hpc4 : c4.pc a = some (.ready (.recvReleaseDone d.val s.val)) := by simp [c4, Function.update_self]
  have hno4 : NoInitiates c4.history := noInit_append_ev (a := a) (em := emStore) hno3 (fun _ h => by cases h)
  let c5 : Config PC :=
    { mem := c4.mem, history := c4.history ++ [.segment a ∅ ∅], pending := c4.pending,
      pc := Function.update c4.pc a (stepNext negParams cfg a (.recvReleaseDone d.val s.val)).cursor }
  have h5 : VeriTile.Dist.step (launchCfg negParams cfg w) c4 (.agent a) c5 :=
    run_seg (p := negParams) (cfg := cfg) (w := w) (c := c4) hpc4
  have hpc5 : c5.pc a = some (.waiting emRel [] fun _ => .recvWaitDone d.val s.val) := by
    simp [c5, Function.update_self, stepNext, d.isLt, s.isLt, negParams, Next.cursor, emRel]
  have hno5 : NoInitiates c5.history := noInit_append_seg (a := a) hno4
  let c6 : Config PC :=
    { mem := w.put c5.mem (doneFlagAddr s d) (.of .nat 1),
      history := c5.history ++ [.issued a emRel], pending := c5.pending,
      pc := Function.update c5.pc a (some (.ready (.recvWaitDone d.val s.val))) }
  have h6 : VeriTile.Dist.step (launchCfg negParams cfg w) c5 (.agent a) c6 :=
    run_fire_store (p := negParams) (cfg := cfg) (w := w) (c := c5) hpc5 hpend hno5 (cta_global_acc_symm rfl)
  have hno6 : NoInitiates c6.history := noInit_append_ev (a := a) (em := emRel) hno5 (fun _ h => by cases h)
  have hrun : Run (launchCfg negParams cfg w) c _ c6 :=
    .cons h1 (.cons h2 (.cons h3 (.cons h4 (.cons h5 (.cons h6 (.nil _))))))
  have hcfgEq : c6 = c' := by
    simp only [c6, c5, c4, c3, c2, c1, c', hpend, List.append_assoc, List.cons_append,
      List.nil_append, Function.update_idem]
  rw [hcfgEq] at hrun hno6
  exact ⟨_, hrun, hno6⟩

private theorem run_neg_recv_waitSync {cfg : SyncConfig} {w : CellWrites}
    {c : Config PC} {d s : Fin 2}
    (hpend : c.pending = []) (hno : NoInitiates c.history)
    (hpc : c.pc (recvAgent negParams d s) = some (.ready (.recvWaitSync d.val s.val)))
    (hflag : c.mem.cell (syncFlagAddr d s) = .of .nat 1) :
    let a := recvAgent negParams d s
    let emWait : Emission := ⟨a, .wait (.word (syncFlagAddr d s)) .eq 1 (.atomic cfg.flagScope .acquire), .noValue⟩
    let c' : Config PC := {
      mem := c.mem
      history := c.history ++ [.segment a ∅ ∅, .issued a emWait]
      pending := [],
      pc := Function.update c.pc a (some (.ready (.recvLoad d.val s.val 0)))
    }
    ∃ cs, Run (launchCfg negParams cfg w) c cs c' ∧ NoInitiates c'.history := by
  intro a emWait c'
  let c1 : Config PC :=
    { mem := c.mem, history := c.history ++ [.segment a ∅ ∅], pending := c.pending,
      pc := Function.update c.pc a (stepNext negParams cfg a (.recvWaitSync d.val s.val)).cursor }
  have h1 : VeriTile.Dist.step (launchCfg negParams cfg w) c (.agent a) c1 :=
    run_seg (p := negParams) (cfg := cfg) (w := w) (c := c) hpc
  have hpc1 : c1.pc a = some (.waiting emWait [] fun _ => .recvLoad d.val s.val 0) := by
    simp only [c1, Function.update_self, stepNext, d.isLt, s.isLt, ↓reduceDIte, negParams,
      Nat.mul_one, Nat.zero_lt_one, ↓reduceIte, Next.cursor, emWait]
  have hno1 : NoInitiates c1.history := noInit_append_seg (a := a) hno
  let c2 : Config PC :=
    { mem := c1.mem, history := c1.history ++ [.issued a emWait], pending := c1.pending,
      pc := Function.update c1.pc a (some (.ready (.recvLoad d.val s.val 0))) }
  have h2 : VeriTile.Dist.step (launchCfg negParams cfg w) c1 (.agent a) c2 :=
    run_fire_wait_eq (p := negParams) (cfg := cfg) (w := w) (c := c1)
      hpc1 hpend hno1 (cta_global_acc_symm rfl) hflag
  have hno2 : NoInitiates c2.history := noInit_append_ev (a := a) (em := emWait) hno1 (fun _ h => by cases h)
  have hrun : Run (launchCfg negParams cfg w) c _ c2 := .cons h1 (.cons h2 (.nil _))
  have hcfgEq : c2 = c' := by
    simp only [c2, c1, c', hpend, List.append_assoc, List.cons_append, List.nil_append,
      Function.update_idem]
  rw [hcfgEq] at hrun
  exact ⟨_, hrun, by rw [← hcfgEq]; exact hno2⟩

private theorem run_neg_recv_finish {cfg : SyncConfig} {w : CellWrites}
    {c : Config PC} {d s : Fin 2}
    (hpend : c.pending = []) (hno : NoInitiates c.history)
    (hpc : c.pc (recvAgent negParams d s) = some (.ready (.recvWaitDone d.val s.val)))
    (hflag : c.mem.cell (doneFlagAddr d s) = .of .nat 1) :
    let a := recvAgent negParams d s
    let emWait : Emission := ⟨a, .wait (.word (doneFlagAddr d s)) .eq 1 (.atomic cfg.flagScope .acquire), .noValue⟩
    let c' : Config PC := {
      mem := c.mem
      history := c.history ++ [.segment a ∅ ∅, .issued a emWait, .segment a ∅ ∅]
      pending := [],
      pc := Function.update c.pc a none
    }
    ∃ cs, Run (launchCfg negParams cfg w) c cs c' ∧ NoInitiates c'.history := by
  intro a emWait c'
  let c1 : Config PC :=
    { mem := c.mem, history := c.history ++ [.segment a ∅ ∅], pending := c.pending,
      pc := Function.update c.pc a (stepNext negParams cfg a (.recvWaitDone d.val s.val)).cursor }
  have h1 : VeriTile.Dist.step (launchCfg negParams cfg w) c (.agent a) c1 :=
    run_seg (p := negParams) (cfg := cfg) (w := w) (c := c) hpc
  have hpc1 : c1.pc a = some (.waiting emWait [] fun _ => .done) := by
    simp [c1, Function.update_self, stepNext, d.isLt, s.isLt, negParams, Next.cursor, emWait]
  have hno1 : NoInitiates c1.history := noInit_append_seg (a := a) hno
  let c2 : Config PC :=
    { mem := c1.mem, history := c1.history ++ [.issued a emWait], pending := c1.pending,
      pc := Function.update c1.pc a (some (.ready .done)) }
  have h2 : VeriTile.Dist.step (launchCfg negParams cfg w) c1 (.agent a) c2 :=
    run_fire_wait_eq (p := negParams) (cfg := cfg) (w := w) (c := c1)
      hpc1 hpend hno1 (cta_global_acc_symm rfl) hflag
  have hpc2 : c2.pc a = some (.ready .done) := by simp [c2, Function.update_self]
  have hno2 : NoInitiates c2.history := noInit_append_ev (a := a) (em := emWait) hno1 (fun _ h => by cases h)
  let c3 : Config PC :=
    { mem := c2.mem, history := c2.history ++ [.segment a ∅ ∅], pending := c2.pending,
      pc := Function.update c2.pc a (stepNext negParams cfg a .done).cursor }
  have h3 : VeriTile.Dist.step (launchCfg negParams cfg w) c2 (.agent a) c3 :=
    run_seg (p := negParams) (cfg := cfg) (w := w) (c := c2) hpc2
  have hno3 : NoInitiates c3.history := noInit_append_seg (a := a) hno2
  have hrun : Run (launchCfg negParams cfg w) c _ c3 := .cons h1 (.cons h2 (.cons h3 (.nil _)))
  have hcfgEq : c3 = c' := by
    simp only [c3, c2, c1, c', hpend, stepNext, Next.cursor, List.append_assoc, List.cons_append,
      List.nil_append, Function.update_idem]
  rw [hcfgEq] at hrun
  exact ⟨_, hrun, by rw [← hcfgEq]; exact hno3⟩

private theorem neg_complete_of_updates {cfg : SyncConfig} {w : CellWrites}
    {mem : DistState} {hist : History} :
    let r0 : Fin 2 := ⟨0, by decide⟩
    let r1 : Fin 2 := ⟨1, by decide⟩
    let pc0 := ((launchCfg negParams cfg w).initial negInit).pc
    let pc8 := Function.update (Function.update (Function.update (Function.update
      (Function.update (Function.update (Function.update (Function.update pc0
        (sendAgent negParams r0 r0) none)
        (sendAgent negParams r0 r1) none)
        (sendAgent negParams r1 r0) none)
        (sendAgent negParams r1 r1) none)
        (recvAgent negParams r0 r0) none)
        (recvAgent negParams r0 r1) none)
        (recvAgent negParams r1 r0) none)
        (recvAgent negParams r1 r1) none
    Complete ({ mem := mem, history := hist, pending := [], pc := pc8 } : Config PC) := by
  refine ⟨fun a => ?_, by simp⟩
  cases a with
  | cta c =>
    cases c with
    | mk r pid =>
      cases pid with
      | nil =>
        have hne : ∀ x y, (Agent.cta ⟨r, []⟩ ≠ sendAgent negParams x y) ∧ (Agent.cta ⟨r, []⟩ ≠ recvAgent negParams x y) := by
          intro x y; constructor <;> simp [sendAgent, recvAgent]
        simp [Function.update_of_ne, hne, Launch.initial, launchCfg, startPC]
      | cons x xs =>
        cases xs with
        | cons y ys =>
          have hne : ∀ u v, (Agent.cta ⟨r, x :: y :: ys⟩ ≠ sendAgent negParams u v) ∧
              (Agent.cta ⟨r, x :: y :: ys⟩ ≠ recvAgent negParams u v) := by
            intro u v; constructor <;> simp [sendAgent, recvAgent]
          simp [Function.update_of_ne, hne, Launch.initial, launchCfg, startPC]
        | nil =>
          match r, x with
          | 0, 0 => simp [Function.update, sendAgent, recvAgent]
          | 0, 1 => simp [Function.update, sendAgent, recvAgent]
          | 0, 2 => simp [Function.update, recvAgent, negParams]
          | 0, 3 => simp [Function.update, recvAgent, negParams]
          | 1, 0 => simp [Function.update, sendAgent, recvAgent]
          | 1, 1 => simp [Function.update, sendAgent, recvAgent]
          | 1, 2 => simp [Function.update, recvAgent, negParams]
          | 1, 3 => simp [Function.update, recvAgent, negParams]
          | 0, n + 4 =>
            simp [Function.update, sendAgent, recvAgent, Launch.initial, launchCfg, startPC, negParams]
          | 1, n + 4 =>
            simp [Function.update, sendAgent, recvAgent, Launch.initial, launchCfg, startPC, negParams]
          | n + 2, _ =>
            simp [Function.update, sendAgent, recvAgent, Launch.initial, launchCfg, startPC, negParams]
  | _ =>
    simp [Function.update, sendAgent, recvAgent, Launch.initial, launchCfg, startPC]

private theorem run_neg_recv_stale_copy {w : CellWrites} {c : Config PC} {d s : Fin 2}
    (hpend : c.pending = []) (hno : NoInitiates c.history)
    (hpc : c.pc (recvAgent negParams d s) = some (.ready (.recvLoad d.val s.val 0)))
    (hval : c.mem.cell (negParams.recvCell s d 0) = .of .bf16 (some 0)) :
    let a := recvAgent negParams d s
    let emLoad : Emission := ⟨a, .access .load (negParams.recvCell s d 0) .plain, .noValue⟩
    let emStore : Emission := ⟨a, .access .store (negParams.outCell d s 0) .plain, .store (.of .bf16 (some 0))⟩
    let c' : Config PC := {
      mem := w.put c.mem (negParams.outCell d s 0) (.of .bf16 (some 0))
      history := c.history ++ [.segment a ∅ ∅, .issued a emLoad, .segment a ∅ ∅, .issued a emStore]
      pending := []
      pc := Function.update c.pc a (some (.ready (.recvReleaseDone d.val s.val)))
    }
    ∃ cs, Run (launchCfg negParams noWaitSyncConfig w) c cs c' ∧ NoInitiates c'.history := by
  intro a emLoad emStore c'
  let c1 : Config PC :=
    { mem := c.mem, history := c.history ++ [.segment a ∅ ∅], pending := c.pending,
      pc := Function.update c.pc a (stepNext negParams noWaitSyncConfig a (.recvLoad d.val s.val 0)).cursor }
  have h1 : VeriTile.Dist.step (launchCfg negParams noWaitSyncConfig w) c (.agent a) c1 :=
    run_seg (p := negParams) (cfg := noWaitSyncConfig) (w := w) (c := c) hpc
  have hpc1 : c1.pc a =
      some (.waiting emLoad [] fun vs => match vs with | [some v] => .recvStore d.val s.val 0 v | _ => .done) := by
    simp [c1, Function.update_self, stepNext, d.isLt, s.isLt, negParams, Next.cursor, emLoad]; rfl
  have hno1 : NoInitiates c1.history := noInit_append_seg (a := a) hno
  let c2 : Config PC :=
    { mem := c1.mem, history := c1.history ++ [.issued a emLoad], pending := c1.pending,
      pc := Function.update c1.pc a (some (.ready (.recvStore d.val s.val 0 (c1.mem.cell (negParams.recvCell s d 0))))) }
  have h2 : VeriTile.Dist.step (launchCfg negParams noWaitSyncConfig w) c1 (.agent a) c2 :=
    run_fire_load (p := negParams) (cfg := noWaitSyncConfig) (w := w) (c := c1) hpc1 hpend hno1 (cta_global_acc_symm rfl)
  have hpc2 : c2.pc a = some (.ready (.recvStore d.val s.val 0 (.of .bf16 (some 0)))) := by
    simp [c2, c1, Function.update_self, hval]
  have hno2 : NoInitiates c2.history := noInit_append_ev (a := a) (em := emLoad) hno1 (fun _ h => by cases h)
  let c3 : Config PC :=
    { mem := c2.mem, history := c2.history ++ [.segment a ∅ ∅], pending := c2.pending,
      pc := Function.update c2.pc a (stepNext negParams noWaitSyncConfig a (.recvStore d.val s.val 0 (.of .bf16 (some 0)))).cursor }
  have h3 : VeriTile.Dist.step (launchCfg negParams noWaitSyncConfig w) c2 (.agent a) c3 :=
    run_seg (p := negParams) (cfg := noWaitSyncConfig) (w := w) (c := c2) hpc2
  have hpc3 : c3.pc a = some (.waiting emStore [] fun _ => .recvReleaseDone d.val s.val) := by
    simp only [c3, Function.update_self, stepNext, d.isLt, s.isLt, ↓reduceDIte, negParams,
      Nat.mul_one, Nat.zero_add, lt_self_iff_false, ↓reduceIte, Next.cursor, emStore]
  have hno3 : NoInitiates c3.history := noInit_append_seg (a := a) hno2
  let c4 : Config PC :=
    { mem := w.put c3.mem (negParams.outCell d s 0) (.of .bf16 (some 0)),
      history := c3.history ++ [.issued a emStore], pending := c3.pending,
      pc := Function.update c3.pc a (some (.ready (.recvReleaseDone d.val s.val))) }
  have h4 : VeriTile.Dist.step (launchCfg negParams noWaitSyncConfig w) c3 (.agent a) c4 :=
    run_fire_store (p := negParams) (cfg := noWaitSyncConfig) (w := w) (c := c3) hpc3 hpend hno3 cta_global_acc_own
  have hno4 : NoInitiates c4.history := noInit_append_ev (a := a) (em := emStore) hno3 (fun _ h => by cases h)
  have hrun : Run (launchCfg negParams noWaitSyncConfig w) c _ c4 :=
    .cons h1 (.cons h2 (.cons h3 (.cons h4 (.nil _))))
  have hcfgEq : c4 = c' := by
    simp only [c4, c3, c2, c1, c', hpend, List.append_assoc, List.cons_append, List.nil_append,
      Function.update_idem]
  rw [hcfgEq] at hrun
  exact ⟨_, hrun, by rw [← hcfgEq]; exact hno4⟩

private theorem run_neg_recv_rel_done {w : CellWrites} {c : Config PC} {d s : Fin 2}
    (hpend : c.pending = []) (hno : NoInitiates c.history)
    (hpc : c.pc (recvAgent negParams d s) = some (.ready (.recvReleaseDone d.val s.val))) :
    let a := recvAgent negParams d s
    let emRel : Emission := ⟨a, .access .store (doneFlagAddr s d) (.atomic .sys .release), .store (.of .nat 1)⟩
    let c' : Config PC := {
      mem := w.put c.mem (doneFlagAddr s d) (.of .nat 1)
      history := c.history ++ [.segment a ∅ ∅, .issued a emRel]
      pending := []
      pc := Function.update c.pc a (some (.ready (.recvWaitDone d.val s.val)))
    }
    ∃ cs, Run (launchCfg negParams noWaitSyncConfig w) c cs c' ∧ NoInitiates c'.history := by
  intro a emRel c'
  let c1 : Config PC :=
    { mem := c.mem, history := c.history ++ [.segment a ∅ ∅], pending := c.pending,
      pc := Function.update c.pc a (stepNext negParams noWaitSyncConfig a (.recvReleaseDone d.val s.val)).cursor }
  have h1 : VeriTile.Dist.step (launchCfg negParams noWaitSyncConfig w) c (.agent a) c1 :=
    run_seg (p := negParams) (cfg := noWaitSyncConfig) (w := w) (c := c) hpc
  have hpc1 : c1.pc a = some (.waiting emRel [] fun _ => .recvWaitDone d.val s.val) := by
    simp [c1, Function.update_self, stepNext, d.isLt, s.isLt, noWaitSyncConfig, negParams, Next.cursor, emRel]
  have hno1 : NoInitiates c1.history := noInit_append_seg (a := a) hno
  let c2 : Config PC :=
    { mem := w.put c1.mem (doneFlagAddr s d) (.of .nat 1),
      history := c1.history ++ [.issued a emRel], pending := c1.pending,
      pc := Function.update c1.pc a (some (.ready (.recvWaitDone d.val s.val))) }
  have h2 : VeriTile.Dist.step (launchCfg negParams noWaitSyncConfig w) c1 (.agent a) c2 :=
    run_fire_store (p := negParams) (cfg := noWaitSyncConfig) (w := w) (c := c1) hpc1 hpend hno1 (cta_global_acc_symm rfl)
  have hno2 : NoInitiates c2.history := noInit_append_ev (a := a) (em := emRel) hno1 (fun _ h => by cases h)
  have hrun : Run (launchCfg negParams noWaitSyncConfig w) c _ c2 := .cons h1 (.cons h2 (.nil _))
  have hcfgEq : c2 = c' := by
    simp only [c2, c1, c', hpend, List.append_assoc, List.cons_append, List.nil_append,
      Function.update_idem]
  rw [hcfgEq] at hrun
  exact ⟨_, hrun, by rw [← hcfgEq]; exact hno2⟩

private theorem readAs_of_bf16 (x : Option ℝ) : (MemCell.of .bf16 x).readAs .bf16 = some x := rfl

private theorem negInit_send_01 :
    tensor (W := 2) (H := 1) negInit "send_buf" ⟨0, by decide⟩ (1, ⟨0, by decide⟩) = 17 := by
  simp only [tensor, Nat.one_mul, Nat.add_zero]
  rw [show negInit.cell ⟨.global 0, "send_buf", 1⟩ = .of .bf16 (some 17) from rfl, readAs_of_bf16]

private def noWaitRacePrefix (v_s01 : MemCell) : History :=
  let r0 : Fin 2 := ⟨0, by decide⟩
  let r1 : Fin 2 := ⟨1, by decide⟩
  let d10 := recvAgent negParams r1 r0
  let s01 := sendAgent negParams r0 r1
  [.segment d10 ∅ ∅,
   .issued d10 ⟨d10, .access .load (negParams.recvCell r0 r1 0) .plain, .noValue⟩,
   .segment d10 ∅ ∅,
   .issued d10 ⟨d10, .access .store (negParams.outCell r1 r0 0) .plain, .store (.of .bf16 (some 0))⟩,
   .segment s01 ∅ ∅,
   .issued s01 ⟨s01, .access .load (negParams.sendCell r0 r1 0) .plain, .noValue⟩,
   .segment s01 ∅ ∅,
   .issued s01 ⟨s01, .access .store (negParams.recvCell r0 r1 0) .plain, .store v_s01⟩]

private theorem noWait_dataRace_of_prefix (w : CellWrites) (v_s01 : MemCell) (rest : History) :
    DataRace (noWaitLaunch negParams w) (noWaitRacePrefix v_s01 ++ rest) := by
  let l := noWaitLaunch negParams w
  let r0 : Fin 2 := ⟨0, by decide⟩
  let r1 : Fin 2 := ⟨1, by decide⟩
  let d10 := recvAgent negParams r1 r0
  let s01 := sendAgent negParams r0 r1
  let hist : History := noWaitRacePrefix v_s01 ++ rest
  refine ⟨1, 7,
    .issued d10 ⟨d10, .access .load (negParams.recvCell r0 r1 0) .plain, .noValue⟩,
    .issued s01 ⟨s01, .access .store (negParams.recvCell r0 r1 0) .plain, .store v_s01⟩,
    negParams.recvCell r0 r1 0, .load, .store, .plain, .plain,
    by decide, rfl, rfl,
    by simp [Occurrence.access, Event.accesses],
    by simp [Occurrence.access, Event.accesses],
    Or.inr rfl,
    by simp [Mode.AtomicFor],
    fun hhb => ?_⟩
  have hpre7 : PlainPrefix hist 7 := by
    intro i occ hi hget
    have : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 ∨ i = 5 ∨ i = 6 ∨ i = 7 := by omega
    rcases this with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
      (simp only [hist, noWaitRacePrefix, List.cons_append, List.nil_append,
        List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq] at hget
       subst hget
       refine ⟨(fun a ha => by simp [Occurrence.program?] at ha; exact ha),
         (fun _ _ _ h0 => by cases h0),
         (fun _ _ h0 => by simp [Occurrence.event?] at h0),
         fun a ev h0 => by
           simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at h0
           rcases h0 with ⟨_, rfl⟩ <;>
           exact ⟨rfl,
             fun c m hm => by (simp [Event.releaseOf?, AccessKind.writes] at hm) <;> exact hm.2.symm,
             fun c m hm => by (simp [Event.acquireOf?, AccessKind.reads] at hm) <;> exact hm.2.symm⟩⟩)
  have hsame := hpre7.hb_same_owner (by omega)
    (x := .issued d10 ⟨d10, .access .load (negParams.recvCell r0 r1 0) .plain, .noValue⟩)
    (y := .issued s01 ⟨s01, .access .store (negParams.recvCell r0 r1 0) .plain, .store v_s01⟩)
    rfl rfl hhb
  simp [Occurrence.owner, d10, s01, sendAgent, recvAgent, r0, r1] at hsame

private theorem negInit_recv_01 :
    negInit.cell (negParams.recvCell ⟨0, by decide⟩ ⟨1, by decide⟩ 0) = .of .bf16 (some 0) := rfl

private theorem noWait_phase1 (w : CellWrites) :
    let l := noWaitLaunch negParams w
    let r0 : Fin 2 := ⟨0, by decide⟩
    let r1 : Fin 2 := ⟨1, by decide⟩
    let c0 := l.initial negInit
    ∃ (v_s01 v_s00 v_s10 v_s11 : MemCell) (rest1 : History) (cs : Schedule),
      let c6 : Config PC := {
        mem := w.put (w.put (w.put (w.put (w.put (w.put (w.put (w.put (w.put (w.put c0.mem
          (negParams.outCell r1 r0 0) (.of .bf16 (some 0)))
          (negParams.recvCell r0 r1 0) v_s01) (syncFlagAddr r1 r0) (.of .nat 1))
          (doneFlagAddr r0 r1) (.of .nat 1))
          (negParams.recvCell r0 r0 0) v_s00) (syncFlagAddr r0 r0) (.of .nat 1))
          (negParams.recvCell r1 r0 0) v_s10) (syncFlagAddr r0 r1) (.of .nat 1))
          (negParams.recvCell r1 r1 0) v_s11) (syncFlagAddr r1 r1) (.of .nat 1)
        history := noWaitRacePrefix v_s01 ++ rest1
        pending := []
        pc := Function.update (Function.update (Function.update (Function.update (Function.update (Function.update
          c0.pc (recvAgent negParams r1 r0) (some (.ready (.recvReleaseDone 1 0))))
          (sendAgent negParams r0 r1) none)
          (recvAgent negParams r1 r0) (some (.ready (.recvWaitDone 1 0))))
          (sendAgent negParams r0 r0) none)
          (sendAgent negParams r1 r0) none)
          (sendAgent negParams r1 r1) none
      }
      Run l c0 cs c6 ∧ NoInitiates c6.history := by
  intro l r0 r1 c0
  have hno0 : NoInitiates c0.history := by simp [c0, Launch.initial, NoInitiates]
  have hd10_pc0 : c0.pc (recvAgent negParams r1 r0) = some (.ready (.recvLoad 1 0 0)) := by
    simp [c0, l, noWaitSyncConfig, launchCfg, Launch.initial, startPC, recvAgent, negParams, r1, r0]
  obtain ⟨_, hprefix, hno4⟩ := run_neg_recv_stale_copy (w := w) (c := c0) (d := r1) (s := r0) rfl hno0 hd10_pc0 negInit_recv_01
  obtain ⟨v_s01, _, hr_s01, hno_s01⟩ := run_neg_sender (cfg := noWaitSyncConfig)
    (w := w) (s := r0) (d := r1) rfl hno4
    (by simp [Function.update, sendAgent, recvAgent, c0, l, noWaitSyncConfig, launchCfg, Launch.initial, startPC, negParams, r0, r1])
  obtain ⟨_, hr_d10rel, hno6⟩ := run_neg_recv_rel_done (w := w) (d := r1) (s := r0) rfl hno_s01
    (by simp [Function.update, sendAgent, recvAgent, r0, r1, negParams])
  obtain ⟨v_s00, _, hr_s00, hno_s00⟩ := run_neg_sender (cfg := noWaitSyncConfig)
    (w := w) (s := r0) (d := r0) rfl hno6
    (by simp [Function.update, sendAgent, recvAgent, r0, r1, c0, l, noWaitSyncConfig, launchCfg, Launch.initial, startPC, negParams])
  obtain ⟨v_s10, _, hr_s10, hno_s10⟩ := run_neg_sender (cfg := noWaitSyncConfig)
    (w := w) (s := r1) (d := r0) rfl hno_s00
    (by simp [Function.update, sendAgent, recvAgent, r0, r1, c0, l, noWaitSyncConfig, launchCfg, Launch.initial, startPC, negParams])
  obtain ⟨v_s11, _, hr_s11, hno_s11⟩ := run_neg_sender (cfg := noWaitSyncConfig)
    (w := w) (s := r1) (d := r1) rfl hno_s10
    (by simp [Function.update, sendAgent, recvAgent, r0, r1, c0, l, noWaitSyncConfig, launchCfg, Launch.initial, startPC, negParams])
  have h1 := runTrans (runTrans (runTrans (runTrans (runTrans hprefix hr_s01) hr_d10rel) hr_s00) hr_s10) hr_s11
  simp only [c0, Launch.initial, List.append_assoc, List.nil_append, List.cons_append] at h1 hno_s11
  exact ⟨v_s01, v_s00, v_s10, v_s11, _, _, h1, hno_s11⟩

private theorem noWait_out_cell_stale (w : CellWrites) (m0 : DistState)
    (v_s01 v_s00 v_s10 v_s11 v_d00 v_d01 v_d11 : MemCell) :
    let r0 : Fin 2 := ⟨0, by decide⟩
    let r1 : Fin 2 := ⟨1, by decide⟩
    (w.put (w.put (w.put (w.put (w.put (w.put (w.put (w.put (w.put (w.put (w.put (w.put
      (w.put (w.put (w.put (w.put m0 (negParams.outCell r1 r0 0) (.of .bf16 (some 0)))
        (negParams.recvCell r0 r1 0) v_s01) (syncFlagAddr r1 r0) (.of .nat 1))
        (doneFlagAddr r0 r1) (.of .nat 1))
        (negParams.recvCell r0 r0 0) v_s00) (syncFlagAddr r0 r0) (.of .nat 1))
        (negParams.recvCell r1 r0 0) v_s10) (syncFlagAddr r0 r1) (.of .nat 1))
        (negParams.recvCell r1 r1 0) v_s11) (syncFlagAddr r1 r1) (.of .nat 1))
        (negParams.outCell r0 r0 0) v_d00) (doneFlagAddr r0 r0) (.of .nat 1))
        (negParams.outCell r0 r1 0) v_d01) (doneFlagAddr r1 r0) (.of .nat 1))
        (negParams.outCell r1 r1 0) v_d11) (doneFlagAddr r1 r1) (.of .nat 1)).cell
        ⟨.global 1, "output", 0⟩ = .of .bf16 (some 0) := by
  intro r0 r1
  simp [w.read_other, w.read_same, Params.outCell, outAddr,
    Params.recvCell, recvAddr, syncFlagAddr, doneFlagAddr, negParams, Params.recvOffset, prefixSum, r0, r1]

/-- Negative control 1 (dropped `T.wait_eq(sync_flags[pid], 1, ...)`): for arbitrary
`w : CellWrites`, `noWaitLaunch negParams w` has a completed two-rank run exhibiting BOTH
a concrete `DataRace` (`¬ DRF`) on rank 1's `recv_buf[0]` AND stale output `0 ≠ 17` on
rank 1's `output[0]`, violating signed S7 `AllToAllV negParams.compactLayout`. -/
theorem noWait_dataRace_and_wrong_output (w : CellWrites) :
    let l := noWaitLaunch negParams w
    ∃ sched final, Run l (l.initial negInit) sched final ∧
      Complete final ∧
      DataRace l final.history ∧
      ¬ DRF l negInit ∧
      tensor (W := 2) (H := 1) final.mem "output" ⟨1, by decide⟩ (0, ⟨0, by decide⟩) = 0 ∧
      tensor (W := 2) (H := 1) negInit "send_buf" ⟨0, by decide⟩ (1, ⟨0, by decide⟩) = 17 ∧
      ¬ AllToAllV negParams.compactLayout (tensor (W := 2) (H := 1) negInit "send_buf")
          (tensor (W := 2) (H := 1) final.mem "output") := by
  intro l
  let r0 : Fin 2 := ⟨0, by decide⟩
  let r1 : Fin 2 := ⟨1, by decide⟩
  let s00 := sendAgent negParams r0 r0
  let s01 := sendAgent negParams r0 r1
  let s10 := sendAgent negParams r1 r0
  let s11 := sendAgent negParams r1 r1
  let d00 := recvAgent negParams r0 r0
  let d01 := recvAgent negParams r0 r1
  let d10 := recvAgent negParams r1 r0
  let d11 := recvAgent negParams r1 r1
  let c0 := l.initial negInit
  obtain ⟨v_s01, v_s00, v_s10, v_s11, rest1, _, hphase1, hno_s11⟩ := noWait_phase1 w
  obtain ⟨v_d00, _, hr_d00, hno_d00⟩ := run_neg_recv_body (cfg := noWaitSyncConfig)
    (w := w) (d := r0) (s := r0) rfl hno_s11
    (by simp [Function.update, sendAgent, recvAgent, r0, noWaitSyncConfig, launchCfg, Launch.initial, startPC, negParams])
  obtain ⟨v_d01, _, hr_d01, hno_d01⟩ := run_neg_recv_body (cfg := noWaitSyncConfig)
    (w := w) (d := r0) (s := r1) rfl hno_d00
    (by simp [Function.update, sendAgent, recvAgent, r0, r1, noWaitSyncConfig, launchCfg, Launch.initial, startPC, negParams])
  obtain ⟨v_d11, _, hr_d11, hno_d11⟩ := run_neg_recv_body (cfg := noWaitSyncConfig)
    (w := w) (d := r1) (s := r1) rfl hno_d01
    (by simp [Function.update, sendAgent, recvAgent, r0, r1, noWaitSyncConfig, launchCfg, Launch.initial, startPC, negParams])
  obtain ⟨_, hr_f00, hno_f00⟩ := run_neg_recv_finish (cfg := noWaitSyncConfig)
    (w := w) (d := r0) (s := r0) rfl hno_d11
    (by simp [Function.update, recvAgent, r0, r1])
    (by simp [w.read_other, w.read_same, doneFlagAddr, syncFlagAddr, Params.outCell, outAddr, Params.recvCell, recvAddr, r0, r1])
  obtain ⟨_, hr_f01, hno_f01⟩ := run_neg_recv_finish (cfg := noWaitSyncConfig)
    (w := w) (d := r0) (s := r1) rfl hno_f00
    (by simp [Function.update, recvAgent, r0, r1])
    (by simp [w.read_other, w.read_same, doneFlagAddr, syncFlagAddr, Params.outCell, outAddr, Params.recvCell, recvAddr, r0, r1])
  obtain ⟨_, hr_f10, hno_f10⟩ := run_neg_recv_finish (cfg := noWaitSyncConfig)
    (w := w) (d := r1) (s := r0) rfl hno_f01
    (by simp [Function.update, sendAgent, recvAgent, r0, r1, negParams])
    (by simp [w.read_other, w.read_same, doneFlagAddr, syncFlagAddr, Params.outCell, outAddr, Params.recvCell, recvAddr, r0, r1])
  obtain ⟨_, hr_f11, _⟩ := run_neg_recv_finish (cfg := noWaitSyncConfig)
    (w := w) (d := r1) (s := r1) rfl hno_f10
    (by simp [Function.update, recvAgent, r0, r1])
    (by simp [w.read_same])
  have hfull := runTrans (runTrans (runTrans (runTrans hphase1 hr_d00) hr_d01) hr_d11)
    (runTrans hr_f00 (runTrans hr_f01 (runTrans hr_f10 hr_f11)))
  refine ⟨_, _, hfull, ?_⟩
  suffices hbody : Complete _ ∧ DataRace l _ ∧
      tensor (W := 2) (H := 1) _ "output" r1 (0, ⟨0, by decide⟩) = 0 by
    refine ⟨hbody.1, hbody.2.1, fun hdrf => hdrf _ _ hfull hbody.2.1, hbody.2.2,
      negInit_send_01, ?_⟩
    intro ha2a
    have h01 := ha2a r0 r1 0 (by decide) ⟨0, by decide⟩
    rw [show negParams.compactLayout.recvOffset r1 r0 + 0 = 0 by decide,
        show negParams.compactLayout.sendOffset r0 r1 + 0 = 1 by decide] at h01
    rw [hbody.2.2, negInit_send_01] at h01
    norm_num at h01
  refine ⟨?_, ?_, ?_⟩
  · have hcomp := neg_complete_of_updates (cfg := noWaitSyncConfig) (w := w) (mem := negInit) (hist := [])
    refine ⟨fun a => ?_, by simp⟩
    have h1 := hcomp.1 a
    by_cases hA : a = s00 ∨ a = s01 ∨ a = s10 ∨ a = s11 ∨ a = d00 ∨ a = d01 ∨ a = d10 ∨ a = d11
    · rcases hA with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
        simp [Function.update, sendAgent, recvAgent, s00, s01, s10, s11, d00, d01, d10, d11, r0, r1, negParams]
    · push Not at hA
      rcases hA with ⟨h00, h01, h10, h11, g00, g01, g10, g11⟩
      simp only [s00, s01, s10, s11, d00, d01, d10, d11, r0, r1] at h00 h01 h10 h11 g00 g01 g10 g11
      simp only [r0, r1, Function.update_of_ne h00, Function.update_of_ne h01, Function.update_of_ne h10, Function.update_of_ne h11,
        Function.update_of_ne g00, Function.update_of_ne g01, Function.update_of_ne g10, Function.update_of_ne g11] at h1 ⊢
      exact h1
  · simpa only [List.append_assoc] using noWait_dataRace_of_prefix w v_s01 _
  · dsimp only [tensor, r1, Nat.zero_mul, Nat.add_zero]
    rw [noWait_out_cell_stale w c0.mem v_s01 v_s00 v_s10 v_s11 v_d00 v_d01 v_d11, readAs_of_bf16]

/-- Negative control 2 (`scope="gpu"` instead of `scope="sys"`): for arbitrary
`w : CellWrites`, `gpuScopeLaunch negParams w` has a completed two-rank run where ALL
senders finish before ANY receiver starts, yet still exhibits a concrete cross-rank
`DataRace` (`¬ DRF`) because `.gpu` scope creates no cross-rank `SyncEdge`. -/
theorem gpuScope_no_syncEdge_and_dataRace (w : CellWrites) :
    let l := gpuScopeLaunch negParams w
    ∃ sched final, Run l (l.initial negInit) sched final ∧
      Complete final ∧
      DataRace l final.history ∧
      ¬ DRF l negInit := by
  intro l
  let r0 : Fin 2 := ⟨0, by decide⟩
  let r1 : Fin 2 := ⟨1, by decide⟩
  let s00 := sendAgent negParams r0 r0
  let s01 := sendAgent negParams r0 r1
  let s10 := sendAgent negParams r1 r0
  let s11 := sendAgent negParams r1 r1
  let d00 := recvAgent negParams r0 r0
  let d01 := recvAgent negParams r0 r1
  let d10 := recvAgent negParams r1 r0
  let d11 := recvAgent negParams r1 r1
  let c0 := l.initial negInit
  have hno0 : NoInitiates c0.history := by simp [c0, Launch.initial, NoInitiates]
  have hs01_pc : c0.pc s01 = some (.ready (.sendLoad 0 1 0)) := by
    simp [c0, l, launchCfg, Launch.initial, startPC, s01, sendAgent, negParams, r0, r1]
  obtain ⟨v_s01, _, hr_s01, hno_s01⟩ := run_neg_sender (cfg := gpuScopeSyncConfig)
    (w := w) (s := r0) (d := r1) rfl hno0 hs01_pc
  obtain ⟨v_s00, _, hr_s00, hno_s00⟩ := run_neg_sender (cfg := gpuScopeSyncConfig)
    (w := w) (s := r0) (d := r0) rfl hno_s01
    (by simp [Function.update, sendAgent, r0, r1,
      c0, l, gpuScopeSyncConfig, launchCfg, Launch.initial, startPC, negParams])
  obtain ⟨v_s10, _, hr_s10, hno_s10⟩ := run_neg_sender (cfg := gpuScopeSyncConfig)
    (w := w) (s := r1) (d := r0) rfl hno_s00
    (by simp [Function.update, sendAgent, r0, r1,
      c0, l, gpuScopeSyncConfig, launchCfg, Launch.initial, startPC, negParams])
  obtain ⟨v_s11, _, hr_s11, hno_s11⟩ := run_neg_sender (cfg := gpuScopeSyncConfig)
    (w := w) (s := r1) (d := r1) rfl hno_s10
    (by simp [Function.update, sendAgent, r0, r1,
      c0, l, gpuScopeSyncConfig, launchCfg, Launch.initial, startPC, negParams])
  obtain ⟨_, hr_d10w, hno_d10w⟩ := run_neg_recv_waitSync (cfg := gpuScopeSyncConfig)
    (w := w) (d := r1) (s := r0) rfl hno_s11
    (by simp [Function.update, sendAgent, recvAgent, r0, r1,
      c0, l, gpuScopeSyncConfig, launchCfg, Launch.initial, startPC, negParams])
    (by simp [w.read_other, w.read_same, syncFlagAddr, Params.recvCell, recvAddr, r0, r1])
  obtain ⟨v_d10b, _, hr_d10b, hno_d10b⟩ := run_neg_recv_body (cfg := gpuScopeSyncConfig)
    (w := w) (d := r1) (s := r0) rfl hno_d10w (by simp [Function.update_self])
  obtain ⟨_, hr_d00w, hno_d00w⟩ := run_neg_recv_waitSync (cfg := gpuScopeSyncConfig)
    (w := w) (d := r0) (s := r0) rfl hno_d10b
    (by simp [Function.update, sendAgent, recvAgent, r0, r1,
      c0, l, gpuScopeSyncConfig, launchCfg, Launch.initial, startPC, negParams])
    (by simp [w.read_other, w.read_same, doneFlagAddr, syncFlagAddr, Params.outCell, outAddr, Params.recvCell, recvAddr, r0, r1])
  obtain ⟨v_d00b, _, hr_d00b, hno_d00b⟩ := run_neg_recv_body (cfg := gpuScopeSyncConfig)
    (w := w) (d := r0) (s := r0) rfl hno_d00w (by simp [Function.update_self])
  obtain ⟨_, hr_d01w, hno_d01w⟩ := run_neg_recv_waitSync (cfg := gpuScopeSyncConfig)
    (w := w) (d := r0) (s := r1) rfl hno_d00b
    (by simp [Function.update, sendAgent, recvAgent, r0, r1,
      c0, l, gpuScopeSyncConfig, launchCfg, Launch.initial, startPC, negParams])
    (by simp [w.read_other, w.read_same, doneFlagAddr, syncFlagAddr, Params.outCell, outAddr, Params.recvCell, recvAddr, r0, r1])
  obtain ⟨v_d01b, _, hr_d01b, hno_d01b⟩ := run_neg_recv_body (cfg := gpuScopeSyncConfig)
    (w := w) (d := r0) (s := r1) rfl hno_d01w (by simp [Function.update_self])
  obtain ⟨_, hr_d11w, hno_d11w⟩ := run_neg_recv_waitSync (cfg := gpuScopeSyncConfig)
    (w := w) (d := r1) (s := r1) rfl hno_d01b
    (by simp [Function.update, sendAgent, recvAgent, r0, r1,
      c0, l, gpuScopeSyncConfig, launchCfg, Launch.initial, startPC, negParams])
    (by simp [w.read_other, w.read_same, doneFlagAddr, syncFlagAddr, Params.outCell, outAddr, Params.recvCell, recvAddr, r0, r1])
  obtain ⟨v_d11b, _, hr_d11b, hno_d11b⟩ := run_neg_recv_body (cfg := gpuScopeSyncConfig)
    (w := w) (d := r1) (s := r1) rfl hno_d11w (by simp [Function.update_self])
  obtain ⟨_, hr_f10, hno_f10⟩ := run_neg_recv_finish (cfg := gpuScopeSyncConfig)
    (w := w) (d := r1) (s := r0) rfl hno_d11b
    (by simp [Function.update, recvAgent, r0, r1])
    (by simp [w.read_other, w.read_same, doneFlagAddr, syncFlagAddr, Params.outCell, outAddr, Params.recvCell, recvAddr, r0, r1])
  obtain ⟨_, hr_f00, hno_f00⟩ := run_neg_recv_finish (cfg := gpuScopeSyncConfig)
    (w := w) (d := r0) (s := r0) rfl hno_f10
    (by simp [Function.update, recvAgent, r0, r1])
    (by simp [w.read_other, w.read_same, doneFlagAddr, syncFlagAddr, Params.outCell, outAddr, Params.recvCell, recvAddr, r0, r1])
  obtain ⟨_, hr_f01, hno_f01⟩ := run_neg_recv_finish (cfg := gpuScopeSyncConfig)
    (w := w) (d := r0) (s := r1) rfl hno_f00
    (by simp [Function.update, recvAgent, r0, r1])
    (by simp [w.read_other, w.read_same, doneFlagAddr, syncFlagAddr, Params.outCell, outAddr, Params.recvCell, recvAddr, r0, r1])
  obtain ⟨_, hr_f11, _⟩ := run_neg_recv_finish (cfg := gpuScopeSyncConfig)
    (w := w) (d := r1) (s := r1) rfl hno_f01
    (by simp [Function.update, recvAgent, r0, r1])
    (by simp [w.read_same])
  have hfull := runTrans (runTrans (runTrans (runTrans (runTrans (runTrans (runTrans
    (runTrans (runTrans (runTrans (runTrans hr_s01 hr_s00) hr_s10) hr_s11) hr_d10w) hr_d10b)
    hr_d00w) hr_d00b) hr_d01w) hr_d01b) hr_d11w)
    (runTrans hr_d11b (runTrans hr_f10 (runTrans hr_f00 (runTrans hr_f01 hr_f11))))
  have hgpu := gpuScopeLaunch_allGpuNoBar hfull
  refine ⟨_, _, hfull, ?_⟩
  suffices hbody : Complete _ ∧ DataRace l _ by
    exact ⟨hbody.1, hbody.2, fun hdrf => hdrf _ _ hfull hbody.2⟩
  refine ⟨?_, ?_⟩
  · have hcomp := neg_complete_of_updates (cfg := gpuScopeSyncConfig) (w := w) (mem := negInit) (hist := [])
    refine ⟨fun a => ?_, by simp⟩
    have h1 := hcomp.1 a
    by_cases hA : a = s00 ∨ a = s01 ∨ a = s10 ∨ a = s11 ∨ a = d00 ∨ a = d01 ∨ a = d10 ∨ a = d11
    · rcases hA with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
        simp [Function.update, sendAgent, recvAgent, s00, s01, s10, s11, d00, d01, d10, d11, r0, r1, negParams]
    · push Not at hA
      rcases hA with ⟨h00, h01, h10, h11, g00, g01, g10, g11⟩
      simp only [s00, s01, s10, s11, d00, d01, d10, d11, r0, r1] at h00 h01 h10 h11 g00 g01 g10 g11
      simp only [r0, r1, Function.update_of_ne h00, Function.update_of_ne h01, Function.update_of_ne h10, Function.update_of_ne h11,
        Function.update_of_ne g00, Function.update_of_ne g01, Function.update_of_ne g10, Function.update_of_ne g11] at h1 ⊢
      exact h1
  · refine ⟨3, 31,
      .issued s01 ⟨s01, .access .store (negParams.recvCell r0 r1 0) .plain,
        .store v_s01⟩,
      .issued d10 ⟨d10, .access .load (negParams.recvCell r0 r1 0) .plain, .noValue⟩,
      negParams.recvCell r0 r1 0, .store, .load, .plain, .plain,
      by decide,
      by simp [c0, Launch.initial, s01],
      by simp [c0, Launch.initial, d10],
      by simp [Occurrence.access, Event.accesses],
      by simp [Occurrence.access, Event.accesses],
      Or.inl rfl,
      by simp [Mode.AtomicFor],
      fun hhb => ?_⟩
    have hsame := hgpu.hb_same_rank
      (x := .issued s01 ⟨s01, .access .store (negParams.recvCell r0 r1 0) .plain,
        .store v_s01⟩)
      (y := .issued d10 ⟨d10, .access .load (negParams.recvCell r0 r1 0) .plain, .noValue⟩)
      (by simp [c0, Launch.initial, s01])
      (by simp [c0, Launch.initial, d10]) hhb
    simp [Occurrence.owner, s01, d10, sendAgent, recvAgent, Agent.rankOf, r0, r1] at hsame

#axiomsClean launch_correct
#axiomsClean noWait_dataRace_and_wrong_output
#axiomsClean gpuScope_no_syncEdge_and_dataRace

end VeriTile.Bench.TileScaleAllToAllSingle2D
