import bench.equiv.moe_all_to_all.Equiv
import Mathlib.Tactic.FinCases

/-! Negative controls for Triton-distributed D1 ≡ TileScale `all_to_all_single_2d`
(`#194`, K-M.15). Zero `open private`, zero staging imports, zero `CountingEdge`s.

Proves two distinct separation theorems:
1. **Wait-removed TileScale (`noWaitSyncConfig`) ≢ Triton-distributed D1**
   (`triton_not_equiv_tilescale_noWait`): for arbitrary `w : CellWrites` on the
   2-rank unit geometry (`W = 2, M = 1, H = 1`) from `sharedNegInit` (which
   satisfies `SharedInit 2 sharedNegInit`), removing `T.wait_eq(sync_flags[pid], 1, ...)`
   admits a completed TileScale run writing stale `0` into rank 1's `output[0]`,
   whereas every completed run of Triton-distributed D1 writes `17`. Refutes
   `DistEquiv` (on `observeAllObservable`, `observeSharedCells`, `observeCoveredOutput`,
   and `observeS7Tensors`) AND V2.2 `DistCrossFrontendEquiv`.
2. **Misrouted TileScale ≢ Triton-distributed D1**
   (`triton_not_equiv_misrouted_tilescale`): even when BOTH launches are `Safe`,
   `DRF`, and `Completes`, pairing Triton-distributed D1 on `[[1, 2], [3, 0]]` with
   TileScale on misrouted splits `[[2, 1], [3, 0]]` produces `17` vs `23` at rank 1's
   `output[0]`, refuting `DistEquiv` and `DistCrossFrontendEquiv`. -/

namespace VeriTile.Bench.Equiv.MoeAllToAll.Negative
open VeriTile.Dist VeriTile.Equiv VeriTile.Triton
open VeriTile.Bench.MoeAllToAllSingle2D
open VeriTile.Bench.TileScaleAllToAllSingle2D
open VeriTile.Bench.TileScaleAllToAllSingle2DProof
open VeriTile.Bench.Equiv.MoeAllToAll

/-! ## 1. Wait-removed TileScale ≢ Triton-distributed D1 -/

/-- Minimal 2-rank unit geometry (`W = 2, M = 1, H = 1`, `count = 1`) for D1. -/
def negParamsD1 : D1Params := ⟨2, 1, 1, fun _ _ => 1⟩

theorem negParamsD1_cap : negParamsD1.FitsCapacity := by
  intro s d; fin_cases s <;> fin_cases d <;> decide

theorem toTSParams_negParamsD1 : toTSParams negParamsD1 = negParams := rfl

/-- Shared initial state for wait-removed separation: matches `negInit` on all
payloads and TileScale flags AND initializes Triton-distributed's private B3(b)
stream markers `"D1.mid.stream"` to `.of .nat 0`. -/
noncomputable def sharedNegInit : DistState :=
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
      | .global _, { name := "D1.mid.stream" }, 0 => .of .nat 0
      | _, _, _ => .of .bf16 (some 0) }

theorem sharedNegInit_shared : SharedInit 2 sharedNegInit := by
  constructor
  · intro r; fin_cases r <;> rfl
  · intro d s; fin_cases d <;> fin_cases s <;> exact ⟨rfl, rfl⟩

private def r0 : Fin 2 := ⟨0, by decide⟩
private def r1 : Fin 2 := ⟨1, by decide⟩

private def senderActs (s d : Fin 2) : List StepAct :=
  let a := sendAgent negParams s d
  [.seg a, .fire a, .seg a, .fire a, .seg a, .fire a, .seg a]

private def recvBodyActs (d s : Fin 2) : List StepAct :=
  let a := recvAgent negParams d s
  [.seg a, .fire a, .seg a, .fire a, .seg a, .fire a]

private def recvFinishActs (d s : Fin 2) : List StepAct :=
  let a := recvAgent negParams d s
  [.seg a, .fire a, .seg a]

private theorem execSchedule_append {p : TSParams} {cfg : SyncConfig} {w : CellWrites}
    {c c₁ c₂ : Config TSPC} {xs ys : List StepAct}
    (h1 : execSchedule p cfg w c xs = some c₁)
    (h2 : execSchedule p cfg w c₁ ys = some c₂) :
    execSchedule p cfg w c (xs ++ ys) = some c₂ := by
  induction xs generalizing c with
  | nil =>
    simp only [execSchedule, Option.some.injEq] at h1
    subst h1; exact h2
  | cons a rest ih =>
    simp only [List.cons_append, execSchedule] at h1 ⊢
    cases hs : execStep p cfg w c a with
    | none => simp [hs] at h1
    | some c' => simp [hs] at h1 ⊢; exact ih h1

private theorem execStep_seg {p : TSParams} {cfg : SyncConfig} {w : CellWrites}
    {c : Config TSPC} {a : Agent} {pc : TSPC}
    (hpc : c.pc a = some (.ready pc)) :
    execStep p cfg w c (.seg a) = some {
      mem := c.mem
      history := c.history ++ [.segment a ∅ ∅]
      pending := c.pending
      pc := Function.update c.pc a (stepNext p cfg a pc).cursor
    } := by
  simp [execStep, hpc]

private theorem execStep_fire_load {p : TSParams} {cfg : SyncConfig} {w : CellWrites}
    {c : Config TSPC} {a : Agent} {addr : Addr} {k : List (Option MemCell) → TSPC}
    (hpc : c.pc a = some (.waiting ⟨a, .access .load addr .plain, .noValue⟩ [] k))
    (hga : globalAccessible a addr = Bool.true) :
    execStep p cfg w c (.fire a) = some {
      mem := c.mem
      history := c.history ++ [.issued a ⟨a, .access .load addr .plain, .noValue⟩]
      pending := c.pending
      pc := Function.update c.pc a (some (.ready (k [some (c.mem.cell addr)])))
    } := by
  simp [execStep, hpc, hga]

private theorem execStep_fire_store {p : TSParams} {cfg : SyncConfig} {w : CellWrites}
    {c : Config TSPC} {a : Agent} {addr : Addr} {m : Dist.Mode} {v : MemCell}
    {k : List (Option MemCell) → TSPC}
    (hpc : c.pc a = some (.waiting ⟨a, .access .store addr m, .store v⟩ [] k))
    (hga : globalAccessible a addr = Bool.true) :
    execStep p cfg w c (.fire a) = some {
      mem := w.put c.mem addr v
      history := c.history ++ [.issued a ⟨a, .access .store addr m, .store v⟩]
      pending := c.pending
      pc := Function.update c.pc a (some (.ready (k [none])))
    } := by
  simp [execStep, hpc, hga]

private theorem execStep_fire_wait {p : TSParams} {cfg : SyncConfig} {w : CellWrites}
    {mem : DistState} {hist : List Occurrence} {pend : List Outstanding}
    {pc : Agent → Option (Cursor TSPC)} {a : Agent} {addr : Addr} {n : Nat} {m : Dist.Mode}
    {k : List (Option MemCell) → TSPC}
    (hpc : pc a = some (.waiting ⟨a, .wait (.word addr) .eq n m, .noValue⟩ [] k))
    (hga : globalAccessible a addr = Bool.true)
    (hval : mem.cell addr = .of .nat n) :
    execStep p cfg w { mem := mem, history := hist, pending := pend, pc := pc } (.fire a) = some {
      mem := mem
      history := hist ++ [.issued a ⟨a, .wait (.word addr) .eq n m, .noValue⟩]
      pending := pend
      pc := Function.update pc a (some (.ready (k [some (.of .nat n)])))
    } := by
  have hread : (mem.cell addr).readAs .nat = some n := by rw [hval]; rfl
  simp only [execStep, hpc, hga, hread, beq_self_eq_true, ↓reduceIte]

private theorem exec_sender_unit (w : CellWrites) (c : Config TSPC) (s d : Fin 2)
    (hpc : c.pc (sendAgent negParams s d) = some (.ready (.sendLoad s.val d.val 0))) :
    let a := sendAgent negParams s d
    let v := c.mem.cell (negParams.sendCell s d 0)
    ∃ hist', execSchedule negParams noWaitSyncConfig w c (senderActs s d) =
      some {
        mem := w.put (w.put c.mem (negParams.recvCell s d 0) v) (syncFlagAddr d s) (.of .nat 1)
        history := hist'
        pending := c.pending
        pc := Function.update c.pc a none
      } := by
  intro a v
  have hgaS : globalAccessible a (negParams.sendCell s d 0) = Bool.true := by
    simp [globalAccessible, a, sendAgent, Params.sendCell, sendAddr, Agent.rankOf]
  have hgaR : globalAccessible a (negParams.recvCell s d 0) = Bool.true := by
    simp [globalAccessible, a, sendAgent, Params.recvCell, recvAddr, isSymm]
  have hgaF : globalAccessible a (syncFlagAddr d s) = Bool.true := by
    simp [globalAccessible, a, sendAgent, syncFlagAddr, isSymm]
  have hcur1 : (stepNext negParams noWaitSyncConfig a (.sendLoad s.val d.val 0)).cursor =
      some (.waiting ⟨a, .access .load (negParams.sendCell s d 0) .plain, .noValue⟩ []
        fun vs => match vs with | [some u] => .sendStore s.val d.val 0 u | _ => .done) := by
    fin_cases s <;> fin_cases d <;> rfl
  have hcur2 : (stepNext negParams noWaitSyncConfig a (.sendStore s.val d.val 0 v)).cursor =
      some (.waiting ⟨a, .access .store (negParams.recvCell s d 0) .plain, .store v⟩ []
        fun _ => .sendRelease s.val d.val) := by
    fin_cases s <;> fin_cases d <;> rfl
  have hcur3 : (stepNext negParams noWaitSyncConfig a (.sendRelease s.val d.val)).cursor =
      some (.waiting ⟨a, .access .store (syncFlagAddr d s) (.atomic .sys .release),
        .store (.of .nat 1)⟩ [] fun _ => .done) := by
    fin_cases s <;> fin_cases d <;> rfl
  have hcur4 : (stepNext negParams noWaitSyncConfig a .done).cursor = none := rfl
  unfold senderActs
  simp only [execSchedule]
  rw [execStep_seg hpc, hcur1]
  dsimp only
  rw [execStep_fire_load (Function.update_self _ _ _) hgaS]
  dsimp only
  rw [execStep_seg (Function.update_self _ _ _), hcur2]
  dsimp only
  rw [execStep_fire_store (Function.update_self _ _ _) hgaR]
  dsimp only
  rw [execStep_seg (Function.update_self _ _ _), hcur3]
  dsimp only
  rw [execStep_fire_store (Function.update_self _ _ _) hgaF]
  dsimp only
  rw [execStep_seg (Function.update_self _ _ _), hcur4]
  simp only [a, Function.update_idem]
  exact ⟨_, rfl⟩

private theorem exec_sender_unit_then (w : CellWrites) {c0 c : Config TSPC} {sched : List StepAct}
    (hprev : execSchedule negParams noWaitSyncConfig w c0 sched = some c) (s d : Fin 2)
    (hpc : c.pc (sendAgent negParams s d) = some (.ready (.sendLoad s.val d.val 0))) :
    let a := sendAgent negParams s d
    let v := c.mem.cell (negParams.sendCell s d 0)
    ∃ hist', execSchedule negParams noWaitSyncConfig w c0 (sched ++ senderActs s d) =
      some {
        mem := w.put (w.put c.mem (negParams.recvCell s d 0) v) (syncFlagAddr d s) (.of .nat 1)
        history := hist'
        pending := c.pending
        pc := Function.update c.pc a none
      } := by
  obtain ⟨hist', hstep⟩ := exec_sender_unit w c s d hpc
  exact ⟨hist', execSchedule_append hprev hstep⟩

private theorem exec_recvBody_unit (w : CellWrites) (c : Config TSPC) (d s : Fin 2)
    (hpc : c.pc (recvAgent negParams d s) = some (.ready (.recvLoad d.val s.val 0))) :
    let a := recvAgent negParams d s
    let v := c.mem.cell (negParams.recvCell s d 0)
    ∃ hist', execSchedule negParams noWaitSyncConfig w c (recvBodyActs d s) =
      some {
        mem := w.put (w.put c.mem (negParams.outCell d s 0) v) (doneFlagAddr s d) (.of .nat 1)
        history := hist'
        pending := c.pending
        pc := Function.update c.pc a (some (.ready (.recvWaitDone d.val s.val)))
      } := by
  intro a v
  have hgaR : globalAccessible a (negParams.recvCell s d 0) = Bool.true := by
    simp [globalAccessible, a, recvAgent, Params.recvCell, recvAddr, isSymm]
  have hgaO : globalAccessible a (negParams.outCell d s 0) = Bool.true := by
    simp [globalAccessible, a, recvAgent, Params.outCell, outAddr, Agent.rankOf]
  have hgaD : globalAccessible a (doneFlagAddr s d) = Bool.true := by
    simp [globalAccessible, a, recvAgent, doneFlagAddr, isSymm]
  have hcur1 : (stepNext negParams noWaitSyncConfig a (.recvLoad d.val s.val 0)).cursor =
      some (.waiting ⟨a, .access .load (negParams.recvCell s d 0) .plain, .noValue⟩ []
        fun vs => match vs with | [some u] => .recvStore d.val s.val 0 u | _ => .done) := by
    fin_cases d <;> fin_cases s <;> rfl
  have hcur2 : (stepNext negParams noWaitSyncConfig a (.recvStore d.val s.val 0 v)).cursor =
      some (.waiting ⟨a, .access .store (negParams.outCell d s 0) .plain, .store v⟩ []
        fun _ => .recvReleaseDone d.val s.val) := by
    fin_cases d <;> fin_cases s <;> rfl
  have hcur3 : (stepNext negParams noWaitSyncConfig a (.recvReleaseDone d.val s.val)).cursor =
      some (.waiting ⟨a, .access .store (doneFlagAddr s d) (.atomic .sys .release),
        .store (.of .nat 1)⟩ [] fun _ => .recvWaitDone d.val s.val) := by
    fin_cases d <;> fin_cases s <;> rfl
  unfold recvBodyActs
  simp only [execSchedule]
  rw [execStep_seg hpc, hcur1]
  dsimp only
  rw [execStep_fire_load (Function.update_self _ _ _) hgaR]
  dsimp only
  rw [execStep_seg (Function.update_self _ _ _), hcur2]
  dsimp only
  rw [execStep_fire_store (Function.update_self _ _ _) hgaO]
  dsimp only
  rw [execStep_seg (Function.update_self _ _ _), hcur3]
  dsimp only
  rw [execStep_fire_store (Function.update_self _ _ _) hgaD]
  simp only [a, Function.update_idem]
  exact ⟨_, rfl⟩

private theorem exec_recvBody_unit_then (w : CellWrites) {c0 c : Config TSPC} {sched : List StepAct}
    (hprev : execSchedule negParams noWaitSyncConfig w c0 sched = some c) (d s : Fin 2)
    (hpc : c.pc (recvAgent negParams d s) = some (.ready (.recvLoad d.val s.val 0))) :
    let a := recvAgent negParams d s
    let v := c.mem.cell (negParams.recvCell s d 0)
    ∃ hist', execSchedule negParams noWaitSyncConfig w c0 (sched ++ recvBodyActs d s) =
      some {
        mem := w.put (w.put c.mem (negParams.outCell d s 0) v) (doneFlagAddr s d) (.of .nat 1)
        history := hist'
        pending := c.pending
        pc := Function.update c.pc a (some (.ready (.recvWaitDone d.val s.val)))
      } := by
  obtain ⟨hist', hstep⟩ := exec_recvBody_unit w c d s hpc
  exact ⟨hist', execSchedule_append hprev hstep⟩

private theorem exec_recvFinish_unit (w : CellWrites) (c : Config TSPC) (d s : Fin 2)
    (hpc : c.pc (recvAgent negParams d s) = some (.ready (.recvWaitDone d.val s.val)))
    (hflag : c.mem.cell (doneFlagAddr d s) = .of .nat 1) :
    let a := recvAgent negParams d s
    ∃ hist', execSchedule negParams noWaitSyncConfig w c (recvFinishActs d s) =
      some {
        mem := c.mem
        history := hist'
        pending := c.pending
        pc := Function.update c.pc a none
      } := by
  intro a
  have hgaD : globalAccessible a (doneFlagAddr d s) = Bool.true := by
    simp [globalAccessible, a, recvAgent, doneFlagAddr, isSymm]
  have hcur1 : (stepNext negParams noWaitSyncConfig a (.recvWaitDone d.val s.val)).cursor =
      some (.waiting ⟨a, .wait (.word (doneFlagAddr d s)) .eq 1 (.atomic .sys .acquire),
        .noValue⟩ [] fun _ => .done) := by
    fin_cases d <;> fin_cases s <;> rfl
  have hcur2 : (stepNext negParams noWaitSyncConfig a .done).cursor = none := rfl
  unfold recvFinishActs
  simp only [execSchedule]
  rw [execStep_seg hpc, hcur1]
  dsimp only
  rw [execStep_fire_wait (Function.update_self _ _ _) hgaD hflag]
  dsimp only
  rw [execStep_seg (Function.update_self _ _ _), hcur2]
  simp only [a, Function.update_idem]
  exact ⟨_, rfl⟩

private theorem exec_recvFinish_unit_then (w : CellWrites) {c0 c : Config TSPC} {sched : List StepAct}
    (hprev : execSchedule negParams noWaitSyncConfig w c0 sched = some c) (d s : Fin 2)
    (hpc : c.pc (recvAgent negParams d s) = some (.ready (.recvWaitDone d.val s.val)))
    (hflag : c.mem.cell (doneFlagAddr d s) = .of .nat 1) :
    let a := recvAgent negParams d s
    ∃ hist', execSchedule negParams noWaitSyncConfig w c0 (sched ++ recvFinishActs d s) =
      some {
        mem := c.mem
        history := hist'
        pending := c.pending
        pc := Function.update c.pc a none
      } := by
  obtain ⟨hist', hstep⟩ := exec_recvFinish_unit w c d s hpc hflag
  exact ⟨hist', execSchedule_append hprev hstep⟩

/-- From `sharedNegInit`, `noWaitLaunch negParams w` (for arbitrary `w : CellWrites`)
admits a completed run writing stale `0` to rank 1's `output[0]`. -/
theorem noWait_sharedNegInit_stale_complete (w : CellWrites) :
    let lBad := noWaitLaunch negParams w
    ∃ sched final, Run lBad (lBad.initial sharedNegInit) sched final ∧
      Complete final ∧
      final.mem.cell ⟨.global 1, "output", 0⟩ = .of .bf16 (some 0) := by
  intro lBad
  let c0 := lBad.initial sharedNegInit
  -- 1. d10 reads stale recv_buf[0] = 0 on rank 1 BEFORE s01 writes it
  obtain ⟨_, h1⟩ := exec_recvBody_unit w c0 r1 r0 (by
    simp [c0, lBad, launchCfg, noWaitSyncConfig, Launch.initial, startPC,
      recvAgent, negParams, r0, r1])
  -- 2. All four senders run to completion
  obtain ⟨_, h2⟩ := exec_sender_unit_then w h1 r0 r0 (by
    simp [Function.update, sendAgent, recvAgent, c0, lBad, launchCfg,
      noWaitSyncConfig, Launch.initial, startPC, negParams, r0, r1])
  obtain ⟨_, h3⟩ := exec_sender_unit_then w h2 r0 r1 (by
    simp [Function.update, sendAgent, recvAgent, c0, lBad, launchCfg,
      noWaitSyncConfig, Launch.initial, startPC, negParams, r0, r1])
  obtain ⟨_, h4⟩ := exec_sender_unit_then w h3 r1 r0 (by
    simp [Function.update, sendAgent, recvAgent, c0, lBad, launchCfg,
      noWaitSyncConfig, Launch.initial, startPC, negParams, r0, r1])
  obtain ⟨_, h5⟩ := exec_sender_unit_then w h4 r1 r1 (by
    simp [Function.update, sendAgent, recvAgent, c0, lBad, launchCfg,
      noWaitSyncConfig, Launch.initial, startPC, negParams, r0, r1])
  -- 3. Remaining three receiver bodies run and release done_flags
  obtain ⟨_, h6⟩ := exec_recvBody_unit_then w h5 r0 r0 (by
    simp [Function.update, sendAgent, recvAgent, c0, lBad, launchCfg,
      noWaitSyncConfig, Launch.initial, startPC, negParams, r0, r1])
  obtain ⟨_, h7⟩ := exec_recvBody_unit_then w h6 r0 r1 (by
    simp [Function.update, sendAgent, recvAgent, c0, lBad, launchCfg,
      noWaitSyncConfig, Launch.initial, startPC, negParams, r0, r1])
  obtain ⟨_, h8⟩ := exec_recvBody_unit_then w h7 r1 r1 (by
    simp [Function.update, sendAgent, recvAgent, c0, lBad, launchCfg,
      noWaitSyncConfig, Launch.initial, startPC, negParams, r0, r1])
  -- 4. All four receivers wait on done_flags (= 1) and finish
  obtain ⟨_, h9⟩ := exec_recvFinish_unit_then w h8 r0 r0
    (by simp [Function.update, recvAgent, r0, r1])
    (by simp [w.read_other, w.read_same, doneFlagAddr, Params.outCell, outAddr,
      negParams, Params.recvOffset, prefixSum, r0, r1])
  obtain ⟨_, h10⟩ := exec_recvFinish_unit_then w h9 r0 r1
    (by simp [Function.update, recvAgent, r0, r1])
    (by simp [w.read_other, w.read_same, doneFlagAddr, syncFlagAddr, Params.outCell, outAddr,
      Params.recvCell, recvAddr, negParams, Params.recvOffset, prefixSum, r0, r1])
  obtain ⟨_, h11⟩ := exec_recvFinish_unit_then w h10 r1 r0
    (by simp [Function.update, sendAgent, recvAgent, negParams, r0, r1])
    (by simp [w.read_other, w.read_same, doneFlagAddr, Params.outCell, outAddr,
      negParams, Params.recvOffset, prefixSum, r0, r1])
  obtain ⟨_, h12⟩ := exec_recvFinish_unit_then w h11 r1 r1
    (by simp [Function.update, recvAgent, r0, r1])
    (by simp [w.read_same])
  have hrun := execSchedule_run h12
  refine ⟨_, _, hrun, ?_, ?_⟩
  · refine ⟨fun a => ?_, by simp [c0, Launch.initial]⟩
    cases a with
    | cta c =>
      rcases c with ⟨r, pid⟩
      cases pid with
      | nil => simp [Function.update, sendAgent, recvAgent, c0, lBad, launchCfg, Launch.initial, startPC]
      | cons x xs =>
        cases xs with
        | cons _ _ => simp [Function.update, sendAgent, recvAgent, c0, lBad, launchCfg, Launch.initial, startPC]
        | nil =>
          match r, x with
          | 0, 0 | 0, 1 | 0, 2 | 0, 3 | 1, 0 | 1, 1 | 1, 2 | 1, 3 =>
            simp [Function.update, sendAgent, recvAgent, negParams, r0, r1]
          | 0, _ + 4 | 1, _ + 4 | _ + 2, _ =>
            simp [Function.update, sendAgent, recvAgent, c0, lBad, launchCfg,
              Launch.initial, startPC, negParams, r0, r1]
    | _ => simp [Function.update, sendAgent, recvAgent, c0, lBad, launchCfg, Launch.initial, startPC]
  · have hinitRecv : c0.mem.cell (negParams.recvCell r0 r1 0) = .of .bf16 (some 0) := rfl
    simp only [hinitRecv]
    simp [w.read_other, w.read_same, Params.outCell, outAddr, Params.recvCell, recvAddr,
      syncFlagAddr, doneFlagAddr, negParams, Params.recvOffset, prefixSum, r0, r1]

/-- Negative control 1 (wait-removed TileScale ≢ Triton-distributed D1): for arbitrary
`w : CellWrites`, removing `T.wait_eq(sync_flags[pid], 1, ...)` from TileScale breaks
V0.1 `DistEquiv` (on `observeAllObservable`, `observeSharedCells`, `observeCoveredOutput`,
and `observeS7Tensors`) AND V2.2 `DistCrossFrontendEquiv` against Triton-distributed D1. -/
theorem triton_not_equiv_tilescale_noWait (w : CellWrites)
    (hOrder : ∀ r : Fin 2,
      Assumption.same_rank_current_stream_order (HostBarrier.midStreamUse r.val)) :
    let lT := SingleCallLaunch negParamsD1 w
    let lBad := noWaitLaunch negParams w
    ¬ DistEquiv lT lBad sharedNegInit observeAllObservable ∧
    ¬ DistEquiv lT lBad sharedNegInit (observeSharedCells negParamsD1) ∧
    ¬ DistEquiv lT lBad sharedNegInit (observeCoveredOutput negParamsD1) ∧
    ¬ DistEquiv lT lBad sharedNegInit (observeS7Tensors negParamsD1) ∧
    ¬ DistCrossFrontendEquiv tritonDistA2AProjection tileScaleA2AProjection
      ⟨negParamsD1, w⟩ ⟨negParamsD1, noWaitSyncConfig, w⟩ sharedNegInit := by
  intro lT lBad
  obtain ⟨schedB, finalB, hrunB, hdoneB, hcellB⟩ := noWait_sharedNegInit_stale_complete w
  obtain ⟨_, _, _, _, _, _, _, hImplT⟩ :=
    single_call_correct negParamsD1 negParamsD1_cap (by decide) w sharedNegInit
      sharedNegInit_shared.1 hOrder
  have hGoodCell : ∀ schedT fT, Run lT (lT.initial sharedNegInit) schedT fT → Complete fT →
      fT.mem.cell ⟨.global 1, "output", 0⟩ = .of .bf16 (some 17) := by
    intro schedT fT hrunT hdoneT
    have hOut := (hImplT.2 schedT fT hrunT hdoneT).2.2.1 r0 r1 0 (by decide) ⟨0, by decide⟩
    simpa [negParamsD1, VeriTile.Bench.MoeAllToAllSingle2D.Layout.Params.recvOffset,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.Params.sendOffset,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.prefixSum,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.outAddr,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.sendAddr, sharedNegInit, r0, r1] using hOut
  have hNeq : (MemCell.of .bf16 (some 17)) ≠ (MemCell.of .bf16 (some 0)) := by
    intro h
    have h1 := congrArg (fun c : MemCell => (c.readAs .bf16).join.getD 0) h
    simp only [MemCell.readAs, MemCell.of, Option.join, Option.bind, Option.getD] at h1
    norm_num at h1
  have hOutAddrMem : (⟨.global 1, "output", 0⟩ : Addr) ∈ coveredOutputAddrs negParamsD1 := by
    simp only [coveredOutputAddrs, List.mem_flatMap, List.mem_map, List.mem_range,
      List.mem_finRange, true_and]
    exact ⟨r1, r0, 0, by decide, 0, by decide, by
      simp [negParamsD1, VeriTile.Bench.MoeAllToAllSingle2D.Layout.Params.recvOffset,
        VeriTile.Bench.MoeAllToAllSingle2D.Layout.prefixSum,
        VeriTile.Bench.MoeAllToAllSingle2D.Layout.outAddr, r0, r1]⟩
  have hObsOut : IsObservableAddr ⟨.global 1, "output", 0⟩ :=
    mem_coveredOutputAddrs_observable hOutAddrMem
  have hNotAll : ¬ DistEquiv lT lBad sharedNegInit observeAllObservable := by
    intro heq
    obtain ⟨schedT, fT, hrunT, hdoneT, hobsEq⟩ :=
      (heq (observeAllObservable finalB.mem.cell)).mpr ⟨schedB, finalB, hrunB, hdoneB, rfl⟩
    have hc := congrFun hobsEq ⟨⟨.global 1, "output", 0⟩, hObsOut⟩
    dsimp only [observeAllObservable] at hc
    rw [hGoodCell schedT fT hrunT hdoneT, hcellB] at hc
    exact hNeq hc
  have hNotCovered : ¬ DistEquiv lT lBad sharedNegInit (observeCoveredOutput negParamsD1) := by
    intro heq
    obtain ⟨schedT, fT, hrunT, hdoneT, hobsEq⟩ :=
      (heq (observeCoveredOutput negParamsD1 finalB.mem.cell)).mpr
        ⟨schedB, finalB, hrunB, hdoneB, rfl⟩
    obtain ⟨i, hi⟩ := List.get_of_mem hOutAddrMem
    have hc := congrFun hobsEq i
    dsimp only [observeCoveredOutput] at hc
    rw [hi, hGoodCell schedT fT hrunT hdoneT, hcellB] at hc
    exact hNeq hc
  have hNotShared : ¬ DistEquiv lT lBad sharedNegInit (observeSharedCells negParamsD1) := by
    intro heq
    obtain ⟨schedT, fT, hrunT, hdoneT, hobsEq⟩ :=
      (heq (observeSharedCells negParamsD1 finalB.mem.cell)).mpr
        ⟨schedB, finalB, hrunB, hdoneB, rfl⟩
    have hMemS : (⟨.global 1, "output", 0⟩ : Addr) ∈ sharedObservableAddrs negParamsD1 :=
      List.mem_append_left _ hOutAddrMem
    obtain ⟨i, hi⟩ := List.get_of_mem hMemS
    have hc := congrFun hobsEq i
    dsimp only [observeSharedCells] at hc
    rw [hi, hGoodCell schedT fT hrunT hdoneT, hcellB] at hc
    exact hNeq hc
  have hNotS7 : ¬ DistEquiv lT lBad sharedNegInit (observeS7Tensors negParamsD1) := by
    intro heq
    obtain ⟨schedT, fT, hrunT, hdoneT, hobsEq⟩ :=
      (heq (observeS7Tensors negParamsD1 finalB.mem.cell)).mpr
        ⟨schedB, finalB, hrunB, hdoneB, rfl⟩
    have hc := congrFun (congrFun (congrArg Prod.fst hobsEq) r1) (0, ⟨0, by decide⟩)
    simp only [observeS7Tensors, r1, Nat.zero_mul, Nat.add_zero] at hc
    rw [hGoodCell schedT fT hrunT hdoneT, hcellB] at hc
    simp only [MemCell.readAs, MemCell.of, Option.join, Option.bind, Option.getD] at hc
    norm_num at hc
  have hNotCF : ¬ DistCrossFrontendEquiv tritonDistA2AProjection tileScaleA2AProjection
      ⟨negParamsD1, w⟩ ⟨negParamsD1, noWaitSyncConfig, w⟩ sharedNegInit := by
    rintro ⟨l₁, l₂, hl₁, hl₂, _, _, _, hdeq⟩
    simp only [tritonDistA2AProjection, Option.some.injEq] at hl₁
    simp only [tileScaleA2AProjection, Option.some.injEq] at hl₂
    subst hl₁; subst hl₂
    exact hNotShared hdeq
  exact ⟨hNotAll, hNotShared, hNotCovered, hNotS7, hNotCF⟩

/-! ## 2. Misrouted TileScale (safe & DRF, wrong splits) ≢ Triton-distributed D1 -/

/-- Reference 2-rank asymmetric split matrix `[[1, 2], [3, 0]]`. -/
def twoRankParamsD1 : D1Params := ⟨2, 3, 2, twoRankCounts⟩

/-- Misrouted 2-rank split matrix `[[2, 1], [3, 0]]` (same total send per rank,
both safe and DRF, but rank 0 sends row 1 to itself instead of rank 1). -/
def misroutedCounts : Fin 2 → Fin 2 → Nat
  | ⟨0, _⟩, ⟨0, _⟩ => 2
  | ⟨0, _⟩, ⟨1, _⟩ => 1
  | ⟨1, _⟩, ⟨0, _⟩ => 3
  | ⟨1, _⟩, ⟨1, _⟩ => 0

def misroutedParamsD1 : D1Params := ⟨2, 3, 2, misroutedCounts⟩

theorem twoRankParamsD1_cap : twoRankParamsD1.FitsCapacity := by
  intro s d; fin_cases s <;> fin_cases d <;> decide

theorem misroutedParamsD1_cap : misroutedParamsD1.FitsCapacity := by
  intro s d; fin_cases s <;> fin_cases d <;> decide

/-- Shared 2-rank asymmetric initial state (`W = 2, M = 3, H = 2`), satisfying BOTH
Triton-distributed's `SingleCallFreshMidMarkers` AND TileScale's `FreshFlags`. -/
noncomputable def sharedTwoRankInit : DistState :=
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
      | .global _, { name := "D1.mid.stream" }, 0 => .of .nat 0
      | .global 0, { name := "sentinel" }, 0 => .of .bf16 (some 97)
      | .global 1, { name := "sentinel" }, 0 => .of .bf16 (some 101)
      | _, _, _ => .of .bf16 (some 0) }

theorem sharedTwoRankInit_shared : SharedInit 2 sharedTwoRankInit := by
  constructor
  · intro r; fin_cases r <;> rfl
  · intro d s; fin_cases d <;> fin_cases s <;> exact ⟨rfl, rfl⟩

/-- Negative control 2 (misrouted TileScale ≢ Triton-distributed D1): even though BOTH
launches are `Safe`, `DRF`, and `Completes`, misrouting rank 0's splits (`[[2, 1], [3, 0]]`
vs `[[1, 2], [3, 0]]`) yields `23` instead of `17` at rank 1's `output[0]`, refuting
`DistEquiv` (on rank 1's `output[0]`, `observeAllObservable`, and `observeS7Tensors`)
AND V2.2 `DistCrossFrontendEquiv`. -/
theorem triton_not_equiv_misrouted_tilescale (w : CellWrites)
    (hOrder : ∀ r : Fin 2,
      Assumption.same_rank_current_stream_order (HostBarrier.midStreamUse r.val)) :
    let lT := SingleCallLaunch twoRankParamsD1 w
    let lMis := VeriTile.Bench.TileScaleAllToAllSingle2D.launch (toTSParams misroutedParamsD1) w
    Safe lT sharedTwoRankInit ∧ Safe lMis sharedTwoRankInit ∧
    Completes lT sharedTwoRankInit ∧ Completes lMis sharedTwoRankInit ∧
    ¬ DistEquiv lT lMis sharedTwoRankInit
        (fun mem => (mem ⟨.global 1, "output", 0⟩).readAs .bf16) ∧
    ¬ DistEquiv lT lMis sharedTwoRankInit observeAllObservable ∧
    ¬ DistEquiv lT lMis sharedTwoRankInit (observeS7Tensors twoRankParamsD1) ∧
    ¬ DistCrossFrontendEquiv tritonDistA2AProjection tileScaleA2AProjection
        ⟨twoRankParamsD1, w⟩ ⟨misroutedParamsD1, defaultSyncConfig, w⟩ sharedTwoRankInit := by
  intro lT lMis
  obtain ⟨_, _, _, _, _, _, hCompT, hImplT⟩ :=
    single_call_correct twoRankParamsD1 twoRankParamsD1_cap (by decide) w
      sharedTwoRankInit sharedTwoRankInit_shared.1 hOrder
  obtain ⟨_, hSafeM, _, _, _, _, hCompM, hImplM, _⟩ :=
    tilescale_all_to_all_single_2d_correct (toTSParams misroutedParamsD1)
      (toTSParams_fitsCapacity misroutedParamsD1_cap) (by decide) w
      sharedTwoRankInit sharedTwoRankInit_shared.2
  obtain ⟨schedM, fM, hrunM, hdoneM, _⟩ := hCompM
  have hMisCell : fM.mem.cell ⟨.global 1, "output", 0⟩ = .of .bf16 (some 23) := by
    have hOut := (hImplM.2 schedM fM hrunM hdoneM).2.2.2.1 r1 r0 0 (by decide)
    simpa [toTSParams, misroutedParamsD1, misroutedCounts, Params.outCell, outAddr,
      Params.sendCell, sendAddr, Params.recvOffset, Params.sendOffset, prefixSum,
      sharedTwoRankInit, r0, r1] using hOut
  have hGoodCell : ∀ schedT fT, Run lT (lT.initial sharedTwoRankInit) schedT fT → Complete fT →
      fT.mem.cell ⟨.global 1, "output", 0⟩ = .of .bf16 (some 17) := by
    intro schedT fT hrunT hdoneT
    have hOut := (hImplT.2 schedT fT hrunT hdoneT).2.2.1 r0 r1 0 (by decide) ⟨0, by decide⟩
    simpa [twoRankParamsD1, twoRankCounts,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.Params.recvOffset,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.Params.sendOffset,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.prefixSum,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.outAddr,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.sendAddr, sharedTwoRankInit, r0, r1] using hOut
  have hNotCell : ¬ DistEquiv lT lMis sharedTwoRankInit
      (fun mem => (mem ⟨.global 1, "output", 0⟩).readAs .bf16) := by
    intro heq
    obtain ⟨schedT, fT, hrunT, hdoneT, hcellEq⟩ :=
      (heq ((fM.mem.cell ⟨.global 1, "output", 0⟩).readAs .bf16)).mpr
        ⟨schedM, fM, hrunM, hdoneM, rfl⟩
    dsimp only at hcellEq
    rw [hGoodCell schedT fT hrunT hdoneT, hMisCell] at hcellEq
    have h1 := congrArg (fun o => o.join.getD 0) hcellEq
    simp only [MemCell.readAs, MemCell.of, Option.join, Option.bind, Option.getD] at h1
    norm_num at h1
  have hNotAll : ¬ DistEquiv lT lMis sharedTwoRankInit observeAllObservable := by
    intro heq
    obtain ⟨schedT, fT, hrunT, hdoneT, hobsEq⟩ :=
      (heq (observeAllObservable fM.mem.cell)).mpr ⟨schedM, fM, hrunM, hdoneM, rfl⟩
    have hobs : IsObservableAddr ⟨.global 1, "output", 0⟩ := by
      rintro (h | h | h) <;> simp at h
    have hc := congrFun hobsEq ⟨⟨.global 1, "output", 0⟩, hobs⟩
    dsimp only [observeAllObservable] at hc
    rw [hGoodCell schedT fT hrunT hdoneT, hMisCell] at hc
    have h1 := congrArg (fun c : MemCell => (c.readAs .bf16).join.getD 0) hc
    simp only [MemCell.readAs, MemCell.of, Option.join, Option.bind, Option.getD] at h1
    norm_num at h1
  have hNotS7 : ¬ DistEquiv lT lMis sharedTwoRankInit (observeS7Tensors twoRankParamsD1) := by
    intro heq
    obtain ⟨schedT, fT, hrunT, hdoneT, hobsEq⟩ :=
      (heq (observeS7Tensors twoRankParamsD1 fM.mem.cell)).mpr ⟨schedM, fM, hrunM, hdoneM, rfl⟩
    have hc := congrFun (congrFun (congrArg Prod.fst hobsEq) r1) (0, ⟨0, by decide⟩)
    simp only [observeS7Tensors, r1, Nat.zero_mul, Nat.add_zero] at hc
    rw [hGoodCell schedT fT hrunT hdoneT, hMisCell] at hc
    simp only [MemCell.readAs, MemCell.of, Option.join, Option.bind, Option.getD] at hc
    norm_num at hc
  have hNotCF : ¬ DistCrossFrontendEquiv tritonDistA2AProjection tileScaleA2AProjection
      ⟨twoRankParamsD1, w⟩ ⟨misroutedParamsD1, defaultSyncConfig, w⟩ sharedTwoRankInit := by
    rintro ⟨_, _, _, _, hOutEq, _, _, _⟩
    have hMem : (⟨.global 1, "output", 2⟩ : Addr) ∈ sharedObservableAddrs twoRankParamsD1 := by
      apply List.mem_append_left
      simp only [coveredOutputAddrs, List.mem_flatMap, List.mem_map, List.mem_range,
        List.mem_finRange, true_and]
      exact ⟨r1, r0, 1, by decide, 0, by decide, by
        simp [twoRankParamsD1, twoRankCounts,
          VeriTile.Bench.MoeAllToAllSingle2D.Layout.Params.recvOffset,
          VeriTile.Bench.MoeAllToAllSingle2D.Layout.prefixSum,
          VeriTile.Bench.MoeAllToAllSingle2D.Layout.outAddr, r0, r1]⟩
    change sharedObservableAddrs twoRankParamsD1 = sharedObservableAddrs misroutedParamsD1 at hOutEq
    rw [hOutEq] at hMem
    simp only [sharedObservableAddrs, coveredOutputAddrs, coveredRecvAddrs,
      List.mem_append, List.mem_flatMap, List.mem_map, List.mem_range,
      List.mem_finRange, true_and] at hMem
    rcases hMem with ⟨d, s, i, hi, j, hj, hEq⟩ | ⟨d, s, i, _, j, _, hEq⟩
    · fin_cases d <;> fin_cases s <;>
        simp [misroutedParamsD1, misroutedCounts,
          VeriTile.Bench.MoeAllToAllSingle2D.Layout.Params.recvOffset,
          VeriTile.Bench.MoeAllToAllSingle2D.Layout.prefixSum,
          VeriTile.Bench.MoeAllToAllSingle2D.Layout.outAddr] at hi hj hEq
      omega
    · have := congrArg Addr.region hEq
      simp [VeriTile.Bench.MoeAllToAllSingle2D.Layout.recvAddr] at this
  exact ⟨hImplT.1, hSafeM, hCompT, ⟨schedM, fM, hrunM, hdoneM, hSafeM.2.1 _ _ hrunM⟩,
    hNotCell, hNotAll, hNotS7, hNotCF⟩

/-! ## 3. Axiom and trust-assumption audits -/

#axiomsClean noWait_sharedNegInit_stale_complete
#axiomsClean triton_not_equiv_tilescale_noWait
#axiomsClean triton_not_equiv_misrouted_tilescale

/--
info: Trust assumptions used by noWait_sharedNegInit_stale_complete:
  none
-/
#guard_msgs in #print_trust_assumptions noWait_sharedNegInit_stale_complete

/--
info: Trust assumptions used by triton_not_equiv_tilescale_noWait:
  same_rank_current_stream_order (semantic source)
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in #print_trust_assumptions triton_not_equiv_tilescale_noWait

/--
info: Trust assumptions used by triton_not_equiv_misrouted_tilescale:
  same_rank_current_stream_order (semantic source)
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in #print_trust_assumptions triton_not_equiv_misrouted_tilescale

end VeriTile.Bench.Equiv.MoeAllToAll.Negative
