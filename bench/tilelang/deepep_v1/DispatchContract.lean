import VeriTile.Dist.HB
import VeriTile.Dist.Judgment
import VeriTile.Dist.Slice
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.Kernels
import Mathlib.Tactic.FinCases

/-! # DeepEP v1 Two-Rank Intranode Dispatch S4 Contract (`#179`, Part 1)

Concrete two-rank (`WORLD_SIZE = 2`, `num_sms = 2`, 1 channel, 2 tokens per rank,
asymmetric routing, 1-slot ring buffer per `(src, dst)` channel queue) sound S4 launch
witnessing K25/K26 intranode dispatch (`dispatch_main` / `cached_dispatch_main`,
TileScale `9ba8a605d347f600a95d0275e2639cb00122c084`, `DD:270-516` and `DD:547-747`)
in the repaired **G2(a) release head-pointer + `scope="sys"` offset-handshake** variant
(`experiments/interp_gpu/deepep_v1/dispatch-release.patch`).

## Sound S4 Launch Design (Concurrent Per-Peer Warp Groups, Singleton Steps)
- **8 concurrent warp-group agents:** matching `DD:306` / `DD:420` (`num_threads_per_rank`,
  per-`responsible_rank` warp groups inside each sender/receiver CTA):
  - `senderGroup s d := .group ⟨s.val, [0]⟩ d.val` (even block `0` on rank `s`, warp group `d`)
  - `recvGroup d s := .group ⟨d.val, [1]⟩ s.val` (odd block `1` on rank `d`, warp group `s`)
- **`gridRank _ := 1`:** matches the 1-element CTA `pid` (`[0]` / `[1]`).
- **Singleton event groups:** every transition emits exactly one event (`t = []`), satisfying
  `SoundLaunch.groups` (`CASGroup`), proved unconditionally for all `v : DispatchVariant` in
  `twoRankDispatch_soundLaunch`.
- **Unconditional kernel-checked S4 correctness (zero `#guard`-only claims):**
  `twoRankDispatch_correct` proves `SoundLaunch`, `DRF`, fault freedom (`¬ Fault`),
  `CanCompleteFromEveryPrefix`, `Completes`, and `ImplementsAll` against the repository's
  frozen `MoEDispatch` specification for every reachable / complete run from `dispatchInit`.
- **Five single-change kernel-checked negative controls:** each changes exactly one field
  of `repairedVariant`:
  1. `droppedOffsetSyncVariant` (`offsetWait := false`): completing run with `¬ MoEDispatch`
     (`r0_row2 = 99`) and `DataRace` on `recvOut 0 0`;
  2. `droppedRoomWaitVariant` (`roomWait := false`): completing run with `¬ MoEDispatch`
     (`r1_row0 = 13 ≠ 11`) and `DataRace` on `slotAddr 0 1`;
  3. `unrepairedHeadModeVariant` (`headMode := .atomic .sys .relaxed`, G2(a)): completing
     run with a concrete cross-rank `DataRace` (`¬ DRF`) on `slotAddr 0 1`;
  4. `unmodifiedOffsetLdVariant` (`offsetLdMode := .atomic .gpu .relaxed`, A7): completing
     run with a concrete cross-rank `DataRace` (`¬ DRF`) on `startOff 1 0`;
  5. `nonSymmetricVariant` (`symmetric := false`): 1-step `Fault` (`¬ Safe`).

## Stated Boundary: Post-Notify Start-State Precondition (E-TS19)
- K23 (`notify_dispatch_main`, `DD:37-120`) and K24 (`cached_notify_dispatch_main`,
  `DD:192-210`) end with `T.barrier_blocks` (`DD:70, 99, 208`), which has **no exit
  acquire** (E-TS8 / E-TS19; proved in `Kernels.notify_barrier_blocks_no_exit_acquire`).
- This launch takes the post-notify channel state (`dispatchInit`) as an explicit
  **stated boundary / start-state precondition**: zeroed `channel_{start,end}_offset`,
  `channel_head_idx`, `channel_tail_idx`, and host-established per-route offsets
  `(0,0)↦[0,1)`, `(0,1)↦[0,2)`, `(1,0)↦[1,3)`, `(1,1)↦[2,3)`. No proof depends on
  `T.barrier_blocks` exit acquire.

## Concrete Wiring & Model Notes
- **Offset sentinel bijection:** `DD:314, 316, 431–436` encode offset `k ≥ 0` as `-k - 1`
  against sentinel `0`. Because S4 `Counter.word` stores `Nat`, this launch encodes `k` as
  `k + 1` (non-zero `Nat`) and decodes `v` as `v - 1`.
- **Receiver tail spin (`DD:452–458` / `DD:694–700`):** modeled as the blocking exit
  observation `.wait (.word (tailAddr s d)) .ge (round + 1) (.atomic .sys .acquire)`.
- **Reach and transfer counts:** `reach := .global`, zero `Transfer`s, zero `CountingEdge`s. -/

namespace VeriTile.Bench.TileScaleDeepEPV1.DispatchContract

open VeriTile.Dist
open VeriTile.Triton (MemCell)
open VeriTile.Bench.TileScaleDeepEPV1

local instance (c : Cmp) (v n : Nat) : Decidable (c.holds v n) := by
  cases c <;> simp only [Cmp.holds] <;> infer_instance

/-! ## 1. Agents, Route Parameters, and Global Memory Addresses -/

/-- Sender warp group for peer `d` inside even CTA `0` on rank `s` (`DD:306`, `bx % 2 == 0`). -/
def senderGroup (s d : Fin 2) : Agent := .group ⟨s.val, [0]⟩ d.val

/-- Receiver warp group for source `s` inside odd CTA `1` on rank `d` (`DD:420`). -/
def recvGroup (d s : Fin 2) : Agent := .group ⟨d.val, [1]⟩ s.val

/-- Static per-route metadata for the asymmetric two-rank fixture. -/
structure RouteSpec where
  src : Fin 2
  dst : Fin 2
  startVal : Nat
  endVal : Nat
  twoTokens : Bool
  tok0 : Nat
  tok1 : Nat
  deriving DecidableEq, Repr

/-- Per-route table matching `twoRankRouting`, `twoRankRows`, and `twoRankTokens`:
- `(0,0)`: 1 token `11` at `[0,1)`
- `(0,1)`: 2 tokens `11, 13` at `[0,2)` (1-slot ring reuse)
- `(1,0)`: 2 tokens `21, 23` at `[1,3)` (1-slot ring reuse)
- `(1,1)`: 1 token `23` at `[2,3)` -/
def routeSpec (s d : Fin 2) : RouteSpec :=
  match s.val, d.val with
  | 0, 0 => ⟨s, d, 0, 1, Bool.false, 11, 0⟩
  | 0, 1 => ⟨s, d, 0, 2, Bool.true,  11, 13⟩
  | 1, 0 => ⟨s, d, 1, 3, Bool.true,  21, 23⟩
  | _, _ => ⟨s, d, 2, 3, Bool.false, 23, 0⟩

@[simp] private theorem routeSpec_src (s d : Fin 2) : (routeSpec s d).src = s := by
  fin_cases s <;> fin_cases d <;> rfl

@[simp] private theorem routeSpec_dst (s d : Fin 2) : (routeSpec s d).dst = d := by
  fin_cases s <;> fin_cases d <;> rfl

def startOff (src dst : Nat) : Addr := ⟨.global dst, s!"channel_start_offset_{src}", 0⟩
def endOff (src dst : Nat) : Addr := ⟨.global dst, s!"channel_end_offset_{src}", 0⟩
def tailAddr (src dst : Nat) : Addr := ⟨.global dst, s!"channel_tail_idx_{src}", 0⟩
def headAddr (src dst : Nat) : Addr := ⟨.global dst, s!"channel_head_idx_{src}", 0⟩
def slotAddr (src dst : Nat) : Addr := ⟨.global dst, s!"channel_x_slot_{src}", 0⟩
def recvOut (dst row : Nat) : Addr := ⟨.global dst, "recv_x", row⟩

/-- Encode non-negative offset `k` as non-zero `k + 1` (bijective counterpart of
`-k - 1` against the `0` sentinel of `T.wait_ne(..., 0)` at `DD:314, 316, 431–436`). -/
def encodeOffset (k : Nat) : Nat := k + 1

/-- Decode non-zero offset sentinel `v` back to `v - 1`. -/
def decodeOffset (v : Nat) : Nat := v - 1

/-- Uninitialized sentinel for `recv_x` rows before dispatch writes them. -/
def recvSentinel : Nat := 99

/-! ## 2. Dispatch Protocol Variants (Positive & 5 Single-Change Negative Controls) -/

structure DispatchVariant where
  /-- Enable `T.wait_ne(..., 0)` on cross-rank offsets (`DD:431, 433` / `DD:673, 675`). -/
  offsetWait : Bool := Bool.true
  /-- Enable `T.wait_ge(head, 1)` room wait before ring-slot reuse (`DD:334–338` / `DD:603–607`). -/
  roomWait : Bool := Bool.true
  /-- Mode of receiver `channel_head_idx` store (`DD:511` / `DD:740`):
  `.atomic .sys .release` in G2(a) `dispatch-release.patch`, `.atomic .sys .relaxed` unrepaired. -/
  headMode : Mode := .atomic .sys .release
  /-- Mode of receiver volatile offset load (`DD:432, 434` / `DD:674, 676`):
  `.atomic .sys .relaxed` in `dispatch-release.patch`, `.atomic .gpu .relaxed` unmodified (A7). -/
  offsetLdMode : Mode := .atomic .sys .relaxed
  /-- Symmetric heap accessibility across ranks (`false` triggers cross-rank fault). -/
  symmetric : Bool := Bool.true
  deriving DecidableEq, Repr

/-- Repaired DeepEP v1 dispatch variant (`dispatch-release.patch`: `scope="sys"` offset
loads + G2(a) `sem="release"` head stores + active offset and room waits). -/
def repairedVariant : DispatchVariant := {}

/-- Negative control 1 (single change): drop `T.wait_ne(..., 0)` offset wait only. -/
def droppedOffsetSyncVariant : DispatchVariant := { offsetWait := Bool.false }

/-- Negative control 2 (single change): drop `T.wait_ge(head, 1)` room wait only. -/
def droppedRoomWaitVariant : DispatchVariant := { roomWait := Bool.false }

/-- Negative control 3 (single change, G2(a)): unrepaired `sem="relaxed"` head store only. -/
def unrepairedHeadModeVariant : DispatchVariant := { headMode := .atomic .sys .relaxed }

/-- Negative control 4 (single change, A7): unmodified `scope="gpu"` offset load only. -/
def unmodifiedOffsetLdVariant : DispatchVariant := { offsetLdMode := .atomic .gpu .relaxed }

/-- Negative control 5 (single change): non-symmetric heap (`symmetric = false`) only. -/
def nonSymmetricVariant : DispatchVariant := { symmetric := Bool.false }

/-! ## 3. Singleton-Event Program State & Per-Warp-Group Emissions -/

/-- Program counter for sender and receiver warp groups; each non-terminal state emits
exactly one event (`t = []`). -/
inductive DispatchPC where
  | sStartOff
  | sEndOff
  | sSlot0
  | sTail1
  | sWaitHead1
  | sSlot1
  | sTail2
  | rWaitStart
  | rLdStart
  | rWaitEnd (off : Nat)
  | rLdEnd (off : Nat)
  | rWaitTail1 (off : Nat)
  | rLdSlot0 (off : Nat)
  | rStOut0 (off v0 : Nat)
  | rStHead1 (off : Nat)
  | rWaitTail2 (off : Nat)
  | rLdSlot1 (off : Nat)
  | rStOut1 (off v1 : Nat)
  | rStHead2 (off : Nat)
  | done
  deriving DecidableEq, Repr

private def readNatD (v : Option MemCell) : Nat :=
  match v with
  | some c => (c.readAs .nat).getD 0
  | none => 0

private def sysRlx : Mode := .atomic .sys .relaxed
private def sysRel : Mode := .atomic .sys .release
private def sysAcq : Mode := .atomic .sys .acquire

private def stNat (a : Agent) (p : Addr) (m : Mode) (n : Nat) : Emission :=
  ⟨a, .access .store p m, .store (.of .nat n)⟩

private def ldCell (a : Agent) (p : Addr) (m : Mode) : Emission :=
  ⟨a, .access .load p m, .noValue⟩

private def waitNeZero (a : Agent) (p : Addr) : Emission :=
  ⟨a, .wait (.word p) .ne 0 sysAcq, .noValue⟩

private def waitGe (a : Agent) (p : Addr) (n : Nat) : Emission :=
  ⟨a, .wait (.word p) .ge n sysAcq, .noValue⟩

/-- Singleton-event transitions for sender warp group `senderGroup r.src r.dst`. -/
def senderNext (v : DispatchVariant) (r : RouteSpec) (a : Agent) :
    DispatchPC → Next DispatchPC
  | .sStartOff =>
    .emitGroup (stNat a (startOff r.src.val r.dst.val) sysRlx (encodeOffset r.startVal)) []
      (fun _ => .sEndOff)
  | .sEndOff =>
    .emitGroup (stNat a (endOff r.src.val r.dst.val) sysRlx (encodeOffset r.endVal)) []
      (fun _ => .sSlot0)
  | .sSlot0 =>
    .emitGroup (stNat a (slotAddr r.src.val r.dst.val) .plain r.tok0) []
      (fun _ => .sTail1)
  | .sTail1 =>
    .emitGroup (stNat a (tailAddr r.src.val r.dst.val) sysRel 1) []
      (fun _ => if r.twoTokens then (if v.roomWait then .sWaitHead1 else .sSlot1) else .done)
  | .sWaitHead1 =>
    .emitGroup (waitGe a (headAddr r.src.val r.dst.val) 1) []
      (fun _ => .sSlot1)
  | .sSlot1 =>
    .emitGroup (stNat a (slotAddr r.src.val r.dst.val) .plain r.tok1) []
      (fun _ => .sTail2)
  | .sTail2 =>
    .emitGroup (stNat a (tailAddr r.src.val r.dst.val) sysRel 2) []
      (fun _ => .done)
  | _ => .finish

/-- Singleton-event transitions for receiver warp group `recvGroup r.dst r.src`. -/
def recvNext (v : DispatchVariant) (r : RouteSpec) (a : Agent) :
    DispatchPC → Next DispatchPC
  | .rWaitStart =>
    .emitGroup (waitNeZero a (startOff r.src.val r.dst.val)) []
      (fun _ => .rLdStart)
  | .rLdStart =>
    .emitGroup (ldCell a (startOff r.src.val r.dst.val) v.offsetLdMode) []
      (fun vs =>
        let off := decodeOffset (readNatD (vs[0]?.join))
        if v.offsetWait then .rWaitEnd off else .rLdEnd off)
  | .rWaitEnd off =>
    .emitGroup (waitNeZero a (endOff r.src.val r.dst.val)) []
      (fun _ => .rLdEnd off)
  | .rLdEnd off =>
    .emitGroup (ldCell a (endOff r.src.val r.dst.val) v.offsetLdMode) []
      (fun _ => .rWaitTail1 off)
  | .rWaitTail1 off =>
    .emitGroup (waitGe a (tailAddr r.src.val r.dst.val) 1) []
      (fun _ => .rLdSlot0 off)
  | .rLdSlot0 off =>
    .emitGroup (ldCell a (slotAddr r.src.val r.dst.val) .plain) []
      (fun vs => .rStOut0 off (readNatD (vs[0]?.join)))
  | .rStOut0 off v0 =>
    .emitGroup (stNat a (recvOut r.dst.val off) .plain v0) []
      (fun _ => .rStHead1 off)
  | .rStHead1 off =>
    .emitGroup (stNat a (headAddr r.src.val r.dst.val) v.headMode 1) []
      (fun _ => if r.twoTokens then .rWaitTail2 off else .done)
  | .rWaitTail2 off =>
    .emitGroup (waitGe a (tailAddr r.src.val r.dst.val) 2) []
      (fun _ => .rLdSlot1 off)
  | .rLdSlot1 off =>
    .emitGroup (ldCell a (slotAddr r.src.val r.dst.val) .plain) []
      (fun vs => .rStOut1 off (readNatD (vs[0]?.join)))
  | .rStOut1 off v1 =>
    .emitGroup (stNat a (recvOut r.dst.val (off + 1)) .plain v1) []
      (fun _ => .rStHead2 off)
  | .rStHead2 _off =>
    .emitGroup (stNat a (headAddr r.src.val r.dst.val) v.headMode 2) []
      (fun _ => .done)
  | _ => .finish

def dispatchProgram (v : DispatchVariant) (a : Agent) : AgentProgram DispatchPC where
  segment _ := ⟨a, some, fun _ => ∅, fun _ => ∅⟩
  next pc _ :=
    match a with
    | .group ⟨s, [0]⟩ d =>
      if hs : s < 2 then
        if hd : d < 2 then senderNext v (routeSpec ⟨s, hs⟩ ⟨d, hd⟩) a pc else .finish
      else .finish
    | .group ⟨d, [1]⟩ s =>
      if hd : d < 2 then
        if hs : s < 2 then recvNext v (routeSpec ⟨s, hs⟩ ⟨d, hd⟩) a pc else .finish
      else .finish
    | _ => .finish

def canonicalCellWrites : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other s _ _ v h := DistState.cell_putCell_ne s h v
  local_frame s p v a := by
    unfold DistState.SameLocal DistState.view
    cases a <;> rfl
  commute s _ _ u v h := DistState.putCell_commute s h u v

/-- Two-rank DeepEP v1 intranode dispatch S4 launch: 8 concurrent per-peer warp-group
agents (`senderGroup s d`, `recvGroup d s`), `gridRank := 1`, singleton event groups,
`reach := .global`, zero `Transfer`s, zero `CountingEdge`s. -/
def twoRankDispatchLaunch (v : DispatchVariant) : Launch DispatchPC where
  program := dispatchProgram v
  start a :=
    match a with
    | .group ⟨s, [0]⟩ d => if s < 2 ∧ d < 2 then some .sStartOff else none
    | .group ⟨d, [1]⟩ s =>
      if d < 2 ∧ s < 2 then some (if v.offsetWait then .rWaitStart else .rLdStart) else none
    | _ => none
  symm _ := v.symmetric
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := canonicalCellWrites

/-! ## 4. Post-Notify Initial State, Observation Vector, and `MoEDispatch` Bridge -/

/-- Post-notify start state (stated boundary separating K23/K24 `T.barrier_blocks` from
K25/K26): all channel metadata words and ring slots start at `0`; all six `recv_x`
output cells start at sentinel `99`. -/
def dispatchInit : DistState :=
  let zeroCells : List (Addr × Nat) :=
    [(startOff 0 0, 0), (endOff 0 0, 0), (tailAddr 0 0, 0), (headAddr 0 0, 0), (slotAddr 0 0, 0),
     (startOff 0 1, 0), (endOff 0 1, 0), (tailAddr 0 1, 0), (headAddr 0 1, 0), (slotAddr 0 1, 0),
     (startOff 1 0, 0), (endOff 1 0, 0), (tailAddr 1 0, 0), (headAddr 1 0, 0), (slotAddr 1 0, 0),
     (startOff 1 1, 0), (endOff 1 1, 0), (tailAddr 1 1, 0), (headAddr 1 1, 0), (slotAddr 1 1, 0)]
  let outCells : List (Addr × Nat) :=
    [(recvOut 0 0, recvSentinel), (recvOut 0 1, recvSentinel), (recvOut 0 2, recvSentinel),
     (recvOut 1 0, recvSentinel), (recvOut 1 1, recvSentinel), (recvOut 1 2, recvSentinel)]
  (zeroCells ++ outCells).foldl (fun s c => s.putCell c.1 (.of .nat c.2)) (DistState.single default)

/-- Observed final cells: the 6 `recv_x` rows across ranks 0 and 1, plus the 4 final
`channel_tail_idx` and 4 final `channel_head_idx` words. -/
def dispatchObs : List (String × Addr) :=
  [("r0_row0", recvOut 0 0), ("r0_row1", recvOut 0 1), ("r0_row2", recvOut 0 2),
   ("r1_row0", recvOut 1 0), ("r1_row1", recvOut 1 1), ("r1_row2", recvOut 1 2),
   ("tail_0_0", tailAddr 0 0), ("tail_0_1", tailAddr 0 1),
   ("tail_1_0", tailAddr 1 0), ("tail_1_1", tailAddr 1 1),
   ("head_0_0", headAddr 0 0), ("head_0_1", headAddr 0 1),
   ("head_1_0", headAddr 1 0), ("head_1_1", headAddr 1 1)]

/-- Evaluate an observation list on a configuration. -/
def observeCells (obs : List (String × Addr)) (c : Config DispatchPC) :
    List (String × Option Nat) :=
  obs.map fun p => (p.1, (c.mem.cell p.2).readAs .nat)

/-- Unique expected final observation matching `twoRankExpectedRecv` and full ring drain. -/
def expectedDispatchObs : List (String × Option Nat) :=
  [("r0_row0", some 11), ("r0_row1", some 21), ("r0_row2", some 23),
   ("r1_row0", some 11), ("r1_row1", some 13), ("r1_row2", some 23),
   ("tail_0_0", some 1), ("tail_0_1", some 2),
   ("tail_1_0", some 2), ("tail_1_1", some 1),
   ("head_0_0", some 1), ("head_0_1", some 2),
   ("head_1_0", some 2), ("head_1_1", some 1)]

/-- Read the real-valued `recv_x` tensor out of a `DistState`. -/
noncomputable def recvOfState (s : DistState) : RankTensor 2 (Nat × Unit) :=
  fun d i =>
    if i.1 < 3 then ((s.cell (recvOut d.val i.1)).readAs .nat |>.getD 0 : ℝ) else 0

/-- If a final configuration `f` matches `expectedDispatchObs`, then its physical `recv_x`
cells satisfy the repository's frozen `MoEDispatch` specification on `twoRankRouting`,
`twoRankRows`, and `twoRankTokens`. -/
theorem expectedDispatchObs_implies_moeDispatch (f : Config DispatchPC)
    (hObs : observeCells dispatchObs f = expectedDispatchObs) :
    MoEDispatch twoRankRouting twoRankRows twoRankTokens (recvOfState f.mem) := by
  simp only [observeCells, dispatchObs, expectedDispatchObs, List.map, List.cons.injEq,
    Prod.mk.injEq, true_and, and_true] at hObs
  rcases hObs with ⟨h00, h01, h02, h10, h11, h12, _⟩
  have hEq : recvOfState f.mem = twoRankExpectedRecv := by
    funext d ⟨row, _⟩
    fin_cases d
    · match row with
      | 0 => simp [recvOfState, twoRankExpectedRecv, h00]
      | 1 => simp [recvOfState, twoRankExpectedRecv, h01]
      | 2 => simp [recvOfState, twoRankExpectedRecv, h02]
      | n + 3 => simp [recvOfState, twoRankExpectedRecv]
    · match row with
      | 0 => simp [recvOfState, twoRankExpectedRecv, h10]
      | 1 => simp [recvOfState, twoRankExpectedRecv, h11]
      | 2 => simp [recvOfState, twoRankExpectedRecv, h12]
      | n + 3 => simp [recvOfState, twoRankExpectedRecv]
  rw [hEq]
  exact twoRankFixture_meets_moeDispatch

/-! ## 5. Unconditional `SoundLaunch` Proof (All Variants) -/

private theorem senderNext_singleton (v : DispatchVariant) (r : RouteSpec) (a : Agent)
    (pc : DispatchPC) (h : Emission) (t : List Emission) (k : List (Option MemCell) → DispatchPC)
    (heq : senderNext v r a pc = .emitGroup h t k) :
    t = [] ∧ h.actor = a ∧ ¬ (∃ b, h.event.bump? = some b ∧ b.counter.IsBarrier) ∧
    ¬ (∃ c cmp n m, h.event = .wait c cmp n m ∧ c.IsBarrier) ∧
    ¬ (∃ tr, h.event = .initiate tr) := by
  cases pc <;> simp [senderNext, stNat, waitGe] at heq
  all_goals
    rcases heq with ⟨rfl, rfl, _⟩
    refine ⟨rfl, rfl, ?_, ?_, ?_⟩
    · rintro ⟨b, hb, _⟩; simp [Event.bump?] at hb
    · rintro ⟨c, cmp, n, m, hw, hbar⟩; simp at hw
      try (rcases hw with ⟨rfl, _⟩; simp [Counter.IsBarrier] at hbar)
    · rintro ⟨tr, ht⟩; simp at ht

private theorem recvNext_singleton (v : DispatchVariant) (r : RouteSpec) (a : Agent)
    (pc : DispatchPC) (h : Emission) (t : List Emission) (k : List (Option MemCell) → DispatchPC)
    (heq : recvNext v r a pc = .emitGroup h t k) :
    t = [] ∧ h.actor = a ∧ ¬ (∃ b, h.event.bump? = some b ∧ b.counter.IsBarrier) ∧
    ¬ (∃ c cmp n m, h.event = .wait c cmp n m ∧ c.IsBarrier) ∧
    ¬ (∃ tr, h.event = .initiate tr) := by
  cases pc <;> simp [recvNext, stNat, ldCell, waitNeZero, waitGe] at heq
  all_goals
    rcases heq with ⟨rfl, rfl, _⟩
    refine ⟨rfl, rfl, ?_, ?_, ?_⟩
    · rintro ⟨b, hb, _⟩; simp [Event.bump?] at hb
    · rintro ⟨c, cmp, n, m, hw, hbar⟩; simp at hw
      try (rcases hw with ⟨rfl, _⟩; simp [Counter.IsBarrier] at hbar)
    · rintro ⟨tr, ht⟩; simp at ht

private theorem dispatchProgram_singleton (v : DispatchVariant) (a : Agent)
    (pc : DispatchPC) (s : DistState) (h : Emission) (t : List Emission)
    (k : List (Option MemCell) → DispatchPC)
    (heq : (dispatchProgram v a).next pc s = .emitGroup h t k) :
    t = [] ∧ h.actor = a ∧ (∃ c g, a = .group c g) ∧
    ¬ (∃ b, h.event.bump? = some b ∧ b.counter.IsBarrier) ∧
    ¬ (∃ c cmp n m, h.event = .wait c cmp n m ∧ c.IsBarrier) ∧
    ¬ (∃ tr, h.event = .initiate tr) := by
  dsimp [dispatchProgram] at heq
  cases a with
  | rank _ | cta _ | thread _ _ _ => simp at heq
  | group c g =>
    rcases c with ⟨r, pid⟩
    cases pid with
    | nil => simp at heq
    | cons x xs =>
      cases xs with
      | cons _ _ => simp at heq
      | nil =>
        cases x with
        | zero =>
          by_cases hr : r < 2
          · by_cases hg : g < 2
            · simp [hr, hg] at heq
              obtain ⟨ht, ha, hb, hw, hi⟩ := senderNext_singleton v _ _ pc h t k heq
              exact ⟨ht, ha, ⟨⟨r, [0]⟩, g, rfl⟩, hb, hw, hi⟩
            · simp [hr, hg] at heq
          · simp [hr] at heq
        | succ x' =>
          cases x' with
          | zero =>
            by_cases hr : r < 2
            · by_cases hg : g < 2
              · simp [hr, hg] at heq
                obtain ⟨ht, ha, hb, hw, hi⟩ := recvNext_singleton v _ _ pc h t k heq
                exact ⟨ht, ha, ⟨⟨r, [1]⟩, g, rfl⟩, hb, hw, hi⟩
              · simp [hr, hg] at heq
            · simp [hr] at heq
          | succ _ => simp at heq

private theorem agent_within_refl : ∀ a : Agent, a.within a
  | .rank _ => rfl
  | .cta _ => rfl
  | .group _ _ => ⟨rfl, rfl⟩
  | .thread _ _ _ => rfl

/-- Structural invariant on every reachable configuration of `twoRankDispatchLaunch v`
(for arbitrary `v` and arbitrary initial `DistState`): no pending transfers, every history
occurrence belongs to a `.group` agent with `owner = program?`, and no barrier events occur. -/
private def SoundInv (_v : DispatchVariant) (c : Config DispatchPC) : Prop :=
  c.pending = [] ∧
  (∀ a h t k, c.pc a = some (.waiting h t k) →
    t = [] ∧ h.actor = a ∧ (∃ ct g, a = .group ct g) ∧
    ¬ (∃ b, h.event.bump? = some b ∧ b.counter.IsBarrier) ∧
    ¬ (∃ ctr cmp n m, h.event = .wait ctr cmp n m ∧ ctr.IsBarrier) ∧
    ¬ (∃ tr, h.event = .initiate tr)) ∧
  (∀ a pc, c.pc a = some (.ready pc) → ∃ ct g, a = .group ct g) ∧
  (∀ x ∈ c.history,
    (∀ a, x.program? = some a → x.owner = a) ∧
    (∀ ct g t, x.owner ≠ .thread ct g t) ∧
    (∀ e, x.event? = some e →
      (∀ b, e.2.bump? = some b → ¬ b.counter.IsBarrier) ∧
      (∀ ctr cmp n m, e.2 = .wait ctr cmp n m → ¬ ctr.IsBarrier)))

private theorem soundInv_init (v : DispatchVariant) (s : DistState) :
    SoundInv v ((twoRankDispatchLaunch v).initial s) := by
  refine ⟨rfl, ?_, ?_, ?_⟩
  · intro a h t k hp
    simp only [Launch.initial, twoRankDispatchLaunch] at hp
    match a with
    | .group ⟨s, [0]⟩ d => simp at hp
    | .group ⟨d, [1]⟩ s => simp at hp
    | .group ⟨_, []⟩ _ | .group ⟨_, _ :: _ :: _⟩ _ | .group ⟨_, (_ + 2) :: []⟩ _
    | .rank _ | .cta _ | .thread _ _ _ => simp at hp
  · intro a pc hp
    simp only [Launch.initial, twoRankDispatchLaunch] at hp
    match a with
    | .group c g => exact ⟨c, g, rfl⟩
    | .rank _ | .cta _ | .thread _ _ _ => simp at hp
  · intro x hx; cases hx

private theorem soundInv_step {v : DispatchVariant} {c c' : Config DispatchPC} {ch : Choice}
    (hi : SoundInv v c) (hs : step (twoRankDispatchLaunch v) c ch c') : SoundInv v c' := by
  rcases hi with ⟨hPend, hWait, hReady, hHist⟩
  cases hs with
  | @segment a pc seg mem atPC =>
    obtain ⟨ct, g, rfl⟩ := hReady a pc atPC
    refine ⟨hPend, ?_, ?_, ?_⟩
    · intro b h t k hp
      by_cases hb : b = .group ct g
      · subst hb
        simp only [Function.update_self] at hp
        cases hn : (dispatchProgram v (.group ct g)).next pc c.mem with
        | finish => simp [twoRankDispatchLaunch, hn, Next.cursor] at hp
        | emitGroup h' t' k' =>
          simp [twoRankDispatchLaunch, hn, Next.cursor] at hp
          rcases hp with ⟨rfl, rfl, _⟩
          exact dispatchProgram_singleton v (.group ct g) pc c.mem _ _ _ hn
      · simp only [Function.update_of_ne hb] at hp
        exact hWait b h t k hp
    · intro b pc' hp
      by_cases hb : b = .group ct g
      · subst hb; exact ⟨ct, g, rfl⟩
      · simp only [Function.update_of_ne hb] at hp
        exact hReady b pc' hp
    · intro x hx
      rw [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact hHist x hx
      · refine ⟨fun b hb => ?_, fun _ _ _ hne => by simp [Occurrence.owner] at hne, fun _ he => by cases he⟩
        simp [Occurrence.program?, Occurrence.owner] at hb ⊢
        exact hb
  | @fire a h t k final values atPC owned events =>
    obtain ⟨rfl, hAct, ⟨ct, g, rfl⟩, hNoBar, hNoWaitBar, hNoInit⟩ := hWait a h t k atPC
    cases events with
    | @cons _ _ mem pend _ _ _ _ _ _ _ f1 frest =>
      cases frest
      have hPend' : pend = [] := by
        cases f1 with
        | initiate _ _ _ => exact absurd ⟨_, rfl⟩ hNoInit
        | _ => exact hPend
      refine ⟨hPend', ?_, ?_, ?_⟩
      · intro b h' t' k' hp
        by_cases hb : b = .group ct g
        · subst hb; simp at hp
        · simp only [Function.update_of_ne hb] at hp
          exact hWait b h' t' k' hp
      · intro b pc' hp
        by_cases hb : b = .group ct g
        · subst hb; exact ⟨ct, g, rfl⟩
        · simp only [Function.update_of_ne hb] at hp
          exact hReady b pc' hp
      · intro x hx
        rw [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hHist x hx
        · refine ⟨fun b hb => ?_, fun _ _ _ hne => ?_, fun e he => ?_⟩
          · simp [Occurrence.program?, Occurrence.owner, hAct] at hb ⊢
            exact hb
          · simp [Occurrence.owner, hAct] at hne
          · simp [Occurrence.event?] at he
            rcases he with rfl
            exact ⟨fun b hb hbar => hNoBar ⟨b, hb, hbar⟩,
                   fun ctr cmp n m hw hbar => hNoWaitBar ⟨ctr, cmp, n, m, hw, hbar⟩⟩
  | @deliver pre post o _ _ hEq =>
    rw [hPend] at hEq; cases pre <;> cases hEq

private theorem soundInv_run {v : DispatchVariant} {s : DistState} {sched : Schedule}
    {f : Config DispatchPC} (hRun : Run (twoRankDispatchLaunch v) ((twoRankDispatchLaunch v).initial s) sched f) :
    SoundInv v f := by
  have hGo : ∀ {u w : Config DispatchPC} {cs : Schedule},
      Run (twoRankDispatchLaunch v) u cs w → SoundInv v u → SoundInv v w := by
    intro u w cs hR hU
    induction hR with
    | nil => exact hU
    | cons hst _ ih => exact ih (soundInv_step hU hst)
  exact hGo hRun (soundInv_init v s)

/-- **`SoundLaunch` holds unconditionally for `twoRankDispatchLaunch v`** (for every
`v : DispatchVariant`): singleton event groups, `gridRank = 1` matching 1-element pids,
empty-footprint segments, and no barrier-roster violations. -/
theorem twoRankDispatch_soundLaunch (v : DispatchVariant) :
    SoundLaunch (twoRankDispatchLaunch v) where
  localNext _ _ _ _ _ _ := rfl
  footprints a _ := by
    change Segment.FootprintSound ⟨a, some, fun _ => ∅, fun _ => ∅⟩
    constructor
    · intro s t run; cases run; intro _ _; rfl
    · intro s t run; cases run
      exact ⟨⟨s.view a, (s.setView_view a).symm⟩, fun _ _ _ => rfl⟩
    · intro s t _ same
      refine ⟨rfl, rfl, ?_⟩; intro z run; cases run
      exact ⟨t, rfl, fun _ h => h.elim, same⟩
  pidLength a c hStart hCta := by
    simp only [twoRankDispatchLaunch] at hStart ⊢
    match a with
    | .group ⟨s, [0]⟩ d =>
      simp [Agent.cta?] at hCta; subst hCta; rfl
    | .group ⟨d, [1]⟩ s =>
      simp [Agent.cta?] at hCta; subst hCta; rfl
    | .group ⟨_, []⟩ _ | .group ⟨_, _ :: _ :: _⟩ _ | .group ⟨_, (_ + 2) :: []⟩ _
    | .rank _ | .cta _ | .thread _ _ _ => simp at hStart
  groups a pc s h t k heq := by
    obtain ⟨rfl, hAct, -, -, -, -⟩ := dispatchProgram_singleton v a pc s h t k heq
    refine ⟨Or.inl rfl, ?_⟩
    intro x hx
    simp only [List.mem_singleton] at hx
    subst hx
    rw [hAct]
    exact agent_within_refl a
  nestedPath s sched f hRun x hx y hy a hpx hpy := by
    have ⟨_, _, _, hHist⟩ := soundInv_run hRun
    have hox := (hHist x hx).1 a hpx
    have hoy := (hHist y hy).1 a hpy
    rw [hox, hoy]
    exact Or.inl (agent_within_refl a)
  uniqueThreadPath s sched f hRun x hx _ _ ct g t hox := by
    have ⟨_, _, _, hHist⟩ := soundInv_run hRun
    exact absurd hox ((hHist x hx).2.1 ct g t)
  rosters s sched f hRun := by
    have ⟨_, _, _, hHist⟩ := soundInv_run hRun
    intro pre x post hTr c hBar
    have hMem : x ∈ f.history.filterMap Occurrence.event? := by
      change x ∈ f.trace; rw [hTr]; simp
    obtain ⟨occ, hOcc, hEv⟩ := List.mem_filterMap.mp hMem
    have hBarFree := (hHist occ hOcc).2.2 x hEv
    refine ⟨fun b hb hbc => ?_, fun cmp n m _ hw _ => ?_⟩
    · subst hbc; exact absurd hBar (hBarFree.1 b hb)
    · exact absurd hBar (hBarFree.2 c cmp n m hw)

/-! ## 6. Address Disjointness & Route Stage Predicates -/

private theorem senderGroup_inj {s₁ d₁ s₂ d₂ : Fin 2}
    (h : senderGroup s₁ d₁ = senderGroup s₂ d₂) : s₁ = s₂ ∧ d₁ = d₂ := by
  simp only [senderGroup, Agent.group.injEq, Cta.mk.injEq, and_true] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2⟩

private theorem recvGroup_inj {d₁ s₁ d₂ s₂ : Fin 2}
    (h : recvGroup d₁ s₁ = recvGroup d₂ s₂) : d₁ = d₂ ∧ s₁ = s₂ := by
  simp only [recvGroup, Agent.group.injEq, Cta.mk.injEq, and_true] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2⟩

private theorem senderGroup_ne_recvGroup (s d d' s' : Fin 2) :
    senderGroup s d ≠ recvGroup d' s' := by
  simp [senderGroup, recvGroup]

/-- Exact cursor of `senderGroup r.src r.dst` at stage `st ∈ 0..15` in `repairedVariant`. -/
def senderCursor (r : RouteSpec) (st : Nat) : Option (Cursor DispatchPC) :=
  let a := senderGroup r.src r.dst
  match st with
  | 0  => some (.ready .sStartOff)
  | 1  => some (.waiting (stNat a (startOff r.src.val r.dst.val) sysRlx (encodeOffset r.startVal)) [] (fun _ => .sEndOff))
  | 2  => some (.ready .sEndOff)
  | 3  => some (.waiting (stNat a (endOff r.src.val r.dst.val) sysRlx (encodeOffset r.endVal)) [] (fun _ => .sSlot0))
  | 4  => some (.ready .sSlot0)
  | 5  => some (.waiting (stNat a (slotAddr r.src.val r.dst.val) .plain r.tok0) [] (fun _ => .sTail1))
  | 6  => some (.ready .sTail1)
  | 7  => some (.waiting (stNat a (tailAddr r.src.val r.dst.val) sysRel 1) []
            (fun _ => if r.twoTokens then .sWaitHead1 else .done))
  | 8  => some (.ready .sWaitHead1)
  | 9  => some (.waiting (waitGe a (headAddr r.src.val r.dst.val) 1) [] (fun _ => .sSlot1))
  | 10 => some (.ready .sSlot1)
  | 11 => some (.waiting (stNat a (slotAddr r.src.val r.dst.val) .plain r.tok1) [] (fun _ => .sTail2))
  | 12 => some (.ready .sTail2)
  | 13 => some (.waiting (stNat a (tailAddr r.src.val r.dst.val) sysRel 2) [] (fun _ => .done))
  | 14 => some (.ready .done)
  | _  => none

/-- Valid sender stage values: `0..15`, skipping `8..13` for 1-token routes. -/
def validSStage (r : RouteSpec) (st : Nat) : Prop :=
  st ≤ 15 ∧ (r.twoTokens = Bool.false → st ≤ 7 ∨ st = 14 ∨ st = 15)

/-- Exact cursor of `recvGroup r.dst r.src` at stage `st ∈ 0..25` in `repairedVariant`. -/
def recvCursor (r : RouteSpec) (st : Nat) : Option (Cursor DispatchPC) :=
  let a := recvGroup r.dst r.src
  match st with
  | 0  => some (.ready .rWaitStart)
  | 1  => some (.waiting (waitNeZero a (startOff r.src.val r.dst.val)) [] (fun _ => .rLdStart))
  | 2  => some (.ready .rLdStart)
  | 3  => some (.waiting (ldCell a (startOff r.src.val r.dst.val) sysRlx) []
            (fun vs => .rWaitEnd (decodeOffset (readNatD (vs[0]?.join)))))
  | 4  => some (.ready (.rWaitEnd r.startVal))
  | 5  => some (.waiting (waitNeZero a (endOff r.src.val r.dst.val)) [] (fun _ => .rLdEnd r.startVal))
  | 6  => some (.ready (.rLdEnd r.startVal))
  | 7  => some (.waiting (ldCell a (endOff r.src.val r.dst.val) sysRlx) [] (fun _ => .rWaitTail1 r.startVal))
  | 8  => some (.ready (.rWaitTail1 r.startVal))
  | 9  => some (.waiting (waitGe a (tailAddr r.src.val r.dst.val) 1) [] (fun _ => .rLdSlot0 r.startVal))
  | 10 => some (.ready (.rLdSlot0 r.startVal))
  | 11 => some (.waiting (ldCell a (slotAddr r.src.val r.dst.val) .plain) []
            (fun vs => .rStOut0 r.startVal (readNatD (vs[0]?.join))))
  | 12 => some (.ready (.rStOut0 r.startVal r.tok0))
  | 13 => some (.waiting (stNat a (recvOut r.dst.val r.startVal) .plain r.tok0) [] (fun _ => .rStHead1 r.startVal))
  | 14 => some (.ready (.rStHead1 r.startVal))
  | 15 => some (.waiting (stNat a (headAddr r.src.val r.dst.val) sysRel 1) []
            (fun _ => if r.twoTokens then .rWaitTail2 r.startVal else .done))
  | 16 => some (.ready (.rWaitTail2 r.startVal))
  | 17 => some (.waiting (waitGe a (tailAddr r.src.val r.dst.val) 2) [] (fun _ => .rLdSlot1 r.startVal))
  | 18 => some (.ready (.rLdSlot1 r.startVal))
  | 19 => some (.waiting (ldCell a (slotAddr r.src.val r.dst.val) .plain) []
            (fun vs => .rStOut1 r.startVal (readNatD (vs[0]?.join))))
  | 20 => some (.ready (.rStOut1 r.startVal r.tok1))
  | 21 => some (.waiting (stNat a (recvOut r.dst.val (r.startVal + 1)) .plain r.tok1) [] (fun _ => .rStHead2 r.startVal))
  | 22 => some (.ready (.rStHead2 r.startVal))
  | 23 => some (.waiting (stNat a (headAddr r.src.val r.dst.val) sysRel 2) [] (fun _ => .done))
  | 24 => some (.ready .done)
  | _  => none

/-- Valid receiver stage values: `0..25`, skipping `16..23` for 1-token routes. -/
def validRStage (r : RouteSpec) (st : Nat) : Prop :=
  st ≤ 25 ∧ (r.twoTokens = Bool.false → st ≤ 15 ∨ st = 24 ∨ st = 25)

/-! ## 7. Per-Route Inductive Invariant & History Classification for `repairedVariant` -/

/-- Exact event witness positions in `c.history` for one route `(s, d)` of `repairedVariant`.
Because each synchronization and slot event fires at most once, their indices form a
strictly increasing chain `iW0 < iT1 < iWT1 < iR0 < iH1 < iWH1 < iW1 < iT2 < iWT2 < iR1`. -/
structure RouteLog (s d : Fin 2) (h : History) (sSt rSt : Nat) where
  iW0  : Nat
  iT1  : Nat
  iWT1 : Nat
  iR0  : Nat
  iH1  : Nat
  iWH1 : Nat
  iW1  : Nat
  iT2  : Nat
  iWT2 : Nat
  iR1  : Nat
  -- Presence & exact occurrence shape once fired
  atW0  : 6 ≤ sSt → iW0 < h.length ∧
    h[iW0]? = some (.issued (senderGroup s d) (stNat (senderGroup s d) (slotAddr s.val d.val) .plain (routeSpec s d).tok0))
  atT1  : 8 ≤ sSt → iT1 < h.length ∧ iW0 < iT1 ∧
    h[iT1]? = some (.issued (senderGroup s d) (stNat (senderGroup s d) (tailAddr s.val d.val) sysRel 1))
  atWT1 : 10 ≤ rSt → iWT1 < h.length ∧ iT1 < iWT1 ∧
    h[iWT1]? = some (.issued (recvGroup d s) (waitGe (recvGroup d s) (tailAddr s.val d.val) 1))
  atR0  : 12 ≤ rSt → iR0 < h.length ∧ iWT1 < iR0 ∧
    h[iR0]? = some (.issued (recvGroup d s) (ldCell (recvGroup d s) (slotAddr s.val d.val) .plain))
  atH1  : 16 ≤ rSt → iH1 < h.length ∧ iR0 < iH1 ∧
    h[iH1]? = some (.issued (recvGroup d s) (stNat (recvGroup d s) (headAddr s.val d.val) sysRel 1))
  atWH1 : (routeSpec s d).twoTokens = Bool.true → 10 ≤ sSt → iWH1 < h.length ∧ iH1 < iWH1 ∧
    h[iWH1]? = some (.issued (senderGroup s d) (waitGe (senderGroup s d) (headAddr s.val d.val) 1))
  atW1  : (routeSpec s d).twoTokens = Bool.true → 12 ≤ sSt → iW1 < h.length ∧ iWH1 < iW1 ∧
    h[iW1]? = some (.issued (senderGroup s d) (stNat (senderGroup s d) (slotAddr s.val d.val) .plain (routeSpec s d).tok1))
  atT2  : (routeSpec s d).twoTokens = Bool.true → 14 ≤ sSt → iT2 < h.length ∧ iW1 < iT2 ∧
    h[iT2]? = some (.issued (senderGroup s d) (stNat (senderGroup s d) (tailAddr s.val d.val) sysRel 2))
  atWT2 : (routeSpec s d).twoTokens = Bool.true → 18 ≤ rSt → iWT2 < h.length ∧ iT2 < iWT2 ∧
    h[iWT2]? = some (.issued (recvGroup d s) (waitGe (recvGroup d s) (tailAddr s.val d.val) 2))
  atR1  : (routeSpec s d).twoTokens = Bool.true → 20 ≤ rSt → iR1 < h.length ∧ iWT2 < iR1 ∧
    h[iR1]? = some (.issued (recvGroup d s) (ldCell (recvGroup d s) (slotAddr s.val d.val) .plain))
  -- Uniqueness of slot accesses, tail writes, and head writes in `h`
  slotOnly : ∀ i x k m, h[i]? = some x → x.access (slotAddr s.val d.val) k m →
    (6 ≤ sSt ∧ i = iW0) ∨
    (12 ≤ rSt ∧ i = iR0) ∨
    ((routeSpec s d).twoTokens = Bool.true ∧ 12 ≤ sSt ∧ i = iW1) ∨
    ((routeSpec s d).twoTokens = Bool.true ∧ 20 ≤ rSt ∧ i = iR1)
  tailWriteOnly : ∀ i x k m, h[i]? = some x → x.access (tailAddr s.val d.val) k m →
    k.writes = Bool.true →
    (8 ≤ sSt ∧ i = iT1) ∨ ((routeSpec s d).twoTokens = Bool.true ∧ 14 ≤ sSt ∧ i = iT2)
  headWriteOnly : ∀ i x k m, h[i]? = some x → x.access (headAddr s.val d.val) k m →
    k.writes = Bool.true →
    (16 ≤ rSt ∧ i = iH1) ∨ ((routeSpec s d).twoTokens = Bool.true ∧ 24 ≤ rSt ∧ iT2 < i)

/-- Per-occurrence classification for `DRF`: every memory access in `c.history` is either
a `sys`-scoped atomic, a unique write to `recvOut`, or a plain `slotAddr` access. -/
def OccClean (h : History) : Prop :=
  ∀ (i : Nat) (x : Occurrence) (p : Addr) (k : AccessKind) (m : Mode), h[i]? = some x → x.access p k m →
    (∃ o, m = .atomic .sys o) ∨
    (∃ s d : Fin 2, p = slotAddr s.val d.val) ∨
    (∃ s d : Fin 2,
      (p = recvOut d.val (routeSpec s d).startVal ∧
        ∀ (j : Nat) (y : Occurrence) (k' : AccessKind) (m' : Mode), h[j]? = some y → y.access p k' m' → j = i) ∨
      ((routeSpec s d).twoTokens = Bool.true ∧
        p = recvOut d.val ((routeSpec s d).startVal + 1) ∧
        ∀ (j : Nat) (y : Occurrence) (k' : AccessKind) (m' : Mode), h[j]? = some y → y.access p k' m' → j = i))

/-- Full inductive invariant on reachable configurations of `twoRankDispatchLaunch repairedVariant`
starting from `dispatchInit`. -/
structure DispatchInv (c : Config DispatchPC) where
  pendingEmpty : c.pending = []
  sSt : Fin 2 → Fin 2 → Nat
  rSt : Fin 2 → Fin 2 → Nat
  validS : ∀ s d, validSStage (routeSpec s d) (sSt s d)
  validR : ∀ s d, validRStage (routeSpec s d) (rSt s d)
  pcS : ∀ s d, c.pc (senderGroup s d) = senderCursor (routeSpec s d) (sSt s d)
  pcR : ∀ s d, c.pc (recvGroup d s) = recvCursor (routeSpec s d) (rSt s d)
  pcOther : ∀ a, (∀ s d, a ≠ senderGroup s d) → (∀ d s, a ≠ recvGroup d s) → c.pc a = none
  -- Cross-agent stage ordering
  ordStart : ∀ s d, 2 ≤ rSt s d → 2 ≤ sSt s d
  ordEnd   : ∀ s d, 6 ≤ rSt s d → 4 ≤ sSt s d
  ordTail1 : ∀ s d, 10 ≤ rSt s d → 8 ≤ sSt s d
  ordHead1 : ∀ s d, (routeSpec s d).twoTokens = Bool.true → 10 ≤ sSt s d → 16 ≤ rSt s d
  ordTail2 : ∀ s d, (routeSpec s d).twoTokens = Bool.true → 18 ≤ rSt s d → 14 ≤ sSt s d
  -- Exact physical memory values
  memStart : ∀ s d, c.mem.cell (startOff s.val d.val) =
    .of .nat (if 2 ≤ sSt s d then encodeOffset (routeSpec s d).startVal else 0)
  memEnd : ∀ s d, c.mem.cell (endOff s.val d.val) =
    .of .nat (if 4 ≤ sSt s d then encodeOffset (routeSpec s d).endVal else 0)
  memTail : ∀ s d, c.mem.cell (tailAddr s.val d.val) =
    .of .nat (if (routeSpec s d).twoTokens = Bool.true ∧ 14 ≤ sSt s d then 2
              else if 8 ≤ sSt s d then 1 else 0)
  memHead : ∀ s d, c.mem.cell (headAddr s.val d.val) =
    .of .nat (if (routeSpec s d).twoTokens = Bool.true ∧ 24 ≤ rSt s d then 2
              else if 16 ≤ rSt s d then 1 else 0)
  memSlot : ∀ s d, c.mem.cell (slotAddr s.val d.val) =
    .of .nat (if (routeSpec s d).twoTokens = Bool.true ∧ 12 ≤ sSt s d then (routeSpec s d).tok1
              else if 6 ≤ sSt s d then (routeSpec s d).tok0 else 0)
  memOut0 : ∀ s d, c.mem.cell (recvOut d.val (routeSpec s d).startVal) =
    .of .nat (if 14 ≤ rSt s d then (routeSpec s d).tok0 else recvSentinel)
  memOut1 : ∀ s d, (routeSpec s d).twoTokens = Bool.true →
    c.mem.cell (recvOut d.val ((routeSpec s d).startVal + 1)) =
      .of .nat (if 22 ≤ rSt s d then (routeSpec s d).tok1 else recvSentinel)
  -- Per-route history logs & `recvOut` uniqueness
  routeLog : ∀ s d, RouteLog s d c.history (sSt s d) (rSt s d)
  out0Before : ∀ s d, rSt s d < 14 → ∀ (i : Nat) (x : Occurrence) (k : AccessKind) (m : Mode),
    c.history[i]? = some x → ¬ x.access (recvOut d.val (routeSpec s d).startVal) k m
  out1Before : ∀ s d, (routeSpec s d).twoTokens = Bool.true → rSt s d < 22 → ∀ (i : Nat) (x : Occurrence) (k : AccessKind) (m : Mode),
    c.history[i]? = some x → ¬ x.access (recvOut d.val ((routeSpec s d).startVal + 1)) k m
  occClean : OccClean c.history

private theorem dispatchInit_cells :
    (∀ s d : Fin 2, dispatchInit.cell (startOff s.val d.val) = .of .nat 0) ∧
    (∀ s d : Fin 2, dispatchInit.cell (endOff s.val d.val) = .of .nat 0) ∧
    (∀ s d : Fin 2, dispatchInit.cell (tailAddr s.val d.val) = .of .nat 0) ∧
    (∀ s d : Fin 2, dispatchInit.cell (headAddr s.val d.val) = .of .nat 0) ∧
    (∀ s d : Fin 2, dispatchInit.cell (slotAddr s.val d.val) = .of .nat 0) ∧
    (∀ s d : Fin 2, dispatchInit.cell (recvOut d.val (routeSpec s d).startVal) = .of .nat recvSentinel) ∧
    (∀ s d : Fin 2, (routeSpec s d).twoTokens = Bool.true →
      dispatchInit.cell (recvOut d.val ((routeSpec s d).startVal + 1)) = .of .nat recvSentinel) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro s d; fin_cases s <;> fin_cases d <;> rfl
  · intro s d; fin_cases s <;> fin_cases d <;> rfl
  · intro s d; fin_cases s <;> fin_cases d <;> rfl
  · intro s d; fin_cases s <;> fin_cases d <;> rfl
  · intro s d; fin_cases s <;> fin_cases d <;> rfl
  · intro s d; fin_cases s <;> fin_cases d <;> rfl
  · intro s d ht; fin_cases s <;> fin_cases d <;> first | rfl | cases ht

private noncomputable def dispatchInv_init :
    DispatchInv ((twoRankDispatchLaunch repairedVariant).initial dispatchInit) := by
  have ⟨hSt, hEn, hTa, hHe, hSl, hO0, hO1⟩ := dispatchInit_cells
  refine
    { pendingEmpty := rfl
      sSt := fun _ _ => 0
      rSt := fun _ _ => 0
      validS := fun s d => ⟨by omega, fun _ => Or.inl (by omega)⟩
      validR := fun s d => ⟨by omega, fun _ => Or.inl (by omega)⟩
      pcS := fun s d => by
        fin_cases s <;> fin_cases d <;> rfl
      pcR := fun s d => by
        fin_cases s <;> fin_cases d <;> rfl
      pcOther := fun a hS hR => by
        simp only [Launch.initial, twoRankDispatchLaunch, repairedVariant]
        cases a with
        | rank _ | cta _ | thread _ _ _ => rfl
        | group c g =>
          rcases c with ⟨r, pid⟩
          cases pid with
          | nil => simp
          | cons x xs =>
            cases xs with
            | cons _ _ => simp
            | nil =>
              cases x with
              | zero =>
                by_cases h : r < 2 ∧ g < 2
                · exact absurd rfl (hS ⟨r, h.1⟩ ⟨g, h.2⟩)
                · dsimp; rw [if_neg h]; rfl
              | succ x' =>
                cases x' with
                | zero =>
                  by_cases h : r < 2 ∧ g < 2
                  · exact absurd rfl (hR ⟨r, h.1⟩ ⟨g, h.2⟩)
                  · dsimp; rw [if_neg h]; rfl
                | succ _ => simp
      ordStart := fun _ _ h => by omega
      ordEnd := fun _ _ h => by omega
      ordTail1 := fun _ _ h => by omega
      ordHead1 := fun _ _ _ h => by omega
      ordTail2 := fun _ _ _ h => by omega
      memStart := fun s d => by simpa using hSt s d
      memEnd := fun s d => by simpa using hEn s d
      memTail := fun s d => by simpa using hTa s d
      memHead := fun s d => by simpa using hHe s d
      memSlot := fun s d => by simpa using hSl s d
      memOut0 := fun s d => by simpa using hO0 s d
      memOut1 := fun s d ht => by simpa using hO1 s d ht
      routeLog := fun s d =>
        { iW0 := 0, iT1 := 0, iWT1 := 0, iR0 := 0, iH1 := 0,
          iWH1 := 0, iW1 := 0, iT2 := 0, iWT2 := 0, iR1 := 0
          atW0 := fun h => by omega
          atT1 := fun h => by omega
          atWT1 := fun h => by omega
          atR0 := fun h => by omega
          atH1 := fun h => by omega
          atWH1 := fun _ h => by omega
          atW1 := fun _ h => by omega
          atT2 := fun _ h => by omega
          atWT2 := fun _ h => by omega
          atR1 := fun _ h => by omega
          slotOnly := fun _ _ _ _ hx => by simp [Launch.initial] at hx
          tailWriteOnly := fun _ _ _ _ hx => by simp [Launch.initial] at hx
          headWriteOnly := fun _ _ _ _ hx => by simp [Launch.initial] at hx }
      out0Before := fun _ _ _ _ _ _ _ hx => by simp [Launch.initial] at hx
      out1Before := fun _ _ _ _ _ _ _ _ hx => by simp [Launch.initial] at hx
      occClean := fun _ _ _ _ _ hx => by simp [Launch.initial] at hx }

-- Helper: `getElem?` on `h ++ [e]`
private theorem getElem?_append_singleton {α : Type} (h : List α) (e : α) (i : Nat) :
    (h ++ [e])[i]? = if i < h.length then h[i]? else if i = h.length then some e else none := by
  by_cases hi : i < h.length
  · simp [hi, List.getElem?_append_left hi]
  · rw [if_neg hi, List.getElem?_append_right (Nat.le_of_not_lt hi)]
    by_cases heq : i = h.length
    · subst heq; simp
    · rw [if_neg heq]
      have hgt : 1 ≤ i - h.length := by omega
      exact List.getElem?_eq_none hgt

private theorem getElem?_append_old {α : Type} {h : List α} {e : α} {i : Nat}
    (hlt : i < h.length) : (h ++ [e])[i]? = h[i]? :=
  List.getElem?_append_left hlt

private theorem getElem?_append_last {α : Type} (h : List α) (e : α) :
    (h ++ [e])[h.length]? = some e := by
  simp

private theorem no_access_segment (a : Agent) (p : Addr) (k : AccessKind) (m : Mode) :
    ¬ (Occurrence.segment a ∅ ∅).access p k m := by
  cases k <;> cases m <;> simp [Occurrence.access]

private theorem access_issued_iff (a : Agent) (e : Emission) (p : Addr) (k : AccessKind) (m : Mode) :
    (Occurrence.issued a e).access p k m ↔ (k, p, m) ∈ e.event.accesses := Iff.rfl

-- Pairwise address distinctness helpers on `Fin 2 × Fin 2`
private theorem recvOut_disjoint_00 (s₁ d₁ s₂ d₂ : Fin 2)
    (h : recvOut d₁.val (routeSpec s₁ d₁).startVal = recvOut d₂.val (routeSpec s₂ d₂).startVal) :
    s₁ = s₂ ∧ d₁ = d₂ := by
  fin_cases s₁ <;> fin_cases d₁ <;> fin_cases s₂ <;> fin_cases d₂ <;>
    simp [recvOut, routeSpec] at h ⊢

private theorem recvOut_disjoint_11 (s₁ d₁ s₂ d₂ : Fin 2)
    (ht₁ : (routeSpec s₁ d₁).twoTokens = Bool.true)
    (ht₂ : (routeSpec s₂ d₂).twoTokens = Bool.true)
    (h : recvOut d₁.val ((routeSpec s₁ d₁).startVal + 1) =
         recvOut d₂.val ((routeSpec s₂ d₂).startVal + 1)) :
    s₁ = s₂ ∧ d₁ = d₂ := by
  fin_cases s₁ <;> fin_cases d₁ <;> fin_cases s₂ <;> fin_cases d₂ <;>
    simp [recvOut, routeSpec] at ht₁ ht₂ h ⊢

private theorem recvOut_disjoint_01 (s₁ d₁ s₂ d₂ : Fin 2)
    (ht₂ : (routeSpec s₂ d₂).twoTokens = Bool.true) :
    recvOut d₁.val (routeSpec s₁ d₁).startVal ≠
      recvOut d₂.val ((routeSpec s₂ d₂).startVal + 1) := by
  fin_cases s₁ <;> fin_cases d₁ <;> fin_cases s₂ <;> fin_cases d₂ <;>
    simp [recvOut, routeSpec] at ht₂ ⊢

private theorem startOff_ne_other (s d : Fin 2) :
    (∀ s' d' : Fin 2, startOff s.val d.val ≠ endOff s'.val d'.val) ∧
    (∀ s' d' : Fin 2, startOff s.val d.val ≠ tailAddr s'.val d'.val) ∧
    (∀ s' d' : Fin 2, startOff s.val d.val ≠ headAddr s'.val d'.val) ∧
    (∀ s' d' : Fin 2, startOff s.val d.val ≠ slotAddr s'.val d'.val) ∧
    (∀ d' row, startOff s.val d.val ≠ recvOut d' row) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro s' d' h; have := congrArg Addr.region h; fin_cases s <;> fin_cases s' <;> simp [startOff, endOff] at this <;> contradiction
  · intro s' d' h; have := congrArg Addr.region h; fin_cases s <;> fin_cases s' <;> simp [startOff, tailAddr] at this <;> contradiction
  · intro s' d' h; have := congrArg Addr.region h; fin_cases s <;> fin_cases s' <;> simp [startOff, headAddr] at this <;> contradiction
  · intro s' d' h; have := congrArg Addr.region h; fin_cases s <;> fin_cases s' <;> simp [startOff, slotAddr] at this <;> contradiction
  · intro d' row h; have := congrArg Addr.region h; fin_cases s <;> simp [startOff, recvOut] at this <;> contradiction

private theorem endOff_ne_other (s d : Fin 2) :
    (∀ s' d' : Fin 2, endOff s.val d.val ≠ startOff s'.val d'.val) ∧
    (∀ s' d' : Fin 2, endOff s.val d.val ≠ tailAddr s'.val d'.val) ∧
    (∀ s' d' : Fin 2, endOff s.val d.val ≠ headAddr s'.val d'.val) ∧
    (∀ s' d' : Fin 2, endOff s.val d.val ≠ slotAddr s'.val d'.val) ∧
    (∀ d' row, endOff s.val d.val ≠ recvOut d' row) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro s' d' h; have := congrArg Addr.region h; fin_cases s <;> fin_cases s' <;> simp [endOff, startOff] at this <;> contradiction
  · intro s' d' h; have := congrArg Addr.region h; fin_cases s <;> fin_cases s' <;> simp [endOff, tailAddr] at this <;> contradiction
  · intro s' d' h; have := congrArg Addr.region h; fin_cases s <;> fin_cases s' <;> simp [endOff, headAddr] at this <;> contradiction
  · intro s' d' h; have := congrArg Addr.region h; fin_cases s <;> fin_cases s' <;> simp [endOff, slotAddr] at this <;> contradiction
  · intro d' row h; have := congrArg Addr.region h; fin_cases s <;> simp [endOff, recvOut] at this <;> contradiction

private theorem tailAddr_ne_other (s d : Fin 2) :
    (∀ s' d' : Fin 2, tailAddr s.val d.val ≠ startOff s'.val d'.val) ∧
    (∀ s' d' : Fin 2, tailAddr s.val d.val ≠ endOff s'.val d'.val) ∧
    (∀ s' d' : Fin 2, tailAddr s.val d.val ≠ headAddr s'.val d'.val) ∧
    (∀ s' d' : Fin 2, tailAddr s.val d.val ≠ slotAddr s'.val d'.val) ∧
    (∀ d' row, tailAddr s.val d.val ≠ recvOut d' row) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro s' d' h; have := congrArg Addr.region h; fin_cases s <;> fin_cases s' <;> simp [tailAddr, startOff] at this <;> contradiction
  · intro s' d' h; have := congrArg Addr.region h; fin_cases s <;> fin_cases s' <;> simp [tailAddr, endOff] at this <;> contradiction
  · intro s' d' h; have := congrArg Addr.region h; fin_cases s <;> fin_cases s' <;> simp [tailAddr, headAddr] at this <;> contradiction
  · intro s' d' h; have := congrArg Addr.region h; fin_cases s <;> fin_cases s' <;> simp [tailAddr, slotAddr] at this <;> contradiction
  · intro d' row h; have := congrArg Addr.region h; fin_cases s <;> simp [tailAddr, recvOut] at this <;> contradiction

private theorem headAddr_ne_other (s d : Fin 2) :
    (∀ s' d' : Fin 2, headAddr s.val d.val ≠ startOff s'.val d'.val) ∧
    (∀ s' d' : Fin 2, headAddr s.val d.val ≠ endOff s'.val d'.val) ∧
    (∀ s' d' : Fin 2, headAddr s.val d.val ≠ tailAddr s'.val d'.val) ∧
    (∀ s' d' : Fin 2, headAddr s.val d.val ≠ slotAddr s'.val d'.val) ∧
    (∀ d' row, headAddr s.val d.val ≠ recvOut d' row) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro s' d' h; have := congrArg Addr.region h; fin_cases s <;> fin_cases s' <;> simp [headAddr, startOff] at this <;> contradiction
  · intro s' d' h; have := congrArg Addr.region h; fin_cases s <;> fin_cases s' <;> simp [headAddr, endOff] at this <;> contradiction
  · intro s' d' h; have := congrArg Addr.region h; fin_cases s <;> fin_cases s' <;> simp [headAddr, tailAddr] at this <;> contradiction
  · intro s' d' h; have := congrArg Addr.region h; fin_cases s <;> fin_cases s' <;> simp [headAddr, slotAddr] at this <;> contradiction
  · intro d' row h; have := congrArg Addr.region h; fin_cases s <;> simp [headAddr, recvOut] at this <;> contradiction

private theorem slotAddr_ne_other (s d : Fin 2) :
    (∀ s' d' : Fin 2, slotAddr s.val d.val ≠ startOff s'.val d'.val) ∧
    (∀ s' d' : Fin 2, slotAddr s.val d.val ≠ endOff s'.val d'.val) ∧
    (∀ s' d' : Fin 2, slotAddr s.val d.val ≠ tailAddr s'.val d'.val) ∧
    (∀ s' d' : Fin 2, slotAddr s.val d.val ≠ headAddr s'.val d'.val) ∧
    (∀ d' row, slotAddr s.val d.val ≠ recvOut d' row) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro s' d' h; have := congrArg Addr.region h; fin_cases s <;> fin_cases s' <;> simp [slotAddr, startOff] at this <;> contradiction
  · intro s' d' h; have := congrArg Addr.region h; fin_cases s <;> fin_cases s' <;> simp [slotAddr, endOff] at this <;> contradiction
  · intro s' d' h; have := congrArg Addr.region h; fin_cases s <;> fin_cases s' <;> simp [slotAddr, tailAddr] at this <;> contradiction
  · intro s' d' h; have := congrArg Addr.region h; fin_cases s <;> fin_cases s' <;> simp [slotAddr, headAddr] at this <;> contradiction
  · intro d' row h; have := congrArg Addr.region h; fin_cases s <;> simp [slotAddr, recvOut] at this <;> contradiction

private theorem startOff_inj {s₁ d₁ s₂ d₂ : Fin 2}
    (h : startOff s₁.val d₁.val = startOff s₂.val d₂.val) : s₁ = s₂ ∧ d₁ = d₂ := by
  fin_cases s₁ <;> fin_cases d₁ <;> fin_cases s₂ <;> fin_cases d₂ <;> simp [startOff] at h ⊢ <;> contradiction

private theorem endOff_inj {s₁ d₁ s₂ d₂ : Fin 2}
    (h : endOff s₁.val d₁.val = endOff s₂.val d₂.val) : s₁ = s₂ ∧ d₁ = d₂ := by
  fin_cases s₁ <;> fin_cases d₁ <;> fin_cases s₂ <;> fin_cases d₂ <;> simp [endOff] at h ⊢ <;> contradiction

private theorem tailAddr_inj {s₁ d₁ s₂ d₂ : Fin 2}
    (h : tailAddr s₁.val d₁.val = tailAddr s₂.val d₂.val) : s₁ = s₂ ∧ d₁ = d₂ := by
  fin_cases s₁ <;> fin_cases d₁ <;> fin_cases s₂ <;> fin_cases d₂ <;> simp [tailAddr] at h ⊢ <;> contradiction

private theorem headAddr_inj {s₁ d₁ s₂ d₂ : Fin 2}
    (h : headAddr s₁.val d₁.val = headAddr s₂.val d₂.val) : s₁ = s₂ ∧ d₁ = d₂ := by
  fin_cases s₁ <;> fin_cases d₁ <;> fin_cases s₂ <;> fin_cases d₂ <;> simp [headAddr] at h ⊢ <;> contradiction

private theorem slotAddr_inj {s₁ d₁ s₂ d₂ : Fin 2}
    (h : slotAddr s₁.val d₁.val = slotAddr s₂.val d₂.val) : s₁ = s₂ ∧ d₁ = d₂ := by
  fin_cases s₁ <;> fin_cases d₁ <;> fin_cases s₂ <;> fin_cases d₂ <;> simp [slotAddr] at h ⊢ <;> contradiction

/-- Extend a `RouteLog` across appending an occurrence that touches none of `(s, d)`'s
`slotAddr`, `tailAddr` (writes), or `headAddr` (writes). -/
private noncomputable def routeLog_append_other {s d : Fin 2} {h : History} {x : Occurrence} {sSt rSt : Nat}
    (rl : RouteLog s d h sSt rSt)
    (hSlot : ∀ k m, ¬ x.access (slotAddr s.val d.val) k m)
    (hTail : ∀ k m, x.access (tailAddr s.val d.val) k m → k.writes = Bool.false)
    (hHead : ∀ k m, x.access (headAddr s.val d.val) k m → k.writes = Bool.false) :
    RouteLog s d (h ++ [x]) sSt rSt :=
  { iW0 := rl.iW0, iT1 := rl.iT1, iWT1 := rl.iWT1, iR0 := rl.iR0, iH1 := rl.iH1,
    iWH1 := rl.iWH1, iW1 := rl.iW1, iT2 := rl.iT2, iWT2 := rl.iWT2, iR1 := rl.iR1
    atW0 := fun hs => let ⟨hl, he⟩ := rl.atW0 hs; ⟨by simp; omega, by rw [getElem?_append_old hl]; exact he⟩
    atT1 := fun hs => let ⟨hl, ho, he⟩ := rl.atT1 hs; ⟨by simp; omega, ho, by rw [getElem?_append_old hl]; exact he⟩
    atWT1 := fun hr => let ⟨hl, ho, he⟩ := rl.atWT1 hr; ⟨by simp; omega, ho, by rw [getElem?_append_old hl]; exact he⟩
    atR0 := fun hr => let ⟨hl, ho, he⟩ := rl.atR0 hr; ⟨by simp; omega, ho, by rw [getElem?_append_old hl]; exact he⟩
    atH1 := fun hr => let ⟨hl, ho, he⟩ := rl.atH1 hr; ⟨by simp; omega, ho, by rw [getElem?_append_old hl]; exact he⟩
    atWH1 := fun ht hs => let ⟨hl, ho, he⟩ := rl.atWH1 ht hs; ⟨by simp; omega, ho, by rw [getElem?_append_old hl]; exact he⟩
    atW1 := fun ht hs => let ⟨hl, ho, he⟩ := rl.atW1 ht hs; ⟨by simp; omega, ho, by rw [getElem?_append_old hl]; exact he⟩
    atT2 := fun ht hs => let ⟨hl, ho, he⟩ := rl.atT2 ht hs; ⟨by simp; omega, ho, by rw [getElem?_append_old hl]; exact he⟩
    atWT2 := fun ht hr => let ⟨hl, ho, he⟩ := rl.atWT2 ht hr; ⟨by simp; omega, ho, by rw [getElem?_append_old hl]; exact he⟩
    atR1 := fun ht hr => let ⟨hl, ho, he⟩ := rl.atR1 ht hr; ⟨by simp; omega, ho, by rw [getElem?_append_old hl]; exact he⟩
    slotOnly := fun i y k m hy ha => by
      rw [getElem?_append_singleton] at hy
      split_ifs at hy with hi heq
      · exact rl.slotOnly i y k m hy ha
      · cases hy; exact absurd ha (hSlot k m)
    tailWriteOnly := fun i y k m hy ha hw => by
      rw [getElem?_append_singleton] at hy
      split_ifs at hy with hi heq
      · exact rl.tailWriteOnly i y k m hy ha hw
      · cases hy; rw [hTail k m ha] at hw; cases hw
    headWriteOnly := fun i y k m hy ha hw => by
      rw [getElem?_append_singleton] at hy
      split_ifs at hy with hi heq
      · exact rl.headWriteOnly i y k m hy ha hw
      · cases hy; rw [hHead k m ha] at hw; cases hw }

private theorem occClean_append_nonOut {h : History} {x : Occurrence}
    (hc : OccClean h)
    (hx : ∀ p k m, x.access p k m →
      (∃ o, m = .atomic .sys o) ∨ (∃ s d : Fin 2, p = slotAddr s.val d.val))
    (hNoOut : ∀ s d : Fin 2, ∀ k m,
      ¬ x.access (recvOut d.val (routeSpec s d).startVal) k m ∧
      ((routeSpec s d).twoTokens = Bool.true →
        ¬ x.access (recvOut d.val ((routeSpec s d).startVal + 1)) k m)) :
    OccClean (h ++ [x]) := by
  intro i y p k m hy ha
  rw [getElem?_append_singleton] at hy
  split_ifs at hy with hi heq
  · rcases hc i y p k m hy ha with hSys | hSlot | ⟨s, d, ⟨hp, hUniq⟩ | ⟨ht, hp, hUniq⟩⟩
    · exact Or.inl hSys
    · exact Or.inr (Or.inl hSlot)
    · refine Or.inr (Or.inr ⟨s, d, Or.inl ⟨hp, fun j z k' m' hz haz => ?_⟩⟩)
      rw [getElem?_append_singleton] at hz
      split_ifs at hz with hj heqj
      · exact hUniq j z k' m' hz haz
      · cases hz; subst hp; exact absurd haz (hNoOut s d k' m').1
    · refine Or.inr (Or.inr ⟨s, d, Or.inr ⟨ht, hp, fun j z k' m' hz haz => ?_⟩⟩)
      rw [getElem?_append_singleton] at hz
      split_ifs at hz with hj heqj
      · exact hUniq j z k' m' hz haz
      · cases hz; subst hp; exact absurd haz ((hNoOut s d k' m').2 ht)
  · cases hy
    rcases hx p k m ha with hSys | hSlot
    · exact Or.inl hSys
    · exact Or.inr (Or.inl hSlot)

private theorem dispatchInv_segment_sender {c : Config DispatchPC} (inv : DispatchInv c)
    (s0 d0 : Fin 2) (pc : DispatchPC) (hAt : c.pc (senderGroup s0 d0) = some (.ready pc)) :
    Nonempty (DispatchInv
      { c with
        history := c.history ++ [.segment (senderGroup s0 d0) ∅ ∅]
        pc := Function.update c.pc (senderGroup s0 d0)
          (((dispatchProgram repairedVariant (senderGroup s0 d0)).next pc c.mem).cursor) }) := by
  have hCur := inv.pcS s0 d0
  rw [hAt] at hCur
  have hVal := inv.validS s0 d0
  have hNextSt : ∃ st', validSStage (routeSpec s0 d0) st' ∧
      st' = inv.sSt s0 d0 + 1 ∧
      ((dispatchProgram repairedVariant (senderGroup s0 d0)).next pc c.mem).cursor =
        senderCursor (routeSpec s0 d0) st' ∧
      (inv.sSt s0 d0 % 2 = 0) := by
    have hle := hVal.1
    have h1 := hVal.2
    have hst := inv.sSt s0 d0
    revert hCur hle h1
    generalize inv.sSt s0 d0 = st
    intro hCur hle h1
    match st with
    | 0 =>
      simp [senderCursor] at hCur; subst hCur
      refine ⟨1, ⟨by omega, fun _ => Or.inl (by omega)⟩, rfl, ?_, rfl⟩
      fin_cases s0 <;> fin_cases d0 <;> rfl
    | 2 =>
      simp [senderCursor] at hCur; subst hCur
      refine ⟨3, ⟨by omega, fun _ => Or.inl (by omega)⟩, rfl, ?_, rfl⟩
      fin_cases s0 <;> fin_cases d0 <;> rfl
    | 4 =>
      simp [senderCursor] at hCur; subst hCur
      refine ⟨5, ⟨by omega, fun _ => Or.inl (by omega)⟩, rfl, ?_, rfl⟩
      fin_cases s0 <;> fin_cases d0 <;> rfl
    | 6 =>
      simp [senderCursor] at hCur; subst hCur
      refine ⟨7, ⟨by omega, fun _ => Or.inl (by omega)⟩, rfl, ?_, rfl⟩
      fin_cases s0 <;> fin_cases d0 <;> rfl
    | 8 =>
      simp [senderCursor] at hCur; subst hCur
      have ht : (routeSpec s0 d0).twoTokens = Bool.true := by
        cases h : (routeSpec s0 d0).twoTokens
        · have := h1 h; omega
        · rfl
      refine ⟨9, ⟨by omega, fun hf => by rw [ht] at hf; cases hf⟩, rfl, ?_, rfl⟩
      fin_cases s0 <;> fin_cases d0 <;> simp [routeSpec] at ht <;> rfl
    | 10 =>
      simp [senderCursor] at hCur; subst hCur
      have ht : (routeSpec s0 d0).twoTokens = Bool.true := by
        cases h : (routeSpec s0 d0).twoTokens
        · have := h1 h; omega
        · rfl
      refine ⟨11, ⟨by omega, fun hf => by rw [ht] at hf; cases hf⟩, rfl, ?_, rfl⟩
      fin_cases s0 <;> fin_cases d0 <;> simp [routeSpec] at ht <;> rfl
    | 12 =>
      simp [senderCursor] at hCur; subst hCur
      have ht : (routeSpec s0 d0).twoTokens = Bool.true := by
        cases h : (routeSpec s0 d0).twoTokens
        · have := h1 h; omega
        · rfl
      refine ⟨13, ⟨by omega, fun hf => by rw [ht] at hf; cases hf⟩, rfl, ?_, rfl⟩
      fin_cases s0 <;> fin_cases d0 <;> simp [routeSpec] at ht <;> rfl
    | 14 =>
      simp [senderCursor] at hCur; subst hCur
      refine ⟨15, ⟨by omega, fun _ => Or.inr (Or.inr rfl)⟩, rfl, ?_, rfl⟩
      fin_cases s0 <;> fin_cases d0 <;> rfl
    | 1 | 3 | 5 | 7 | 9 | 11 | 13 | 15 => simp [senderCursor] at hCur
    | n + 16 => omega
  obtain ⟨st', hVal', hEqSt', hCur', hEven⟩ := hNextSt
  -- Since old stage was even (`2k`), `st' = 2k + 1` leaves every `2m ≤ st` threshold unchanged!
  have hThresh : ∀ m : Nat, (2 * m ≤ st') ↔ (2 * m ≤ inv.sSt s0 d0) := by
    intro m; omega
  let newS := fun s d => if s = s0 ∧ d = d0 then st' else inv.sSt s d
  have hThreshFn : ∀ s d m, (2 * m ≤ newS s d) ↔ (2 * m ≤ inv.sSt s d) := by
    intro s d m; dsimp [newS]; split_ifs with h
    · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact hThresh m
    · rfl
  constructor
  refine
    { pendingEmpty := inv.pendingEmpty
      sSt := newS
      rSt := inv.rSt
      validS := fun s d => by
        dsimp [newS]; split_ifs with h
        · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact hVal'
        · exact inv.validS s d
      validR := inv.validR
      pcS := fun s d => by
        dsimp [newS]
        by_cases h : s = s0 ∧ d = d0
        · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp [hCur']
        · have hne : senderGroup s d ≠ senderGroup s0 d0 := fun heq => h (senderGroup_inj heq)
          simp [h, Function.update_of_ne hne, inv.pcS s d]
      pcR := fun s d => by
        simp [Function.update_of_ne (senderGroup_ne_recvGroup s0 d0 d s).symm, inv.pcR s d]
      pcOther := fun a hS hR => by
        simp [Function.update_of_ne (hS s0 d0), inv.pcOther a hS hR]
      ordStart := fun s d hr => (hThreshFn s d 1).mpr (inv.ordStart s d hr)
      ordEnd := fun s d hr => (hThreshFn s d 2).mpr (inv.ordEnd s d hr)
      ordTail1 := fun s d hr => (hThreshFn s d 4).mpr (inv.ordTail1 s d hr)
      ordHead1 := fun s d ht hs => inv.ordHead1 s d ht ((hThreshFn s d 5).mp hs)
      ordTail2 := fun s d ht hr => (hThreshFn s d 7).mpr (inv.ordTail2 s d ht hr)
      memStart := fun s d => by simpa [hThreshFn s d 1] using inv.memStart s d
      memEnd := fun s d => by simpa [hThreshFn s d 2] using inv.memEnd s d
      memTail := fun s d => by simpa [hThreshFn s d 7, hThreshFn s d 4] using inv.memTail s d
      memHead := inv.memHead
      memSlot := fun s d => by simpa [hThreshFn s d 6, hThreshFn s d 3] using inv.memSlot s d
      memOut0 := inv.memOut0
      memOut1 := inv.memOut1
      routeLog := fun s d => by
        dsimp only
        have rl := routeLog_append_other (x := .segment (senderGroup s0 d0) ∅ ∅) (inv.routeLog s d)
          (fun k m => no_access_segment _ _ k m)
          (fun k m ha => absurd ha (no_access_segment _ _ k m))
          (fun k m ha => absurd ha (no_access_segment _ _ k m))
        exact
          { iW0 := rl.iW0, iT1 := rl.iT1, iWT1 := rl.iWT1, iR0 := rl.iR0, iH1 := rl.iH1,
            iWH1 := rl.iWH1, iW1 := rl.iW1, iT2 := rl.iT2, iWT2 := rl.iWT2, iR1 := rl.iR1
            atW0 := fun hs => rl.atW0 ((hThreshFn s d 3).mp hs)
            atT1 := fun hs => rl.atT1 ((hThreshFn s d 4).mp hs)
            atWT1 := rl.atWT1
            atR0 := rl.atR0
            atH1 := rl.atH1
            atWH1 := fun ht hs => rl.atWH1 ht ((hThreshFn s d 5).mp hs)
            atW1 := fun ht hs => rl.atW1 ht ((hThreshFn s d 6).mp hs)
            atT2 := fun ht hs => rl.atT2 ht ((hThreshFn s d 7).mp hs)
            atWT2 := rl.atWT2
            atR1 := rl.atR1
            slotOnly := fun i y k m hy ha => by
              rcases rl.slotOnly i y k m hy ha with ⟨hs, rfl⟩ | h2 | ⟨ht, hs, rfl⟩ | h4
              · exact Or.inl ⟨(hThreshFn s d 3).mpr hs, rfl⟩
              · exact Or.inr (Or.inl h2)
              · exact Or.inr (Or.inr (Or.inl ⟨ht, (hThreshFn s d 6).mpr hs, rfl⟩))
              · exact Or.inr (Or.inr (Or.inr h4))
            tailWriteOnly := fun i y k m hy ha hw => by
              rcases rl.tailWriteOnly i y k m hy ha hw with ⟨hs, rfl⟩ | ⟨ht, hs, rfl⟩
              · exact Or.inl ⟨(hThreshFn s d 4).mpr hs, rfl⟩
              · exact Or.inr ⟨ht, (hThreshFn s d 7).mpr hs, rfl⟩
            headWriteOnly := rl.headWriteOnly }
      out0Before := fun s d hlt i x k m hx ha => by
        rw [getElem?_append_singleton] at hx
        split_ifs at hx with hi heq
        · exact inv.out0Before s d hlt i x k m hx ha
        · cases hx; exact no_access_segment _ _ k m ha
      out1Before := fun s d ht hlt i x k m hx ha => by
        rw [getElem?_append_singleton] at hx
        split_ifs at hx with hi heq
        · exact inv.out1Before s d ht hlt i x k m hx ha
        · cases hx; exact no_access_segment _ _ k m ha
      occClean := occClean_append_nonOut inv.occClean
        (fun _ k m ha => absurd ha (no_access_segment _ _ k m))
        (fun _ _ k m => ⟨no_access_segment _ _ k m, fun _ => no_access_segment _ _ k m⟩) }

private theorem dispatchInv_segment_recv {c : Config DispatchPC} (inv : DispatchInv c)
    (d0 s0 : Fin 2) (pc : DispatchPC) (hAt : c.pc (recvGroup d0 s0) = some (.ready pc)) :
    Nonempty (DispatchInv
      { c with
        history := c.history ++ [.segment (recvGroup d0 s0) ∅ ∅]
        pc := Function.update c.pc (recvGroup d0 s0)
          (((dispatchProgram repairedVariant (recvGroup d0 s0)).next pc c.mem).cursor) }) := by
  have hCur := inv.pcR s0 d0
  rw [hAt] at hCur
  have hVal := inv.validR s0 d0
  have hNextSt : ∃ st', validRStage (routeSpec s0 d0) st' ∧
      st' = inv.rSt s0 d0 + 1 ∧
      ((dispatchProgram repairedVariant (recvGroup d0 s0)).next pc c.mem).cursor =
        recvCursor (routeSpec s0 d0) st' ∧
      (inv.rSt s0 d0 % 2 = 0) := by
    have hle := hVal.1
    have h1 := hVal.2
    revert hCur hle h1
    generalize inv.rSt s0 d0 = st
    intro hCur hle h1
    match st with
    | 0 =>
      simp [recvCursor] at hCur; subst hCur
      refine ⟨1, ⟨by omega, fun _ => Or.inl (by omega)⟩, rfl, ?_, rfl⟩
      fin_cases s0 <;> fin_cases d0 <;> rfl
    | 2 =>
      simp [recvCursor] at hCur; subst hCur
      refine ⟨3, ⟨by omega, fun _ => Or.inl (by omega)⟩, rfl, ?_, rfl⟩
      fin_cases s0 <;> fin_cases d0 <;> rfl
    | 4 =>
      simp [recvCursor] at hCur; subst hCur
      refine ⟨5, ⟨by omega, fun _ => Or.inl (by omega)⟩, rfl, ?_, rfl⟩
      fin_cases s0 <;> fin_cases d0 <;> rfl
    | 6 =>
      simp [recvCursor] at hCur; subst hCur
      refine ⟨7, ⟨by omega, fun _ => Or.inl (by omega)⟩, rfl, ?_, rfl⟩
      fin_cases s0 <;> fin_cases d0 <;> rfl
    | 8 =>
      simp [recvCursor] at hCur; subst hCur
      refine ⟨9, ⟨by omega, fun _ => Or.inl (by omega)⟩, rfl, ?_, rfl⟩
      fin_cases s0 <;> fin_cases d0 <;> rfl
    | 10 =>
      simp [recvCursor] at hCur; subst hCur
      refine ⟨11, ⟨by omega, fun _ => Or.inl (by omega)⟩, rfl, ?_, rfl⟩
      fin_cases s0 <;> fin_cases d0 <;> rfl
    | 12 =>
      simp [recvCursor] at hCur; subst hCur
      refine ⟨13, ⟨by omega, fun _ => Or.inl (by omega)⟩, rfl, ?_, rfl⟩
      fin_cases s0 <;> fin_cases d0 <;> rfl
    | 14 =>
      simp [recvCursor] at hCur; subst hCur
      refine ⟨15, ⟨by omega, fun _ => Or.inl (by omega)⟩, rfl, ?_, rfl⟩
      fin_cases s0 <;> fin_cases d0 <;> rfl
    | 16 =>
      simp [recvCursor] at hCur; subst hCur
      have ht : (routeSpec s0 d0).twoTokens = Bool.true := by
        cases h : (routeSpec s0 d0).twoTokens
        · have := h1 h; omega
        · rfl
      refine ⟨17, ⟨by omega, fun hf => by rw [ht] at hf; cases hf⟩, rfl, ?_, rfl⟩
      fin_cases s0 <;> fin_cases d0 <;> simp [routeSpec] at ht <;> rfl
    | 18 =>
      simp [recvCursor] at hCur; subst hCur
      have ht : (routeSpec s0 d0).twoTokens = Bool.true := by
        cases h : (routeSpec s0 d0).twoTokens
        · have := h1 h; omega
        · rfl
      refine ⟨19, ⟨by omega, fun hf => by rw [ht] at hf; cases hf⟩, rfl, ?_, rfl⟩
      fin_cases s0 <;> fin_cases d0 <;> simp [routeSpec] at ht <;> rfl
    | 20 =>
      simp [recvCursor] at hCur; subst hCur
      have ht : (routeSpec s0 d0).twoTokens = Bool.true := by
        cases h : (routeSpec s0 d0).twoTokens
        · have := h1 h; omega
        · rfl
      refine ⟨21, ⟨by omega, fun hf => by rw [ht] at hf; cases hf⟩, rfl, ?_, rfl⟩
      fin_cases s0 <;> fin_cases d0 <;> simp [routeSpec] at ht <;> rfl
    | 22 =>
      simp [recvCursor] at hCur; subst hCur
      have ht : (routeSpec s0 d0).twoTokens = Bool.true := by
        cases h : (routeSpec s0 d0).twoTokens
        · have := h1 h; omega
        · rfl
      refine ⟨23, ⟨by omega, fun hf => by rw [ht] at hf; cases hf⟩, rfl, ?_, rfl⟩
      fin_cases s0 <;> fin_cases d0 <;> simp [routeSpec] at ht <;> rfl
    | 24 =>
      simp [recvCursor] at hCur; subst hCur
      refine ⟨25, ⟨by omega, fun _ => Or.inr (Or.inr rfl)⟩, rfl, ?_, rfl⟩
      fin_cases s0 <;> fin_cases d0 <;> rfl
    | 1 | 3 | 5 | 7 | 9 | 11 | 13 | 15 | 17 | 19 | 21 | 23 | 25 => simp [recvCursor] at hCur
    | n + 26 => omega
  obtain ⟨st', hVal', hEqSt', hCur', hEven⟩ := hNextSt
  have hThresh : ∀ m : Nat, (2 * m ≤ st') ↔ (2 * m ≤ inv.rSt s0 d0) := by
    intro m; omega
  let newR := fun s d => if s = s0 ∧ d = d0 then st' else inv.rSt s d
  have hThreshFn : ∀ s d m, (2 * m ≤ newR s d) ↔ (2 * m ≤ inv.rSt s d) := by
    intro s d m; dsimp [newR]; split_ifs with h
    · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact hThresh m
    · rfl
  constructor
  refine
    { pendingEmpty := inv.pendingEmpty
      sSt := inv.sSt
      rSt := newR
      validS := inv.validS
      validR := fun s d => by
        dsimp [newR]; split_ifs with h
        · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact hVal'
        · exact inv.validR s d
      pcS := fun s d => by
        simp [Function.update_of_ne (senderGroup_ne_recvGroup s d d0 s0), inv.pcS s d]
      pcR := fun s d => by
        dsimp [newR]
        by_cases h : s = s0 ∧ d = d0
        · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp [hCur']
        · have hne : recvGroup d s ≠ recvGroup d0 s0 := fun heq =>
            let ⟨hd, hs⟩ := recvGroup_inj heq; h ⟨hs, hd⟩
          simp [h, Function.update_of_ne hne, inv.pcR s d]
      pcOther := fun a hS hR => by
        simp [Function.update_of_ne (hR d0 s0), inv.pcOther a hS hR]
      ordStart := fun s d hr => inv.ordStart s d ((hThreshFn s d 1).mp hr)
      ordEnd := fun s d hr => inv.ordEnd s d ((hThreshFn s d 3).mp hr)
      ordTail1 := fun s d hr => inv.ordTail1 s d ((hThreshFn s d 5).mp hr)
      ordHead1 := fun s d ht hs => (hThreshFn s d 8).mpr (inv.ordHead1 s d ht hs)
      ordTail2 := fun s d ht hr => inv.ordTail2 s d ht ((hThreshFn s d 9).mp hr)
      memStart := inv.memStart
      memEnd := inv.memEnd
      memTail := inv.memTail
      memHead := fun s d => by simpa [hThreshFn s d 12, hThreshFn s d 8] using inv.memHead s d
      memSlot := inv.memSlot
      memOut0 := fun s d => by simpa [hThreshFn s d 7] using inv.memOut0 s d
      memOut1 := fun s d ht => by simpa [hThreshFn s d 11] using inv.memOut1 s d ht
      routeLog := fun s d => by
        dsimp only
        have rl := routeLog_append_other (x := .segment (recvGroup d0 s0) ∅ ∅) (inv.routeLog s d)
          (fun k m => no_access_segment _ _ k m)
          (fun k m ha => absurd ha (no_access_segment _ _ k m))
          (fun k m ha => absurd ha (no_access_segment _ _ k m))
        exact
          { iW0 := rl.iW0, iT1 := rl.iT1, iWT1 := rl.iWT1, iR0 := rl.iR0, iH1 := rl.iH1,
            iWH1 := rl.iWH1, iW1 := rl.iW1, iT2 := rl.iT2, iWT2 := rl.iWT2, iR1 := rl.iR1
            atW0 := rl.atW0
            atT1 := rl.atT1
            atWT1 := fun hr => rl.atWT1 ((hThreshFn s d 5).mp hr)
            atR0 := fun hr => rl.atR0 ((hThreshFn s d 6).mp hr)
            atH1 := fun hr => rl.atH1 ((hThreshFn s d 8).mp hr)
            atWH1 := rl.atWH1
            atW1 := rl.atW1
            atT2 := rl.atT2
            atWT2 := fun ht hr => rl.atWT2 ht ((hThreshFn s d 9).mp hr)
            atR1 := fun ht hr => rl.atR1 ht ((hThreshFn s d 10).mp hr)
            slotOnly := fun i y k m hy ha => by
              rcases rl.slotOnly i y k m hy ha with h1 | ⟨hr, rfl⟩ | h3 | ⟨ht, hr, rfl⟩
              · exact Or.inl h1
              · exact Or.inr (Or.inl ⟨(hThreshFn s d 6).mpr hr, rfl⟩)
              · exact Or.inr (Or.inr (Or.inl h3))
              · exact Or.inr (Or.inr (Or.inr ⟨ht, (hThreshFn s d 10).mpr hr, rfl⟩))
            tailWriteOnly := rl.tailWriteOnly
            headWriteOnly := fun i y k m hy ha hw => by
              rcases rl.headWriteOnly i y k m hy ha hw with ⟨hr, rfl⟩ | ⟨ht, hr, hlt⟩
              · exact Or.inl ⟨(hThreshFn s d 8).mpr hr, rfl⟩
              · exact Or.inr ⟨ht, (hThreshFn s d 12).mpr hr, hlt⟩ }
      out0Before := fun s d hlt i x k m hx ha => by
        have hlt' : inv.rSt s d < 14 := by
          by_contra hge; exact absurd ((hThreshFn s d 7).mpr (by omega)) (by omega)
        rw [getElem?_append_singleton] at hx
        split_ifs at hx with hi heq
        · exact inv.out0Before s d hlt' i x k m hx ha
        · cases hx; exact no_access_segment _ _ k m ha
      out1Before := fun s d ht hlt i x k m hx ha => by
        have hlt' : inv.rSt s d < 22 := by
          by_contra hge; exact absurd ((hThreshFn s d 11).mpr (by omega)) (by omega)
        rw [getElem?_append_singleton] at hx
        split_ifs at hx with hi heq
        · exact inv.out1Before s d ht hlt' i x k m hx ha
        · cases hx; exact no_access_segment _ _ k m ha
      occClean := occClean_append_nonOut inv.occClean
        (fun _ k m ha => absurd ha (no_access_segment _ _ k m))
        (fun _ _ k m => ⟨no_access_segment _ _ k m, fun _ => no_access_segment _ _ k m⟩) }

-- Fire helper for a singleton store emission
private theorem fireGroup_singleton_store {l : Launch DispatchPC} {a b : Agent} {m final : Machine}
    {p : Addr} {md : Mode} {v : MemCell} {vals : List (Option MemCell)}
    (fg : FireGroup l a m [⟨b, .access .store p md, .store v⟩] final vals) :
    final = ⟨l.cells.put m.mem p v, m.history ++ [.issued a ⟨b, .access .store p md, .store v⟩], m.pending⟩ ∧
    vals = [none] := by
  cases fg with
  | cons _ _ _ f1 frest =>
    cases f1
    cases frest
    exact ⟨rfl, rfl⟩

-- Fire helper for a singleton load emission
private theorem fireGroup_singleton_load {l : Launch DispatchPC} {a b : Agent} {m final : Machine}
    {p : Addr} {md : Mode} {vals : List (Option MemCell)}
    (fg : FireGroup l a m [⟨b, .access .load p md, .noValue⟩] final vals) :
    final = ⟨m.mem, m.history ++ [.issued a ⟨b, .access .load p md, .noValue⟩], m.pending⟩ ∧
    vals = [some (m.mem.cell p)] := by
  cases fg with
  | cons _ _ _ f1 frest =>
    cases f1
    cases frest
    exact ⟨rfl, rfl⟩

-- Fire helper for a singleton word wait emission
private theorem fireGroup_singleton_wait {l : Launch DispatchPC} {a b : Agent} {m final : Machine}
    {p : Addr} {cmp : Cmp} {n : Nat} {md : Mode} {vals : List (Option MemCell)}
    (fg : FireGroup l a m [⟨b, .wait (.word p) cmp n md, .noValue⟩] final vals) :
    ∃ old, (m.mem.cell p).readAs .nat = some old ∧ cmp.holds old n ∧
      final = ⟨m.mem, m.history ++ [.issued a ⟨b, .wait (.word p) cmp n md, .noValue⟩], m.pending⟩ ∧
      vals = [some (.of .nat old)] := by
  cases fg with
  | cons _ _ _ f1 frest =>
    cases f1 with
    | wait _ _ _ _ _ _ hCnt hHolds =>
      cases frest
      exact ⟨_, hCnt, hHolds, rfl, rfl⟩

private theorem dispatchInv_fire_sender {c : Config DispatchPC} (inv : DispatchInv c)
    (s0 d0 : Fin 2) (h : Emission) (t : List Emission) (k : List (Option MemCell) → DispatchPC)
    (final : Machine) (vals : List (Option MemCell))
    (hAt : c.pc (senderGroup s0 d0) = some (.waiting h t k))
    (hFg : FireGroup (twoRankDispatchLaunch repairedVariant) (senderGroup s0 d0) c.toMachine (h :: t) final vals) :
    Nonempty (DispatchInv { final with pc := Function.update c.pc (senderGroup s0 d0) (some (.ready (k vals))) }) := by
  have hCur := inv.pcS s0 d0
  rw [hAt] at hCur
  have hVal := inv.validS s0 d0
  have hle := hVal.1
  have h1 := hVal.2
  -- Case split on the 7 odd sender stages (`1, 3, 5, 7, 9, 11, 13`)
  rcases hEq : inv.sSt s0 d0 with _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _
  · simp [senderCursor, hEq] at hCur
  · -- Stage 1: st startOff (encodeOffset startVal) sysRlx -> Stage 2
    simp [senderCursor, hEq] at hCur
    rcases hCur with ⟨rfl, rfl, rfl⟩
    obtain ⟨hFin, rfl⟩ := fireGroup_singleton_store hFg
    let newS := fun s d => if s = s0 ∧ d = d0 then 2 else inv.sSt s d
    have hSameOther : ∀ s d, ¬ (s = s0 ∧ d = d0) → newS s d = inv.sSt s d := fun s d hne => if_neg hne
    have hNew0 : newS s0 d0 = 2 := by simp [newS]
    constructor
    refine
      { pendingEmpty := by rw [hFin]; exact inv.pendingEmpty
        sSt := newS, rSt := inv.rSt
        validS := fun s d => by
          dsimp [newS]; split_ifs with h
          · exact ⟨by omega, fun _ => Or.inl (by omega)⟩
          · exact inv.validS s d
        validR := inv.validR
        pcS := fun s d => by
          dsimp [newS]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp [senderCursor]
          · simp [h, Function.update_of_ne (fun heq => h (senderGroup_inj heq)), inv.pcS s d]
        pcR := fun s d => by
          simp [Function.update_of_ne (senderGroup_ne_recvGroup s0 d0 d s).symm, inv.pcR s d]
        pcOther := fun a hS hR => by
          simp [Function.update_of_ne (hS s0 d0), inv.pcOther a hS hR]
        ordStart := fun s d hr => by
          dsimp [newS]; split_ifs with h
          · omega
          · exact inv.ordStart s d hr
        ordEnd := fun s d hr => by
          dsimp [newS]; split_ifs with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; have := inv.ordEnd s0 d0 hr; omega
          · exact inv.ordEnd s d hr
        ordTail1 := fun s d hr => by
          dsimp [newS]; split_ifs with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; have := inv.ordTail1 s0 d0 hr; omega
          · exact inv.ordTail1 s d hr
        ordHead1 := fun s d ht hs => by
          dsimp [newS] at hs; split_ifs at hs with h
          · omega
          · exact inv.ordHead1 s d ht hs
        ordTail2 := fun s d ht hr => by
          dsimp [newS]; split_ifs with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; have := inv.ordTail2 s0 d0 ht hr; omega
          · exact inv.ordTail2 s d ht hr
        memStart := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newS]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp [DistState.cell_putCell]
          · have hne : startOff s.val d.val ≠ startOff s0.val d0.val := fun heq => h (startOff_inj heq)
            simp [h, DistState.cell_putCell_ne _ hne, inv.memStart s d]
        memEnd := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newS]
          have hne := (startOff_ne_other s0 d0).1 s d
          rw [DistState.cell_putCell_ne _ hne.symm]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memEnd s0 d0
          · simp only [if_neg h]; exact inv.memEnd s d
        memTail := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newS]
          have hne := (startOff_ne_other s0 d0).2.1 s d
          rw [DistState.cell_putCell_ne _ hne.symm]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memTail s0 d0
          · simp only [if_neg h]; exact inv.memTail s d
        memHead := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites]
          rw [DistState.cell_putCell_ne _ ((startOff_ne_other s0 d0).2.2.1 s d).symm]
          exact inv.memHead s d
        memSlot := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newS]
          rw [DistState.cell_putCell_ne _ ((startOff_ne_other s0 d0).2.2.2.1 s d).symm]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memSlot s0 d0
          · simp only [if_neg h]; exact inv.memSlot s d
        memOut0 := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites]
          rw [DistState.cell_putCell_ne _ ((startOff_ne_other s0 d0).2.2.2.2 d.val _).symm]
          exact inv.memOut0 s d
        memOut1 := fun s d ht => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites]
          rw [DistState.cell_putCell_ne _ ((startOff_ne_other s0 d0).2.2.2.2 d.val _).symm]
          exact inv.memOut1 s d ht
        routeLog := fun s d => by
          have rl : RouteLog s d final.history (inv.sSt s d) (inv.rSt s d) := by
            rw [hFin]; dsimp only
            exact routeLog_append_other (inv.routeLog s d)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (startOff_ne_other s0 d0).2.2.2.1 s d ha.2.1.symm)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact absurd ha.2.1.symm ((startOff_ne_other s0 d0).2.1 s d))
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact absurd ha.2.1.symm ((startOff_ne_other s0 d0).2.2.1 s d))
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [newS, and_self, ↓reduceIte]
            exact
              { iW0 := rl.iW0, iT1 := rl.iT1, iWT1 := rl.iWT1, iR0 := rl.iR0, iH1 := rl.iH1,
                iWH1 := rl.iWH1, iW1 := rl.iW1, iT2 := rl.iT2, iWT2 := rl.iWT2, iR1 := rl.iR1
                atW0 := fun hs => by omega
                atT1 := fun hs => by omega
                atWT1 := rl.atWT1, atR0 := rl.atR0, atH1 := rl.atH1
                atWH1 := fun _ hs => by omega
                atW1 := fun _ hs => by omega
                atT2 := fun _ hs => by omega
                atWT2 := rl.atWT2, atR1 := rl.atR1
                slotOnly := fun i y k m hy ha => by
                  rcases rl.slotOnly i y k m hy ha with ⟨hs, _⟩ | h2 | ⟨_, hs, _⟩ | h4
                  · omega
                  · exact Or.inr (Or.inl h2)
                  · omega
                  · exact Or.inr (Or.inr (Or.inr h4))
                tailWriteOnly := fun i y k m hy ha hw => by
                  rcases rl.tailWriteOnly i y k m hy ha hw with ⟨hs, _⟩ | ⟨_, hs, _⟩ <;> omega
                headWriteOnly := rl.headWriteOnly }
          · simp only [hSameOther s d h]; exact rl
        out0Before := fun s d hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · exact inv.out0Before s d hlt i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (startOff_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm
        out1Before := fun s d ht hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · exact inv.out1Before s d ht hlt i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (startOff_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm
        occClean := by
          rw [hFin]
          exact occClean_append_nonOut inv.occClean
            (fun p k m ha => by
              rw [access_issued_iff] at ha; simp [Event.accesses, sysRlx] at ha
              exact Or.inl ⟨.relaxed, ha.2.2⟩)
            (fun s d k m =>
              ⟨fun ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (startOff_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm,
               fun _ ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (startOff_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm⟩) }
  · simp [senderCursor, hEq] at hCur
  · -- Stage 3: st endOff (encodeOffset endVal) sysRlx -> Stage 4
    simp [senderCursor, hEq] at hCur
    rcases hCur with ⟨rfl, rfl, rfl⟩
    obtain ⟨hFin, rfl⟩ := fireGroup_singleton_store hFg
    let newS := fun s d => if s = s0 ∧ d = d0 then 4 else inv.sSt s d
    constructor
    refine
      { pendingEmpty := by rw [hFin]; exact inv.pendingEmpty
        sSt := newS, rSt := inv.rSt
        validS := fun s d => by
          dsimp [newS]; split_ifs with h
          · exact ⟨by omega, fun _ => Or.inl (by omega)⟩
          · exact inv.validS s d
        validR := inv.validR
        pcS := fun s d => by
          dsimp [newS]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp [senderCursor]
          · simp [h, Function.update_of_ne (fun heq => h (senderGroup_inj heq)), inv.pcS s d]
        pcR := fun s d => by
          simp [Function.update_of_ne (senderGroup_ne_recvGroup s0 d0 d s).symm, inv.pcR s d]
        pcOther := fun a hS hR => by
          simp [Function.update_of_ne (hS s0 d0), inv.pcOther a hS hR]
        ordStart := fun s d hr => by
          dsimp [newS]; split_ifs with h
          · omega
          · exact inv.ordStart s d hr
        ordEnd := fun s d hr => by
          dsimp [newS]; split_ifs with h
          · omega
          · exact inv.ordEnd s d hr
        ordTail1 := fun s d hr => by
          dsimp [newS]; split_ifs with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; have := inv.ordTail1 s0 d0 hr; omega
          · exact inv.ordTail1 s d hr
        ordHead1 := fun s d ht hs => by
          dsimp [newS] at hs; split_ifs at hs with h
          · omega
          · exact inv.ordHead1 s d ht hs
        ordTail2 := fun s d ht hr => by
          dsimp [newS]; split_ifs with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; have := inv.ordTail2 s0 d0 ht hr; omega
          · exact inv.ordTail2 s d ht hr
        memStart := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newS]
          rw [DistState.cell_putCell_ne _ ((endOff_ne_other s0 d0).1 s d).symm]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memStart s0 d0
          · simp only [if_neg h]; exact inv.memStart s d
        memEnd := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newS]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp [DistState.cell_putCell]
          · have hne : endOff s.val d.val ≠ endOff s0.val d0.val := fun heq => h (endOff_inj heq)
            simp [h, DistState.cell_putCell_ne _ hne, inv.memEnd s d]
        memTail := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newS]
          rw [DistState.cell_putCell_ne _ ((endOff_ne_other s0 d0).2.1 s d).symm]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memTail s0 d0
          · simp only [if_neg h]; exact inv.memTail s d
        memHead := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites]
          rw [DistState.cell_putCell_ne _ ((endOff_ne_other s0 d0).2.2.1 s d).symm]
          exact inv.memHead s d
        memSlot := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newS]
          rw [DistState.cell_putCell_ne _ ((endOff_ne_other s0 d0).2.2.2.1 s d).symm]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memSlot s0 d0
          · simp only [if_neg h]; exact inv.memSlot s d
        memOut0 := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites]
          rw [DistState.cell_putCell_ne _ ((endOff_ne_other s0 d0).2.2.2.2 d.val _).symm]
          exact inv.memOut0 s d
        memOut1 := fun s d ht => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites]
          rw [DistState.cell_putCell_ne _ ((endOff_ne_other s0 d0).2.2.2.2 d.val _).symm]
          exact inv.memOut1 s d ht
        routeLog := fun s d => by
          have rl : RouteLog s d final.history (inv.sSt s d) (inv.rSt s d) := by
            rw [hFin]; dsimp only
            exact routeLog_append_other (inv.routeLog s d)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (endOff_ne_other s0 d0).2.2.2.1 s d ha.2.1.symm)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact absurd ha.2.1.symm ((endOff_ne_other s0 d0).2.1 s d))
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact absurd ha.2.1.symm ((endOff_ne_other s0 d0).2.2.1 s d))
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [newS, and_self, ↓reduceIte]
            exact
              { iW0 := rl.iW0, iT1 := rl.iT1, iWT1 := rl.iWT1, iR0 := rl.iR0, iH1 := rl.iH1,
                iWH1 := rl.iWH1, iW1 := rl.iW1, iT2 := rl.iT2, iWT2 := rl.iWT2, iR1 := rl.iR1
                atW0 := fun hs => by omega
                atT1 := fun hs => by omega
                atWT1 := rl.atWT1, atR0 := rl.atR0, atH1 := rl.atH1
                atWH1 := fun _ hs => by omega
                atW1 := fun _ hs => by omega
                atT2 := fun _ hs => by omega
                atWT2 := rl.atWT2, atR1 := rl.atR1
                slotOnly := fun i y k m hy ha => by
                  rcases rl.slotOnly i y k m hy ha with ⟨hs, _⟩ | h2 | ⟨_, hs, _⟩ | h4
                  · omega
                  · exact Or.inr (Or.inl h2)
                  · omega
                  · exact Or.inr (Or.inr (Or.inr h4))
                tailWriteOnly := fun i y k m hy ha hw => by
                  rcases rl.tailWriteOnly i y k m hy ha hw with ⟨hs, _⟩ | ⟨_, hs, _⟩ <;> omega
                headWriteOnly := rl.headWriteOnly }
          · simp only [newS, if_neg h]; exact rl
        out0Before := fun s d hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · exact inv.out0Before s d hlt i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (endOff_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm
        out1Before := fun s d ht hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · exact inv.out1Before s d ht hlt i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (endOff_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm
        occClean := by
          rw [hFin]
          exact occClean_append_nonOut inv.occClean
            (fun p k m ha => by
              rw [access_issued_iff] at ha; simp [Event.accesses, sysRlx] at ha
              exact Or.inl ⟨.relaxed, ha.2.2⟩)
            (fun s d k m =>
              ⟨fun ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (endOff_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm,
               fun _ ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (endOff_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm⟩) }
  · simp [senderCursor, hEq] at hCur
  · -- Stage 5: st slotAddr tok0 .plain -> Stage 6 (records `iW0 := c.history.length`)
    simp [senderCursor, hEq] at hCur
    rcases hCur with ⟨rfl, rfl, rfl⟩
    obtain ⟨hFin, rfl⟩ := fireGroup_singleton_store hFg
    let newS := fun s d => if s = s0 ∧ d = d0 then 6 else inv.sSt s d
    constructor
    refine
      { pendingEmpty := by rw [hFin]; exact inv.pendingEmpty
        sSt := newS, rSt := inv.rSt
        validS := fun s d => by
          dsimp [newS]; split_ifs with h
          · exact ⟨by omega, fun _ => Or.inl (by omega)⟩
          · exact inv.validS s d
        validR := inv.validR
        pcS := fun s d => by
          dsimp [newS]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp [senderCursor]
          · simp [h, Function.update_of_ne (fun heq => h (senderGroup_inj heq)), inv.pcS s d]
        pcR := fun s d => by
          simp [Function.update_of_ne (senderGroup_ne_recvGroup s0 d0 d s).symm, inv.pcR s d]
        pcOther := fun a hS hR => by
          simp [Function.update_of_ne (hS s0 d0), inv.pcOther a hS hR]
        ordStart := fun s d hr => by
          dsimp [newS]; split_ifs with h
          · omega
          · exact inv.ordStart s d hr
        ordEnd := fun s d hr => by
          dsimp [newS]; split_ifs with h
          · omega
          · exact inv.ordEnd s d hr
        ordTail1 := fun s d hr => by
          dsimp [newS]; split_ifs with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; have := inv.ordTail1 s0 d0 hr; omega
          · exact inv.ordTail1 s d hr
        ordHead1 := fun s d ht hs => by
          dsimp [newS] at hs; split_ifs at hs with h
          · omega
          · exact inv.ordHead1 s d ht hs
        ordTail2 := fun s d ht hr => by
          dsimp [newS]; split_ifs with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; have := inv.ordTail2 s0 d0 ht hr; omega
          · exact inv.ordTail2 s d ht hr
        memStart := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newS]
          rw [DistState.cell_putCell_ne _ ((slotAddr_ne_other s0 d0).1 s d).symm]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memStart s0 d0
          · simp only [if_neg h]; exact inv.memStart s d
        memEnd := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newS]
          rw [DistState.cell_putCell_ne _ ((slotAddr_ne_other s0 d0).2.1 s d).symm]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memEnd s0 d0
          · simp only [if_neg h]; exact inv.memEnd s d
        memTail := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newS]
          rw [DistState.cell_putCell_ne _ ((slotAddr_ne_other s0 d0).2.2.1 s d).symm]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memTail s0 d0
          · simp only [if_neg h]; exact inv.memTail s d
        memHead := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites]
          rw [DistState.cell_putCell_ne _ ((slotAddr_ne_other s0 d0).2.2.2.1 s d).symm]
          exact inv.memHead s d
        memSlot := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newS]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp [DistState.cell_putCell]
          · have hne : slotAddr s.val d.val ≠ slotAddr s0.val d0.val := fun heq => h (slotAddr_inj heq)
            simp [h, DistState.cell_putCell_ne _ hne, inv.memSlot s d]
        memOut0 := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites]
          rw [DistState.cell_putCell_ne _ ((slotAddr_ne_other s0 d0).2.2.2.2 d.val _).symm]
          exact inv.memOut0 s d
        memOut1 := fun s d ht => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites]
          rw [DistState.cell_putCell_ne _ ((slotAddr_ne_other s0 d0).2.2.2.2 d.val _).symm]
          exact inv.memOut1 s d ht
        routeLog := fun s d => by
          rw [hFin]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [newS, and_self, ↓reduceIte]
            have rl := inv.routeLog s0 d0
            have hRlt : inv.rSt s0 d0 < 10 := by
              by_contra hge; have := inv.ordTail1 s0 d0 (by omega); omega
            exact
              { iW0 := c.history.length, iT1 := rl.iT1, iWT1 := rl.iWT1, iR0 := rl.iR0, iH1 := rl.iH1,
                iWH1 := rl.iWH1, iW1 := rl.iW1, iT2 := rl.iT2, iWT2 := rl.iWT2, iR1 := rl.iR1
                atW0 := fun _ => ⟨by simp, getElem?_append_last _ _⟩
                atT1 := fun hs => by omega
                atWT1 := fun hr => by omega
                atR0 := fun hr => by omega
                atH1 := fun hr => by omega
                atWH1 := fun _ hs => by omega
                atW1 := fun _ hs => by omega
                atT2 := fun _ hs => by omega
                atWT2 := fun _ hr => by omega
                atR1 := fun _ hr => by omega
                slotOnly := fun i y k m hy ha => by
                  rw [getElem?_append_singleton] at hy
                  split_ifs at hy with hi heq
                  · rcases rl.slotOnly i y k m hy ha with ⟨hs, _⟩ | ⟨hr, _⟩ | ⟨_, hs, _⟩ | ⟨_, hr, _⟩ <;> omega
                  · exact Or.inl ⟨by omega, heq⟩
                tailWriteOnly := fun i y k m hy ha hw => by
                  rw [getElem?_append_singleton] at hy
                  split_ifs at hy with hi heq
                  · rcases rl.tailWriteOnly i y k m hy ha hw with ⟨hs, _⟩ | ⟨_, hs, _⟩ <;> omega
                  · cases hy; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                    exact absurd ha.2.1.symm ((slotAddr_ne_other s0 d0).2.2.1 s0 d0)
                headWriteOnly := fun i y k m hy ha hw => by
                  rw [getElem?_append_singleton] at hy
                  split_ifs at hy with hi heq
                  · rcases rl.headWriteOnly i y k m hy ha hw with ⟨hr, _⟩ | ⟨_, hr, _⟩ <;> omega
                  · cases hy; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                    exact absurd ha.2.1.symm ((slotAddr_ne_other s0 d0).2.2.2.1 s0 d0) }
          · simp only [newS, if_neg h]
            exact routeLog_append_other (inv.routeLog s d)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact h (slotAddr_inj ha.2.1))
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact absurd ha.2.1.symm ((slotAddr_ne_other s0 d0).2.2.1 s d))
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact absurd ha.2.1.symm ((slotAddr_ne_other s0 d0).2.2.2.1 s d))
        out0Before := fun s d hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · exact inv.out0Before s d hlt i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (slotAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm
        out1Before := fun s d ht hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · exact inv.out1Before s d ht hlt i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (slotAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm
        occClean := by
          rw [hFin]
          exact occClean_append_nonOut inv.occClean
            (fun p k m ha => by
              rw [access_issued_iff] at ha; simp [Event.accesses] at ha
              exact Or.inr ⟨s0, d0, ha.2.1⟩)
            (fun s d k m =>
              ⟨fun ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (slotAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm,
               fun _ ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (slotAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm⟩) }
  · simp [senderCursor, hEq] at hCur
  · -- Stage 7: st tailAddr 1 sysRel -> Stage 8 (if twoTokens) else Stage 14 (records `iT1`)
    simp [senderCursor, hEq] at hCur
    rcases hCur with ⟨rfl, rfl, rfl⟩
    obtain ⟨hFin, rfl⟩ := fireGroup_singleton_store hFg
    let st' := if (routeSpec s0 d0).twoTokens = Bool.true then 8 else 14
    let newS := fun s d => if s = s0 ∧ d = d0 then st' else inv.sSt s d
    constructor
    refine
      { pendingEmpty := by rw [hFin]; exact inv.pendingEmpty
        sSt := newS, rSt := inv.rSt
        validS := fun s d => by
          dsimp [newS, st']; by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]
            by_cases ht : (routeSpec s0 d0).twoTokens = Bool.true
            · simp only [ht, ↓reduceIte]; exact ⟨by omega, fun hf => by rw [ht] at hf; cases hf⟩
            · simp only [if_neg ht]; exact ⟨by omega, fun _ => Or.inr (Or.inl rfl)⟩
          · simp only [if_neg h]; exact inv.validS s d
        validR := inv.validR
        pcS := fun s d => by
          dsimp [newS, st']
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d
            by_cases ht : (routeSpec s0 d0).twoTokens = Bool.true <;> simp [senderCursor, ht]
          · simp [h, Function.update_of_ne (fun heq => h (senderGroup_inj heq)), inv.pcS s d]
        pcR := fun s d => by
          simp [Function.update_of_ne (senderGroup_ne_recvGroup s0 d0 d s).symm, inv.pcR s d]
        pcOther := fun a hS hR => by
          simp [Function.update_of_ne (hS s0 d0), inv.pcOther a hS hR]
        ordStart := fun s d hr => by
          dsimp [newS, st']; split_ifs <;> try omega
          exact inv.ordStart s d hr
        ordEnd := fun s d hr => by
          dsimp [newS, st']; split_ifs <;> try omega
          exact inv.ordEnd s d hr
        ordTail1 := fun s d hr => by
          dsimp [newS, st']; split_ifs <;> try omega
          exact inv.ordTail1 s d hr
        ordHead1 := fun s d ht hs => by
          dsimp [newS, st'] at hs; split_ifs at hs with h ht'
          · omega
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact absurd ht ht'
          · exact inv.ordHead1 s d ht hs
        ordTail2 := fun s d ht hr => by
          dsimp [newS, st']; split_ifs with h ht'
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; have := inv.ordTail2 s0 d0 ht hr; omega
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact absurd ht ht'
          · exact inv.ordTail2 s d ht hr
        memStart := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newS, st']
          rw [DistState.cell_putCell_ne _ ((tailAddr_ne_other s0 d0).1 s d).symm]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; by_cases ht : (routeSpec s0 d0).twoTokens = Bool.true <;> (simp only [ht, ↓reduceIte]; simpa [hEq] using inv.memStart s0 d0)
          · simp only [if_neg h]; exact inv.memStart s d
        memEnd := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newS, st']
          rw [DistState.cell_putCell_ne _ ((tailAddr_ne_other s0 d0).2.1 s d).symm]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; by_cases ht : (routeSpec s0 d0).twoTokens = Bool.true <;> (simp only [ht, ↓reduceIte]; simpa [hEq] using inv.memEnd s0 d0)
          · simp only [if_neg h]; exact inv.memEnd s d
        memTail := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newS, st']
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d
            by_cases ht : (routeSpec s0 d0).twoTokens = Bool.true <;> simp [DistState.cell_putCell, ht]
          · have hne : tailAddr s.val d.val ≠ tailAddr s0.val d0.val := fun heq => h (tailAddr_inj heq)
            simp [h, DistState.cell_putCell_ne _ hne, inv.memTail s d]
        memHead := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites]
          rw [DistState.cell_putCell_ne _ ((tailAddr_ne_other s0 d0).2.2.1 s d).symm]
          exact inv.memHead s d
        memSlot := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newS, st']
          rw [DistState.cell_putCell_ne _ ((tailAddr_ne_other s0 d0).2.2.2.1 s d).symm]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d
            have hm := inv.memSlot s0 d0
            rw [hEq] at hm
            by_cases ht : (routeSpec s0 d0).twoTokens = Bool.true <;> simpa [ht] using hm
          · simp [h, inv.memSlot s d]
        memOut0 := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites]
          rw [DistState.cell_putCell_ne _ ((tailAddr_ne_other s0 d0).2.2.2.2 d.val _).symm]
          exact inv.memOut0 s d
        memOut1 := fun s d ht => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites]
          rw [DistState.cell_putCell_ne _ ((tailAddr_ne_other s0 d0).2.2.2.2 d.val _).symm]
          exact inv.memOut1 s d ht
        routeLog := fun s d => by
          rw [hFin]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [newS, and_self, ↓reduceIte]
            have rl := inv.routeLog s0 d0
            have ⟨hW0Lt, hW0At⟩ := rl.atW0 (by omega)
            have hRlt : inv.rSt s0 d0 < 10 := by
              by_contra hge; have := inv.ordTail1 s0 d0 (by omega); omega
            exact
              { iW0 := rl.iW0, iT1 := c.history.length, iWT1 := rl.iWT1, iR0 := rl.iR0, iH1 := rl.iH1,
                iWH1 := rl.iWH1, iW1 := rl.iW1, iT2 := rl.iT2, iWT2 := rl.iWT2, iR1 := rl.iR1
                atW0 := fun _ => ⟨by simp; omega, by rw [getElem?_append_old hW0Lt]; exact hW0At⟩
                atT1 := fun _ => ⟨by simp, hW0Lt, getElem?_append_last _ _⟩
                atWT1 := fun hr => by omega
                atR0 := fun hr => by omega
                atH1 := fun hr => by omega
                atWH1 := fun ht hs => by dsimp [st'] at hs; rw [ht] at hs; simp at hs
                atW1 := fun ht hs => by dsimp [st'] at hs; rw [ht] at hs; simp at hs
                atT2 := fun ht hs => by dsimp [st'] at hs; rw [ht] at hs; simp at hs
                atWT2 := fun _ hr => by omega
                atR1 := fun _ hr => by omega
                slotOnly := fun i y k m hy ha => by
                  rw [getElem?_append_singleton] at hy
                  split_ifs at hy with hi heq
                  · rcases rl.slotOnly i y k m hy ha with ⟨_, rfl⟩ | ⟨hr, _⟩ | ⟨_, hs, _⟩ | ⟨_, hr, _⟩
                    · exact Or.inl ⟨by dsimp [st']; split_ifs <;> omega, rfl⟩
                    · omega
                    · omega
                    · omega
                  · cases hy; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                    exact absurd ha.2.1.symm ((tailAddr_ne_other s0 d0).2.2.2.1 s0 d0)
                tailWriteOnly := fun i y k m hy ha hw => by
                  rw [getElem?_append_singleton] at hy
                  split_ifs at hy with hi heq
                  · rcases rl.tailWriteOnly i y k m hy ha hw with ⟨hs, _⟩ | ⟨_, hs, _⟩ <;> omega
                  · exact Or.inl ⟨by dsimp [st']; split_ifs <;> omega, heq⟩
                headWriteOnly := fun i y k m hy ha hw => by
                  rw [getElem?_append_singleton] at hy
                  split_ifs at hy with hi heq
                  · rcases rl.headWriteOnly i y k m hy ha hw with ⟨hr, _⟩ | ⟨_, hr, _⟩ <;> omega
                  · cases hy; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                    exact absurd ha.2.1.symm ((tailAddr_ne_other s0 d0).2.2.1 s0 d0) }
          · simp only [newS, if_neg h]
            exact routeLog_append_other (inv.routeLog s d)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (tailAddr_ne_other s0 d0).2.2.2.1 s d ha.2.1.symm)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact absurd (tailAddr_inj ha.2.1) h)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact absurd ha.2.1.symm ((tailAddr_ne_other s0 d0).2.2.1 s d))
        out0Before := fun s d hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · exact inv.out0Before s d hlt i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (tailAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm
        out1Before := fun s d ht hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · exact inv.out1Before s d ht hlt i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (tailAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm
        occClean := by
          rw [hFin]
          exact occClean_append_nonOut inv.occClean
            (fun p k m ha => by
              rw [access_issued_iff] at ha; simp [Event.accesses, sysRel] at ha
              exact Or.inl ⟨.release, ha.2.2⟩)
            (fun s d k m =>
              ⟨fun ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (tailAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm,
               fun _ ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (tailAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm⟩) }
  · simp [senderCursor, hEq] at hCur
  · -- Stage 9: waitGe headAddr 1 -> Stage 10 (only twoTokens; forces `16 ≤ rSt`, records `iWH1`)
    simp [senderCursor, hEq] at hCur
    rcases hCur with ⟨rfl, rfl, rfl⟩
    have ht0 : (routeSpec s0 d0).twoTokens = Bool.true := by
      cases h : (routeSpec s0 d0).twoTokens
      · have := h1 h; omega
      · rfl
    obtain ⟨old, hRead, hGe, hFin, rfl⟩ := fireGroup_singleton_wait hFg
    have hHead := inv.memHead s0 d0
    have hR16 : 16 ≤ inv.rSt s0 d0 := by
      by_contra hlt
      have hlt' : ¬ (24 ≤ inv.rSt s0 d0) := by omega
      simp [hHead, hlt, hlt'] at hRead
      subst hRead
      simp [Cmp.holds] at hGe
    let newS := fun s d => if s = s0 ∧ d = d0 then 10 else inv.sSt s d
    constructor
    refine
      { pendingEmpty := by rw [hFin]; exact inv.pendingEmpty
        sSt := newS, rSt := inv.rSt
        validS := fun s d => by
          dsimp [newS]; split_ifs with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact ⟨by omega, fun hf => by rw [ht0] at hf; cases hf⟩
          · exact inv.validS s d
        validR := inv.validR
        pcS := fun s d => by
          dsimp [newS]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp [senderCursor]
          · simp [h, Function.update_of_ne (fun heq => h (senderGroup_inj heq)), inv.pcS s d]
        pcR := fun s d => by
          simp [Function.update_of_ne (senderGroup_ne_recvGroup s0 d0 d s).symm, inv.pcR s d]
        pcOther := fun a hS hR => by
          simp [Function.update_of_ne (hS s0 d0), inv.pcOther a hS hR]
        ordStart := fun s d hr => by
          dsimp [newS]; split_ifs <;> try omega
          exact inv.ordStart s d hr
        ordEnd := fun s d hr => by
          dsimp [newS]; split_ifs <;> try omega
          exact inv.ordEnd s d hr
        ordTail1 := fun s d hr => by
          dsimp [newS]; split_ifs <;> try omega
          exact inv.ordTail1 s d hr
        ordHead1 := fun s d ht hs => by
          dsimp [newS] at hs; split_ifs at hs with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact hR16
          · exact inv.ordHead1 s d ht hs
        ordTail2 := fun s d ht hr => by
          dsimp [newS]; split_ifs with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; have := inv.ordTail2 s0 d0 ht hr; omega
          · exact inv.ordTail2 s d ht hr
        memStart := fun s d => by
          rw [hFin]; dsimp [newS]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memStart s0 d0
          · simp only [if_neg h]; exact inv.memStart s d
        memEnd := fun s d => by
          rw [hFin]; dsimp [newS]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memEnd s0 d0
          · simp only [if_neg h]; exact inv.memEnd s d
        memTail := fun s d => by
          rw [hFin]; dsimp [newS]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memTail s0 d0
          · simp only [if_neg h]; exact inv.memTail s d
        memHead := fun s d => by rw [hFin]; exact inv.memHead s d
        memSlot := fun s d => by
          rw [hFin]; dsimp [newS]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memSlot s0 d0
          · simp only [if_neg h]; exact inv.memSlot s d
        memOut0 := fun s d => by rw [hFin]; exact inv.memOut0 s d
        memOut1 := fun s d ht => by rw [hFin]; exact inv.memOut1 s d ht
        routeLog := fun s d => by
          rw [hFin]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [newS, and_self, ↓reduceIte]
            have rl := inv.routeLog s0 d0
            have ⟨hW0Lt, hW0At⟩ := rl.atW0 (by omega)
            have ⟨hT1Lt, hT1Ord, hT1At⟩ := rl.atT1 (by omega)
            have ⟨hWT1Lt, hWT1Ord, hWT1At⟩ := rl.atWT1 (by omega)
            have ⟨hR0Lt, hR0Ord, hR0At⟩ := rl.atR0 (by omega)
            have ⟨hH1Lt, hH1Ord, hH1At⟩ := rl.atH1 hR16
            have hRlt18 : inv.rSt s0 d0 < 18 := by
              by_contra hge; have := inv.ordTail2 s0 d0 ht0 (by omega); omega
            exact
              { iW0 := rl.iW0, iT1 := rl.iT1, iWT1 := rl.iWT1, iR0 := rl.iR0, iH1 := rl.iH1,
                iWH1 := c.history.length, iW1 := rl.iW1, iT2 := rl.iT2, iWT2 := rl.iWT2, iR1 := rl.iR1
                atW0 := fun _ => ⟨by simp; omega, by rw [getElem?_append_old hW0Lt]; exact hW0At⟩
                atT1 := fun _ => ⟨by simp; omega, hT1Ord, by rw [getElem?_append_old hT1Lt]; exact hT1At⟩
                atWT1 := fun _ => ⟨by simp; omega, hWT1Ord, by rw [getElem?_append_old hWT1Lt]; exact hWT1At⟩
                atR0 := fun _ => ⟨by simp; omega, hR0Ord, by rw [getElem?_append_old hR0Lt]; exact hR0At⟩
                atH1 := fun _ => ⟨by simp; omega, hH1Ord, by rw [getElem?_append_old hH1Lt]; exact hH1At⟩
                atWH1 := fun _ _ => ⟨by simp, hH1Lt, getElem?_append_last _ _⟩
                atW1 := fun _ hs => by omega
                atT2 := fun _ hs => by omega
                atWT2 := fun _ hr => by omega
                atR1 := fun _ hr => by omega
                slotOnly := fun i y k m hy ha => by
                  rw [getElem?_append_singleton] at hy
                  split_ifs at hy with hi heq
                  · rcases rl.slotOnly i y k m hy ha with ⟨_, rfl⟩ | h2 | ⟨_, hs, _⟩ | ⟨_, hr, _⟩
                    · exact Or.inl ⟨by omega, rfl⟩
                    · exact Or.inr (Or.inl h2)
                    · omega
                    · omega
                  · cases hy; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                    exact absurd ha.2.1.symm ((headAddr_ne_other s0 d0).2.2.2.1 s0 d0)
                tailWriteOnly := fun i y k m hy ha hw => by
                  rw [getElem?_append_singleton] at hy
                  split_ifs at hy with hi heq
                  · rcases rl.tailWriteOnly i y k m hy ha hw with ⟨_, rfl⟩ | ⟨_, hs, _⟩
                    · exact Or.inl ⟨by omega, rfl⟩
                    · omega
                  · cases hy; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                    rcases ha with ⟨rfl, _⟩; cases hw
                headWriteOnly := fun i y k m hy ha hw => by
                  rw [getElem?_append_singleton] at hy
                  split_ifs at hy with hi heq
                  · exact rl.headWriteOnly i y k m hy ha hw
                  · cases hy; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                    rcases ha with ⟨rfl, _⟩; cases hw }
          · simp only [newS, if_neg h]
            exact routeLog_append_other (inv.routeLog s d)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (headAddr_ne_other s0 d0).2.2.2.1 s d ha.2.1.symm)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                rcases ha with ⟨rfl, _⟩; rfl)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                rcases ha with ⟨rfl, _⟩; rfl)
        out0Before := fun s d hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · exact inv.out0Before s d hlt i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (headAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm
        out1Before := fun s d ht hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · exact inv.out1Before s d ht hlt i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (headAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm
        occClean := by
          rw [hFin]
          exact occClean_append_nonOut inv.occClean
            (fun p k m ha => by
              rw [access_issued_iff] at ha; simp [Event.accesses, sysAcq] at ha
              exact Or.inl ⟨.acquire, ha.2.2⟩)
            (fun s d k m =>
              ⟨fun ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (headAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm,
               fun _ ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (headAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm⟩) }
  · simp [senderCursor, hEq] at hCur
  · -- Stage 11: st slotAddr tok1 .plain -> Stage 12 (only twoTokens; records `iW1`)
    simp [senderCursor, hEq] at hCur
    rcases hCur with ⟨rfl, rfl, rfl⟩
    have ht0 : (routeSpec s0 d0).twoTokens = Bool.true := by
      cases h : (routeSpec s0 d0).twoTokens
      · have := h1 h; omega
      · rfl
    obtain ⟨hFin, rfl⟩ := fireGroup_singleton_store hFg
    let newS := fun s d => if s = s0 ∧ d = d0 then 12 else inv.sSt s d
    constructor
    refine
      { pendingEmpty := by rw [hFin]; exact inv.pendingEmpty
        sSt := newS, rSt := inv.rSt
        validS := fun s d => by
          dsimp [newS]; split_ifs with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact ⟨by omega, fun hf => by rw [ht0] at hf; cases hf⟩
          · exact inv.validS s d
        validR := inv.validR
        pcS := fun s d => by
          dsimp [newS]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp [senderCursor]
          · simp [h, Function.update_of_ne (fun heq => h (senderGroup_inj heq)), inv.pcS s d]
        pcR := fun s d => by
          simp [Function.update_of_ne (senderGroup_ne_recvGroup s0 d0 d s).symm, inv.pcR s d]
        pcOther := fun a hS hR => by
          simp [Function.update_of_ne (hS s0 d0), inv.pcOther a hS hR]
        ordStart := fun s d hr => by
          dsimp [newS]; split_ifs <;> try omega
          exact inv.ordStart s d hr
        ordEnd := fun s d hr => by
          dsimp [newS]; split_ifs <;> try omega
          exact inv.ordEnd s d hr
        ordTail1 := fun s d hr => by
          dsimp [newS]; split_ifs <;> try omega
          exact inv.ordTail1 s d hr
        ordHead1 := fun s d ht hs => by
          dsimp [newS] at hs; split_ifs at hs with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact inv.ordHead1 s0 d0 ht0 (by omega)
          · exact inv.ordHead1 s d ht hs
        ordTail2 := fun s d ht hr => by
          dsimp [newS]; split_ifs with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; have := inv.ordTail2 s0 d0 ht hr; omega
          · exact inv.ordTail2 s d ht hr
        memStart := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newS]
          rw [DistState.cell_putCell_ne _ ((slotAddr_ne_other s0 d0).1 s d).symm]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memStart s0 d0
          · simp only [if_neg h]; exact inv.memStart s d
        memEnd := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newS]
          rw [DistState.cell_putCell_ne _ ((slotAddr_ne_other s0 d0).2.1 s d).symm]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memEnd s0 d0
          · simp only [if_neg h]; exact inv.memEnd s d
        memTail := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newS]
          rw [DistState.cell_putCell_ne _ ((slotAddr_ne_other s0 d0).2.2.1 s d).symm]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memTail s0 d0
          · simp only [if_neg h]; exact inv.memTail s d
        memHead := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites]
          rw [DistState.cell_putCell_ne _ ((slotAddr_ne_other s0 d0).2.2.2.1 s d).symm]
          exact inv.memHead s d
        memSlot := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newS]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp [DistState.cell_putCell, ht0]
          · have hne : slotAddr s.val d.val ≠ slotAddr s0.val d0.val := fun heq => h (slotAddr_inj heq)
            simp [h, DistState.cell_putCell_ne _ hne, inv.memSlot s d]
        memOut0 := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites]
          rw [DistState.cell_putCell_ne _ ((slotAddr_ne_other s0 d0).2.2.2.2 d.val _).symm]
          exact inv.memOut0 s d
        memOut1 := fun s d ht => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites]
          rw [DistState.cell_putCell_ne _ ((slotAddr_ne_other s0 d0).2.2.2.2 d.val _).symm]
          exact inv.memOut1 s d ht
        routeLog := fun s d => by
          rw [hFin]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [newS, and_self, ↓reduceIte]
            have rl := inv.routeLog s0 d0
            have hR16 := inv.ordHead1 s0 d0 ht0 (by omega)
            have hRlt18 : inv.rSt s0 d0 < 18 := by
              by_contra hge; have := inv.ordTail2 s0 d0 ht0 (by omega); omega
            have ⟨hW0Lt, hW0At⟩ := rl.atW0 (by omega)
            have ⟨hT1Lt, hT1Ord, hT1At⟩ := rl.atT1 (by omega)
            have ⟨hWT1Lt, hWT1Ord, hWT1At⟩ := rl.atWT1 (by omega)
            have ⟨hR0Lt, hR0Ord, hR0At⟩ := rl.atR0 (by omega)
            have ⟨hH1Lt, hH1Ord, hH1At⟩ := rl.atH1 hR16
            have ⟨hWH1Lt, hWH1Ord, hWH1At⟩ := rl.atWH1 ht0 (by omega)
            exact
              { iW0 := rl.iW0, iT1 := rl.iT1, iWT1 := rl.iWT1, iR0 := rl.iR0, iH1 := rl.iH1,
                iWH1 := rl.iWH1, iW1 := c.history.length, iT2 := rl.iT2, iWT2 := rl.iWT2, iR1 := rl.iR1
                atW0 := fun _ => ⟨by simp; omega, by rw [getElem?_append_old hW0Lt]; exact hW0At⟩
                atT1 := fun _ => ⟨by simp; omega, hT1Ord, by rw [getElem?_append_old hT1Lt]; exact hT1At⟩
                atWT1 := fun _ => ⟨by simp; omega, hWT1Ord, by rw [getElem?_append_old hWT1Lt]; exact hWT1At⟩
                atR0 := fun _ => ⟨by simp; omega, hR0Ord, by rw [getElem?_append_old hR0Lt]; exact hR0At⟩
                atH1 := fun _ => ⟨by simp; omega, hH1Ord, by rw [getElem?_append_old hH1Lt]; exact hH1At⟩
                atWH1 := fun _ _ => ⟨by simp; omega, hWH1Ord, by rw [getElem?_append_old hWH1Lt]; exact hWH1At⟩
                atW1 := fun _ _ => ⟨by simp, hWH1Lt, getElem?_append_last _ _⟩
                atT2 := fun _ hs => by omega
                atWT2 := fun _ hr => by omega
                atR1 := fun _ hr => by omega
                slotOnly := fun i y k m hy ha => by
                  rw [getElem?_append_singleton] at hy
                  split_ifs at hy with hi heq
                  · rcases rl.slotOnly i y k m hy ha with ⟨_, rfl⟩ | h2 | ⟨_, hs, _⟩ | ⟨_, hr, _⟩
                    · exact Or.inl ⟨by omega, rfl⟩
                    · exact Or.inr (Or.inl h2)
                    · omega
                    · omega
                  · exact Or.inr (Or.inr (Or.inl ⟨ht0, by omega, heq⟩))
                tailWriteOnly := fun i y k m hy ha hw => by
                  rw [getElem?_append_singleton] at hy
                  split_ifs at hy with hi heq
                  · rcases rl.tailWriteOnly i y k m hy ha hw with ⟨_, rfl⟩ | ⟨_, hs, _⟩
                    · exact Or.inl ⟨by omega, rfl⟩
                    · omega
                  · cases hy; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                    exact absurd ha.2.1.symm ((slotAddr_ne_other s0 d0).2.2.1 s0 d0)
                headWriteOnly := fun i y k m hy ha hw => by
                  rw [getElem?_append_singleton] at hy
                  split_ifs at hy with hi heq
                  · exact rl.headWriteOnly i y k m hy ha hw
                  · cases hy; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                    exact absurd ha.2.1.symm ((slotAddr_ne_other s0 d0).2.2.2.1 s0 d0) }
          · simp only [newS, if_neg h]
            exact routeLog_append_other (inv.routeLog s d)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact h (slotAddr_inj ha.2.1))
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact absurd ha.2.1.symm ((slotAddr_ne_other s0 d0).2.2.1 s d))
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact absurd ha.2.1.symm ((slotAddr_ne_other s0 d0).2.2.2.1 s d))
        out0Before := fun s d hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · exact inv.out0Before s d hlt i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (slotAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm
        out1Before := fun s d ht hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · exact inv.out1Before s d ht hlt i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (slotAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm
        occClean := by
          rw [hFin]
          exact occClean_append_nonOut inv.occClean
            (fun p k m ha => by
              rw [access_issued_iff] at ha; simp [Event.accesses] at ha
              exact Or.inr ⟨s0, d0, ha.2.1⟩)
            (fun s d k m =>
              ⟨fun ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (slotAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm,
               fun _ ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (slotAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm⟩) }
  · simp [senderCursor, hEq] at hCur
  · -- Stage 13: st tailAddr 2 sysRel -> Stage 14 (only twoTokens; records `iT2`)
    simp [senderCursor, hEq] at hCur
    rcases hCur with ⟨rfl, rfl, rfl⟩
    have ht0 : (routeSpec s0 d0).twoTokens = Bool.true := by
      cases h : (routeSpec s0 d0).twoTokens
      · have := h1 h; omega
      · rfl
    obtain ⟨hFin, rfl⟩ := fireGroup_singleton_store hFg
    let newS := fun s d => if s = s0 ∧ d = d0 then 14 else inv.sSt s d
    constructor
    refine
      { pendingEmpty := by rw [hFin]; exact inv.pendingEmpty
        sSt := newS, rSt := inv.rSt
        validS := fun s d => by
          dsimp [newS]; split_ifs with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact ⟨by omega, fun hf => by rw [ht0] at hf; cases hf⟩
          · exact inv.validS s d
        validR := inv.validR
        pcS := fun s d => by
          dsimp [newS]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp [senderCursor]
          · simp [h, Function.update_of_ne (fun heq => h (senderGroup_inj heq)), inv.pcS s d]
        pcR := fun s d => by
          simp [Function.update_of_ne (senderGroup_ne_recvGroup s0 d0 d s).symm, inv.pcR s d]
        pcOther := fun a hS hR => by
          simp [Function.update_of_ne (hS s0 d0), inv.pcOther a hS hR]
        ordStart := fun s d hr => by
          dsimp [newS]; split_ifs <;> try omega
          exact inv.ordStart s d hr
        ordEnd := fun s d hr => by
          dsimp [newS]; split_ifs <;> try omega
          exact inv.ordEnd s d hr
        ordTail1 := fun s d hr => by
          dsimp [newS]; split_ifs <;> try omega
          exact inv.ordTail1 s d hr
        ordHead1 := fun s d ht hs => by
          dsimp [newS] at hs; split_ifs at hs with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact inv.ordHead1 s0 d0 ht0 (by omega)
          · exact inv.ordHead1 s d ht hs
        ordTail2 := fun s d ht hr => by
          dsimp [newS]; split_ifs <;> try omega
          exact inv.ordTail2 s d ht hr
        memStart := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newS]
          rw [DistState.cell_putCell_ne _ ((tailAddr_ne_other s0 d0).1 s d).symm]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memStart s0 d0
          · simp only [if_neg h]; exact inv.memStart s d
        memEnd := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newS]
          rw [DistState.cell_putCell_ne _ ((tailAddr_ne_other s0 d0).2.1 s d).symm]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memEnd s0 d0
          · simp only [if_neg h]; exact inv.memEnd s d
        memTail := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newS]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp [DistState.cell_putCell, ht0]
          · have hne : tailAddr s.val d.val ≠ tailAddr s0.val d0.val := fun heq => h (tailAddr_inj heq)
            simp [h, DistState.cell_putCell_ne _ hne, inv.memTail s d]
        memHead := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites]
          rw [DistState.cell_putCell_ne _ ((tailAddr_ne_other s0 d0).2.2.1 s d).symm]
          exact inv.memHead s d
        memSlot := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newS]
          rw [DistState.cell_putCell_ne _ ((tailAddr_ne_other s0 d0).2.2.2.1 s d).symm]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq, ht0] using inv.memSlot s0 d0
          · simp only [if_neg h]; exact inv.memSlot s d
        memOut0 := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites]
          rw [DistState.cell_putCell_ne _ ((tailAddr_ne_other s0 d0).2.2.2.2 d.val _).symm]
          exact inv.memOut0 s d
        memOut1 := fun s d ht => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites]
          rw [DistState.cell_putCell_ne _ ((tailAddr_ne_other s0 d0).2.2.2.2 d.val _).symm]
          exact inv.memOut1 s d ht
        routeLog := fun s d => by
          rw [hFin]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [newS, and_self, ↓reduceIte]
            have rl := inv.routeLog s0 d0
            have hR16 := inv.ordHead1 s0 d0 ht0 (by omega)
            have hRlt18 : inv.rSt s0 d0 < 18 := by
              by_contra hge; have := inv.ordTail2 s0 d0 ht0 (by omega); omega
            have ⟨hW0Lt, hW0At⟩ := rl.atW0 (by omega)
            have ⟨hT1Lt, hT1Ord, hT1At⟩ := rl.atT1 (by omega)
            have ⟨hWT1Lt, hWT1Ord, hWT1At⟩ := rl.atWT1 (by omega)
            have ⟨hR0Lt, hR0Ord, hR0At⟩ := rl.atR0 (by omega)
            have ⟨hH1Lt, hH1Ord, hH1At⟩ := rl.atH1 hR16
            have ⟨hWH1Lt, hWH1Ord, hWH1At⟩ := rl.atWH1 ht0 (by omega)
            have ⟨hW1Lt, hW1Ord, hW1At⟩ := rl.atW1 ht0 (by omega)
            exact
              { iW0 := rl.iW0, iT1 := rl.iT1, iWT1 := rl.iWT1, iR0 := rl.iR0, iH1 := rl.iH1,
                iWH1 := rl.iWH1, iW1 := rl.iW1, iT2 := c.history.length, iWT2 := rl.iWT2, iR1 := rl.iR1
                atW0 := fun _ => ⟨by simp; omega, by rw [getElem?_append_old hW0Lt]; exact hW0At⟩
                atT1 := fun _ => ⟨by simp; omega, hT1Ord, by rw [getElem?_append_old hT1Lt]; exact hT1At⟩
                atWT1 := fun _ => ⟨by simp; omega, hWT1Ord, by rw [getElem?_append_old hWT1Lt]; exact hWT1At⟩
                atR0 := fun _ => ⟨by simp; omega, hR0Ord, by rw [getElem?_append_old hR0Lt]; exact hR0At⟩
                atH1 := fun _ => ⟨by simp; omega, hH1Ord, by rw [getElem?_append_old hH1Lt]; exact hH1At⟩
                atWH1 := fun _ _ => ⟨by simp; omega, hWH1Ord, by rw [getElem?_append_old hWH1Lt]; exact hWH1At⟩
                atW1 := fun _ _ => ⟨by simp; omega, hW1Ord, by rw [getElem?_append_old hW1Lt]; exact hW1At⟩
                atT2 := fun _ _ => ⟨by simp, hW1Lt, getElem?_append_last _ _⟩
                atWT2 := fun _ hr => by omega
                atR1 := fun _ hr => by omega
                slotOnly := fun i y k m hy ha => by
                  rw [getElem?_append_singleton] at hy
                  split_ifs at hy with hi heq
                  · rcases rl.slotOnly i y k m hy ha with ⟨_, rfl⟩ | h2 | ⟨ht, _, rfl⟩ | ⟨_, hr, _⟩
                    · exact Or.inl ⟨by omega, rfl⟩
                    · exact Or.inr (Or.inl h2)
                    · exact Or.inr (Or.inr (Or.inl ⟨ht, by omega, rfl⟩))
                    · omega
                  · cases hy; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                    exact absurd ha.2.1.symm ((tailAddr_ne_other s0 d0).2.2.2.1 s0 d0)
                tailWriteOnly := fun i y k m hy ha hw => by
                  rw [getElem?_append_singleton] at hy
                  split_ifs at hy with hi heq
                  · rcases rl.tailWriteOnly i y k m hy ha hw with ⟨_, rfl⟩ | ⟨_, hs, _⟩
                    · exact Or.inl ⟨by omega, rfl⟩
                    · omega
                  · exact Or.inr ⟨ht0, by omega, heq⟩
                headWriteOnly := fun i y k m hy ha hw => by
                  rw [getElem?_append_singleton] at hy
                  split_ifs at hy with hi heq
                  · rcases rl.headWriteOnly i y k m hy ha hw with h1 | ⟨_, hr, _⟩
                    · exact Or.inl h1
                    · omega
                  · cases hy; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                    exact absurd ha.2.1.symm ((tailAddr_ne_other s0 d0).2.2.1 s0 d0) }
          · simp only [newS, if_neg h]
            exact routeLog_append_other (inv.routeLog s d)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (tailAddr_ne_other s0 d0).2.2.2.1 s d ha.2.1.symm)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact absurd (tailAddr_inj ha.2.1) h)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact absurd ha.2.1.symm ((tailAddr_ne_other s0 d0).2.2.1 s d))
        out0Before := fun s d hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · exact inv.out0Before s d hlt i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (tailAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm
        out1Before := fun s d ht hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · exact inv.out1Before s d ht hlt i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (tailAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm
        occClean := by
          rw [hFin]
          exact occClean_append_nonOut inv.occClean
            (fun p k m ha => by
              rw [access_issued_iff] at ha; simp [Event.accesses, sysRel] at ha
              exact Or.inl ⟨.release, ha.2.2⟩)
            (fun s d k m =>
              ⟨fun ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (tailAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm,
               fun _ ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (tailAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm⟩) }
  · simp [senderCursor, hEq] at hCur
  · simp [senderCursor, hEq] at hCur

private theorem dispatchInv_fire_recv {c : Config DispatchPC} (inv : DispatchInv c)
    (d0 s0 : Fin 2) (h : Emission) (t : List Emission) (k : List (Option MemCell) → DispatchPC)
    (final : Machine) (vals : List (Option MemCell))
    (hAt : c.pc (recvGroup d0 s0) = some (.waiting h t k))
    (hFg : FireGroup (twoRankDispatchLaunch repairedVariant) (recvGroup d0 s0) c.toMachine (h :: t) final vals) :
    Nonempty (DispatchInv { final with pc := Function.update c.pc (recvGroup d0 s0) (some (.ready (k vals))) }) := by
  have hCur := inv.pcR s0 d0
  rw [hAt] at hCur
  have hVal := inv.validR s0 d0
  have hle := hVal.1
  have h1 := hVal.2
  rcases hEq : inv.rSt s0 d0 with _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _
  · simp [recvCursor, hEq] at hCur
  · -- Stage 1: waitNeZero startOff -> Stage 2 (forces `2 ≤ sSt`)
    simp [recvCursor, hEq] at hCur
    rcases hCur with ⟨rfl, rfl, rfl⟩
    obtain ⟨old, hRead, hNe, hFin, rfl⟩ := fireGroup_singleton_wait hFg
    have hS2 : 2 ≤ inv.sSt s0 d0 := by
      by_contra hlt
      have hm := inv.memStart s0 d0
      simp [hm, hlt] at hRead
      subst hRead
      simp [Cmp.holds] at hNe
    let newR := fun s d => if s = s0 ∧ d = d0 then 2 else inv.rSt s d
    constructor
    refine
      { pendingEmpty := by rw [hFin]; exact inv.pendingEmpty
        sSt := inv.sSt, rSt := newR
        validS := inv.validS
        validR := fun s d => by
          dsimp [newR]; split_ifs with h
          · exact ⟨by omega, fun _ => Or.inl (by omega)⟩
          · exact inv.validR s d
        pcS := fun s d => by
          simp [Function.update_of_ne (senderGroup_ne_recvGroup s d d0 s0), inv.pcS s d]
        pcR := fun s d => by
          dsimp [newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp [recvCursor]
          · have hne : recvGroup d s ≠ recvGroup d0 s0 := fun heq => let ⟨hd, hs⟩ := recvGroup_inj heq; h ⟨hs, hd⟩
            simp [h, Function.update_of_ne hne, inv.pcR s d]
        pcOther := fun a hS hR => by
          simp [Function.update_of_ne (hR d0 s0), inv.pcOther a hS hR]
        ordStart := fun s d hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact hS2
          · exact inv.ordStart s d hr
        ordEnd := fun s d hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · omega
          · exact inv.ordEnd s d hr
        ordTail1 := fun s d hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · omega
          · exact inv.ordTail1 s d hr
        ordHead1 := fun s d ht hs => by
          dsimp [newR]; split_ifs with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; have := inv.ordHead1 s0 d0 ht hs; omega
          · exact inv.ordHead1 s d ht hs
        ordTail2 := fun s d ht hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · omega
          · exact inv.ordTail2 s d ht hr
        memStart := fun s d => by rw [hFin]; exact inv.memStart s d
        memEnd := fun s d => by rw [hFin]; exact inv.memEnd s d
        memTail := fun s d => by rw [hFin]; exact inv.memTail s d
        memHead := fun s d => by
          rw [hFin]; dsimp [newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memHead s0 d0
          · simp only [if_neg h]; exact inv.memHead s d
        memSlot := fun s d => by rw [hFin]; exact inv.memSlot s d
        memOut0 := fun s d => by
          rw [hFin]; dsimp [newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memOut0 s0 d0
          · simp only [if_neg h]; exact inv.memOut0 s d
        memOut1 := fun s d ht => by
          rw [hFin]; dsimp [newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memOut1 s0 d0 ht
          · simp only [if_neg h]; exact inv.memOut1 s d ht
        routeLog := fun s d => by
          have rl : RouteLog s d final.history (inv.sSt s d) (inv.rSt s d) := by
            rw [hFin]; dsimp only
            exact routeLog_append_other (inv.routeLog s d)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (startOff_ne_other s0 d0).2.2.2.1 s d ha.2.1.symm)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha; rcases ha with ⟨rfl, _⟩; rfl)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha; rcases ha with ⟨rfl, _⟩; rfl)
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [newR, and_self, ↓reduceIte]
            exact
              { iW0 := rl.iW0, iT1 := rl.iT1, iWT1 := rl.iWT1, iR0 := rl.iR0, iH1 := rl.iH1,
                iWH1 := rl.iWH1, iW1 := rl.iW1, iT2 := rl.iT2, iWT2 := rl.iWT2, iR1 := rl.iR1
                atW0 := rl.atW0, atT1 := rl.atT1
                atWT1 := fun hr => by omega
                atR0 := fun hr => by omega
                atH1 := fun hr => by omega
                atWH1 := rl.atWH1, atW1 := rl.atW1, atT2 := rl.atT2
                atWT2 := fun _ hr => by omega
                atR1 := fun _ hr => by omega
                slotOnly := fun i y k m hy ha => by
                  rcases rl.slotOnly i y k m hy ha with h1 | ⟨hr, _⟩ | h3 | ⟨_, hr, _⟩
                  · exact Or.inl h1
                  · omega
                  · exact Or.inr (Or.inr (Or.inl h3))
                  · omega
                tailWriteOnly := rl.tailWriteOnly
                headWriteOnly := fun i y k m hy ha hw => by
                  rcases rl.headWriteOnly i y k m hy ha hw with ⟨hr, _⟩ | ⟨_, hr, _⟩ <;> omega }
          · simp only [newR, if_neg h]; exact rl
        out0Before := fun s d hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · have hlt' : inv.rSt s d < 14 := by dsimp [newR] at hlt; by_cases h : s = s0 ∧ d = d0; exact (by rcases h with ⟨_, _⟩; subst s; subst d; simp only [and_self, ↓reduceIte] at hlt; omega); exact (by simp only [if_neg h] at hlt; exact hlt)
            exact inv.out0Before s d hlt' i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (startOff_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm
        out1Before := fun s d ht hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · have hlt' : inv.rSt s d < 22 := by dsimp [newR] at hlt; by_cases h : s = s0 ∧ d = d0; exact (by rcases h with ⟨_, _⟩; subst s; subst d; simp only [and_self, ↓reduceIte] at hlt; omega); exact (by simp only [if_neg h] at hlt; exact hlt)
            exact inv.out1Before s d ht hlt' i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (startOff_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm
        occClean := by
          rw [hFin]
          exact occClean_append_nonOut inv.occClean
            (fun p k m ha => by
              rw [access_issued_iff] at ha; simp [Event.accesses, sysAcq] at ha
              exact Or.inl ⟨.acquire, ha.2.2⟩)
            (fun s d k m =>
              ⟨fun ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (startOff_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm,
               fun _ ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (startOff_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm⟩) }
  · simp [recvCursor, hEq] at hCur
  · -- Stage 3: ld startOff sysRlx -> Stage 4 (reads `encodeOffset startVal`, decodes to `startVal`)
    simp [recvCursor, hEq] at hCur
    rcases hCur with ⟨rfl, rfl, rfl⟩
    obtain ⟨hFin, rfl⟩ := fireGroup_singleton_load hFg
    have hS2 : 2 ≤ inv.sSt s0 d0 := inv.ordStart s0 d0 (by omega)
    have hValStart : decodeOffset (readNatD (some (c.mem.cell (startOff s0.val d0.val)))) =
        (routeSpec s0 d0).startVal := by
      rw [inv.memStart s0 d0, if_pos hS2]
      simp [readNatD, decodeOffset, encodeOffset]
    let newR := fun s d => if s = s0 ∧ d = d0 then 4 else inv.rSt s d
    constructor
    refine
      { pendingEmpty := by rw [hFin]; exact inv.pendingEmpty
        sSt := inv.sSt, rSt := newR
        validS := inv.validS
        validR := fun s d => by
          dsimp [newR]; split_ifs with h
          · exact ⟨by omega, fun _ => Or.inl (by omega)⟩
          · exact inv.validR s d
        pcS := fun s d => by
          simp [Function.update_of_ne (senderGroup_ne_recvGroup s d d0 s0), inv.pcS s d]
        pcR := fun s d => by
          dsimp [newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp [recvCursor, hValStart]
          · have hne : recvGroup d s ≠ recvGroup d0 s0 := fun heq => let ⟨hd, hs⟩ := recvGroup_inj heq; h ⟨hs, hd⟩
            simp [h, Function.update_of_ne hne, inv.pcR s d]
        pcOther := fun a hS hR => by
          simp [Function.update_of_ne (hR d0 s0), inv.pcOther a hS hR]
        ordStart := fun s d hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact hS2
          · exact inv.ordStart s d hr
        ordEnd := fun s d hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · omega
          · exact inv.ordEnd s d hr
        ordTail1 := fun s d hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · omega
          · exact inv.ordTail1 s d hr
        ordHead1 := fun s d ht hs => by
          dsimp [newR]; split_ifs with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; have := inv.ordHead1 s0 d0 ht hs; omega
          · exact inv.ordHead1 s d ht hs
        ordTail2 := fun s d ht hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · omega
          · exact inv.ordTail2 s d ht hr
        memStart := fun s d => by rw [hFin]; exact inv.memStart s d
        memEnd := fun s d => by rw [hFin]; exact inv.memEnd s d
        memTail := fun s d => by rw [hFin]; exact inv.memTail s d
        memHead := fun s d => by
          rw [hFin]; dsimp [newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memHead s0 d0
          · simp only [if_neg h]; exact inv.memHead s d
        memSlot := fun s d => by rw [hFin]; exact inv.memSlot s d
        memOut0 := fun s d => by
          rw [hFin]; dsimp [newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memOut0 s0 d0
          · simp only [if_neg h]; exact inv.memOut0 s d
        memOut1 := fun s d ht => by
          rw [hFin]; dsimp [newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memOut1 s0 d0 ht
          · simp only [if_neg h]; exact inv.memOut1 s d ht
        routeLog := fun s d => by
          have rl : RouteLog s d final.history (inv.sSt s d) (inv.rSt s d) := by
            rw [hFin]; dsimp only
            exact routeLog_append_other (inv.routeLog s d)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (startOff_ne_other s0 d0).2.2.2.1 s d ha.2.1.symm)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha; rcases ha with ⟨rfl, _⟩; rfl)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha; rcases ha with ⟨rfl, _⟩; rfl)
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [newR, and_self, ↓reduceIte]
            exact
              { iW0 := rl.iW0, iT1 := rl.iT1, iWT1 := rl.iWT1, iR0 := rl.iR0, iH1 := rl.iH1,
                iWH1 := rl.iWH1, iW1 := rl.iW1, iT2 := rl.iT2, iWT2 := rl.iWT2, iR1 := rl.iR1
                atW0 := rl.atW0, atT1 := rl.atT1
                atWT1 := fun hr => by omega
                atR0 := fun hr => by omega
                atH1 := fun hr => by omega
                atWH1 := rl.atWH1, atW1 := rl.atW1, atT2 := rl.atT2
                atWT2 := fun _ hr => by omega
                atR1 := fun _ hr => by omega
                slotOnly := fun i y k m hy ha => by
                  rcases rl.slotOnly i y k m hy ha with h1 | ⟨hr, _⟩ | h3 | ⟨_, hr, _⟩
                  · exact Or.inl h1
                  · omega
                  · exact Or.inr (Or.inr (Or.inl h3))
                  · omega
                tailWriteOnly := rl.tailWriteOnly
                headWriteOnly := fun i y k m hy ha hw => by
                  rcases rl.headWriteOnly i y k m hy ha hw with ⟨hr, _⟩ | ⟨_, hr, _⟩ <;> omega }
          · simp only [newR, if_neg h]; exact rl
        out0Before := fun s d hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · have hlt' : inv.rSt s d < 14 := by dsimp [newR] at hlt; by_cases h : s = s0 ∧ d = d0; exact (by rcases h with ⟨_, _⟩; subst s; subst d; simp only [and_self, ↓reduceIte] at hlt; omega); exact (by simp only [if_neg h] at hlt; exact hlt)
            exact inv.out0Before s d hlt' i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (startOff_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm
        out1Before := fun s d ht hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · have hlt' : inv.rSt s d < 22 := by dsimp [newR] at hlt; by_cases h : s = s0 ∧ d = d0; exact (by rcases h with ⟨_, _⟩; subst s; subst d; simp only [and_self, ↓reduceIte] at hlt; omega); exact (by simp only [if_neg h] at hlt; exact hlt)
            exact inv.out1Before s d ht hlt' i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (startOff_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm
        occClean := by
          rw [hFin]
          exact occClean_append_nonOut inv.occClean
            (fun p k m ha => by
              rw [access_issued_iff] at ha; simp [Event.accesses, sysRlx] at ha
              exact Or.inl ⟨.relaxed, ha.2.2⟩)
            (fun s d k m =>
              ⟨fun ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (startOff_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm,
               fun _ ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (startOff_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm⟩) }
  · simp [recvCursor, hEq] at hCur
  · -- Stage 5: waitNeZero endOff -> Stage 6 (forces `4 ≤ sSt`)
    simp [recvCursor, hEq] at hCur
    rcases hCur with ⟨rfl, rfl, rfl⟩
    obtain ⟨old, hRead, hNe, hFin, rfl⟩ := fireGroup_singleton_wait hFg
    have hS4 : 4 ≤ inv.sSt s0 d0 := by
      by_contra hlt
      have hm := inv.memEnd s0 d0
      simp [hm, hlt] at hRead
      subst hRead
      simp [Cmp.holds] at hNe
    let newR := fun s d => if s = s0 ∧ d = d0 then 6 else inv.rSt s d
    constructor
    refine
      { pendingEmpty := by rw [hFin]; exact inv.pendingEmpty
        sSt := inv.sSt, rSt := newR
        validS := inv.validS
        validR := fun s d => by
          dsimp [newR]; split_ifs with h
          · exact ⟨by omega, fun _ => Or.inl (by omega)⟩
          · exact inv.validR s d
        pcS := fun s d => by
          simp [Function.update_of_ne (senderGroup_ne_recvGroup s d d0 s0), inv.pcS s d]
        pcR := fun s d => by
          dsimp [newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp [recvCursor]
          · have hne : recvGroup d s ≠ recvGroup d0 s0 := fun heq => let ⟨hd, hs⟩ := recvGroup_inj heq; h ⟨hs, hd⟩
            simp [h, Function.update_of_ne hne, inv.pcR s d]
        pcOther := fun a hS hR => by
          simp [Function.update_of_ne (hR d0 s0), inv.pcOther a hS hR]
        ordStart := fun s d hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; omega
          · exact inv.ordStart s d hr
        ordEnd := fun s d hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact hS4
          · exact inv.ordEnd s d hr
        ordTail1 := fun s d hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · omega
          · exact inv.ordTail1 s d hr
        ordHead1 := fun s d ht hs => by
          dsimp [newR]; split_ifs with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; have := inv.ordHead1 s0 d0 ht hs; omega
          · exact inv.ordHead1 s d ht hs
        ordTail2 := fun s d ht hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · omega
          · exact inv.ordTail2 s d ht hr
        memStart := fun s d => by rw [hFin]; exact inv.memStart s d
        memEnd := fun s d => by rw [hFin]; exact inv.memEnd s d
        memTail := fun s d => by rw [hFin]; exact inv.memTail s d
        memHead := fun s d => by
          rw [hFin]; dsimp [newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memHead s0 d0
          · simp only [if_neg h]; exact inv.memHead s d
        memSlot := fun s d => by rw [hFin]; exact inv.memSlot s d
        memOut0 := fun s d => by
          rw [hFin]; dsimp [newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memOut0 s0 d0
          · simp only [if_neg h]; exact inv.memOut0 s d
        memOut1 := fun s d ht => by
          rw [hFin]; dsimp [newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memOut1 s0 d0 ht
          · simp only [if_neg h]; exact inv.memOut1 s d ht
        routeLog := fun s d => by
          have rl : RouteLog s d final.history (inv.sSt s d) (inv.rSt s d) := by
            rw [hFin]; dsimp only
            exact routeLog_append_other (inv.routeLog s d)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (endOff_ne_other s0 d0).2.2.2.1 s d ha.2.1.symm)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha; rcases ha with ⟨rfl, _⟩; rfl)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha; rcases ha with ⟨rfl, _⟩; rfl)
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [newR, and_self, ↓reduceIte]
            exact
              { iW0 := rl.iW0, iT1 := rl.iT1, iWT1 := rl.iWT1, iR0 := rl.iR0, iH1 := rl.iH1,
                iWH1 := rl.iWH1, iW1 := rl.iW1, iT2 := rl.iT2, iWT2 := rl.iWT2, iR1 := rl.iR1
                atW0 := rl.atW0, atT1 := rl.atT1
                atWT1 := fun hr => by omega
                atR0 := fun hr => by omega
                atH1 := fun hr => by omega
                atWH1 := rl.atWH1, atW1 := rl.atW1, atT2 := rl.atT2
                atWT2 := fun _ hr => by omega
                atR1 := fun _ hr => by omega
                slotOnly := fun i y k m hy ha => by
                  rcases rl.slotOnly i y k m hy ha with h1 | ⟨hr, _⟩ | h3 | ⟨_, hr, _⟩
                  · exact Or.inl h1
                  · omega
                  · exact Or.inr (Or.inr (Or.inl h3))
                  · omega
                tailWriteOnly := rl.tailWriteOnly
                headWriteOnly := fun i y k m hy ha hw => by
                  rcases rl.headWriteOnly i y k m hy ha hw with ⟨hr, _⟩ | ⟨_, hr, _⟩ <;> omega }
          · simp only [newR, if_neg h]; exact rl
        out0Before := fun s d hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · have hlt' : inv.rSt s d < 14 := by dsimp [newR] at hlt; by_cases h : s = s0 ∧ d = d0; exact (by rcases h with ⟨_, _⟩; subst s; subst d; simp only [and_self, ↓reduceIte] at hlt; omega); exact (by simp only [if_neg h] at hlt; exact hlt)
            exact inv.out0Before s d hlt' i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (endOff_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm
        out1Before := fun s d ht hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · have hlt' : inv.rSt s d < 22 := by dsimp [newR] at hlt; by_cases h : s = s0 ∧ d = d0; exact (by rcases h with ⟨_, _⟩; subst s; subst d; simp only [and_self, ↓reduceIte] at hlt; omega); exact (by simp only [if_neg h] at hlt; exact hlt)
            exact inv.out1Before s d ht hlt' i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (endOff_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm
        occClean := by
          rw [hFin]
          exact occClean_append_nonOut inv.occClean
            (fun p k m ha => by
              rw [access_issued_iff] at ha; simp [Event.accesses, sysAcq] at ha
              exact Or.inl ⟨.acquire, ha.2.2⟩)
            (fun s d k m =>
              ⟨fun ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (endOff_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm,
               fun _ ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (endOff_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm⟩) }
  · simp [recvCursor, hEq] at hCur
  · -- Stage 7: ld endOff sysRlx -> Stage 8
    simp [recvCursor, hEq] at hCur
    rcases hCur with ⟨rfl, rfl, rfl⟩
    obtain ⟨hFin, rfl⟩ := fireGroup_singleton_load hFg
    let newR := fun s d => if s = s0 ∧ d = d0 then 8 else inv.rSt s d
    constructor
    refine
      { pendingEmpty := by rw [hFin]; exact inv.pendingEmpty
        sSt := inv.sSt, rSt := newR
        validS := inv.validS
        validR := fun s d => by
          dsimp [newR]; split_ifs with h
          · exact ⟨by omega, fun _ => Or.inl (by omega)⟩
          · exact inv.validR s d
        pcS := fun s d => by
          simp [Function.update_of_ne (senderGroup_ne_recvGroup s d d0 s0), inv.pcS s d]
        pcR := fun s d => by
          dsimp [newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp [recvCursor]
          · have hne : recvGroup d s ≠ recvGroup d0 s0 := fun heq => let ⟨hd, hs⟩ := recvGroup_inj heq; h ⟨hs, hd⟩
            simp [h, Function.update_of_ne hne, inv.pcR s d]
        pcOther := fun a hS hR => by
          simp [Function.update_of_ne (hR d0 s0), inv.pcOther a hS hR]
        ordStart := fun s d hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact inv.ordStart s0 d0 (by omega)
          · exact inv.ordStart s d hr
        ordEnd := fun s d hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact inv.ordEnd s0 d0 (by omega)
          · exact inv.ordEnd s d hr
        ordTail1 := fun s d hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · omega
          · exact inv.ordTail1 s d hr
        ordHead1 := fun s d ht hs => by
          dsimp [newR]; split_ifs with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; have := inv.ordHead1 s0 d0 ht hs; omega
          · exact inv.ordHead1 s d ht hs
        ordTail2 := fun s d ht hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · omega
          · exact inv.ordTail2 s d ht hr
        memStart := fun s d => by rw [hFin]; exact inv.memStart s d
        memEnd := fun s d => by rw [hFin]; exact inv.memEnd s d
        memTail := fun s d => by rw [hFin]; exact inv.memTail s d
        memHead := fun s d => by
          rw [hFin]; dsimp [newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memHead s0 d0
          · simp only [if_neg h]; exact inv.memHead s d
        memSlot := fun s d => by rw [hFin]; exact inv.memSlot s d
        memOut0 := fun s d => by
          rw [hFin]; dsimp [newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memOut0 s0 d0
          · simp only [if_neg h]; exact inv.memOut0 s d
        memOut1 := fun s d ht => by
          rw [hFin]; dsimp [newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memOut1 s0 d0 ht
          · simp only [if_neg h]; exact inv.memOut1 s d ht
        routeLog := fun s d => by
          have rl : RouteLog s d final.history (inv.sSt s d) (inv.rSt s d) := by
            rw [hFin]; dsimp only
            exact routeLog_append_other (inv.routeLog s d)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (endOff_ne_other s0 d0).2.2.2.1 s d ha.2.1.symm)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha; rcases ha with ⟨rfl, _⟩; rfl)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha; rcases ha with ⟨rfl, _⟩; rfl)
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [newR, and_self, ↓reduceIte]
            exact
              { iW0 := rl.iW0, iT1 := rl.iT1, iWT1 := rl.iWT1, iR0 := rl.iR0, iH1 := rl.iH1,
                iWH1 := rl.iWH1, iW1 := rl.iW1, iT2 := rl.iT2, iWT2 := rl.iWT2, iR1 := rl.iR1
                atW0 := rl.atW0, atT1 := rl.atT1
                atWT1 := fun hr => by omega
                atR0 := fun hr => by omega
                atH1 := fun hr => by omega
                atWH1 := rl.atWH1, atW1 := rl.atW1, atT2 := rl.atT2
                atWT2 := fun _ hr => by omega
                atR1 := fun _ hr => by omega
                slotOnly := fun i y k m hy ha => by
                  rcases rl.slotOnly i y k m hy ha with h1 | ⟨hr, _⟩ | h3 | ⟨_, hr, _⟩
                  · exact Or.inl h1
                  · omega
                  · exact Or.inr (Or.inr (Or.inl h3))
                  · omega
                tailWriteOnly := rl.tailWriteOnly
                headWriteOnly := fun i y k m hy ha hw => by
                  rcases rl.headWriteOnly i y k m hy ha hw with ⟨hr, _⟩ | ⟨_, hr, _⟩ <;> omega }
          · simp only [newR, if_neg h]; exact rl
        out0Before := fun s d hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · have hlt' : inv.rSt s d < 14 := by dsimp [newR] at hlt; by_cases h : s = s0 ∧ d = d0; exact (by rcases h with ⟨_, _⟩; subst s; subst d; simp only [and_self, ↓reduceIte] at hlt; omega); exact (by simp only [if_neg h] at hlt; exact hlt)
            exact inv.out0Before s d hlt' i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (endOff_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm
        out1Before := fun s d ht hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · have hlt' : inv.rSt s d < 22 := by dsimp [newR] at hlt; by_cases h : s = s0 ∧ d = d0; exact (by rcases h with ⟨_, _⟩; subst s; subst d; simp only [and_self, ↓reduceIte] at hlt; omega); exact (by simp only [if_neg h] at hlt; exact hlt)
            exact inv.out1Before s d ht hlt' i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (endOff_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm
        occClean := by
          rw [hFin]
          exact occClean_append_nonOut inv.occClean
            (fun p k m ha => by
              rw [access_issued_iff] at ha; simp [Event.accesses, sysRlx] at ha
              exact Or.inl ⟨.relaxed, ha.2.2⟩)
            (fun s d k m =>
              ⟨fun ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (endOff_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm,
               fun _ ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (endOff_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm⟩) }
  · simp [recvCursor, hEq] at hCur
  · -- Stage 9: waitGe tailAddr 1 -> Stage 10 (forces `8 ≤ sSt`, records `iWT1`)
    simp [recvCursor, hEq] at hCur
    rcases hCur with ⟨rfl, rfl, rfl⟩
    obtain ⟨old, hRead, hGe, hFin, rfl⟩ := fireGroup_singleton_wait hFg
    have hS8 : 8 ≤ inv.sSt s0 d0 := by
      by_contra hlt
      have hm := inv.memTail s0 d0
      have hlt14 : ¬ (14 ≤ inv.sSt s0 d0) := by omega
      simp [hm, hlt, hlt14] at hRead
      subst hRead
      simp [Cmp.holds] at hGe
    let newR := fun s d => if s = s0 ∧ d = d0 then 10 else inv.rSt s d
    constructor
    refine
      { pendingEmpty := by rw [hFin]; exact inv.pendingEmpty
        sSt := inv.sSt, rSt := newR
        validS := inv.validS
        validR := fun s d => by
          dsimp [newR]; split_ifs with h
          · exact ⟨by omega, fun _ => Or.inl (by omega)⟩
          · exact inv.validR s d
        pcS := fun s d => by
          simp [Function.update_of_ne (senderGroup_ne_recvGroup s d d0 s0), inv.pcS s d]
        pcR := fun s d => by
          dsimp [newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp [recvCursor]
          · have hne : recvGroup d s ≠ recvGroup d0 s0 := fun heq => let ⟨hd, hs⟩ := recvGroup_inj heq; h ⟨hs, hd⟩
            simp [h, Function.update_of_ne hne, inv.pcR s d]
        pcOther := fun a hS hR => by
          simp [Function.update_of_ne (hR d0 s0), inv.pcOther a hS hR]
        ordStart := fun s d hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; omega
          · exact inv.ordStart s d hr
        ordEnd := fun s d hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; omega
          · exact inv.ordEnd s d hr
        ordTail1 := fun s d hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact hS8
          · exact inv.ordTail1 s d hr
        ordHead1 := fun s d ht hs => by
          dsimp [newR]; split_ifs with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; have := inv.ordHead1 s0 d0 ht hs; omega
          · exact inv.ordHead1 s d ht hs
        ordTail2 := fun s d ht hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · omega
          · exact inv.ordTail2 s d ht hr
        memStart := fun s d => by rw [hFin]; exact inv.memStart s d
        memEnd := fun s d => by rw [hFin]; exact inv.memEnd s d
        memTail := fun s d => by rw [hFin]; exact inv.memTail s d
        memHead := fun s d => by
          rw [hFin]; dsimp [newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memHead s0 d0
          · simp only [if_neg h]; exact inv.memHead s d
        memSlot := fun s d => by rw [hFin]; exact inv.memSlot s d
        memOut0 := fun s d => by
          rw [hFin]; dsimp [newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memOut0 s0 d0
          · simp only [if_neg h]; exact inv.memOut0 s d
        memOut1 := fun s d ht => by
          rw [hFin]; dsimp [newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memOut1 s0 d0 ht
          · simp only [if_neg h]; exact inv.memOut1 s d ht
        routeLog := fun s d => by
          rw [hFin]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [newR, and_self, ↓reduceIte]
            have rl := inv.routeLog s0 d0
            have ⟨hW0Lt, hW0At⟩ := rl.atW0 (by omega)
            have ⟨hT1Lt, hT1Ord, hT1At⟩ := rl.atT1 hS8
            have hSlt10 : (routeSpec s0 d0).twoTokens = Bool.true → inv.sSt s0 d0 < 10 := fun ht => by
              by_contra hge; have := inv.ordHead1 s0 d0 ht (by omega); omega
            exact
              { iW0 := rl.iW0, iT1 := rl.iT1, iWT1 := c.history.length, iR0 := rl.iR0, iH1 := rl.iH1,
                iWH1 := rl.iWH1, iW1 := rl.iW1, iT2 := rl.iT2, iWT2 := rl.iWT2, iR1 := rl.iR1
                atW0 := fun _ => ⟨by simp; omega, by rw [getElem?_append_old hW0Lt]; exact hW0At⟩
                atT1 := fun _ => ⟨by simp; omega, hT1Ord, by rw [getElem?_append_old hT1Lt]; exact hT1At⟩
                atWT1 := fun _ => ⟨by simp, hT1Lt, getElem?_append_last _ _⟩
                atR0 := fun hr => by omega
                atH1 := fun hr => by omega
                atWH1 := fun ht hs => absurd hs (by have := hSlt10 ht; omega)
                atW1 := fun ht hs => absurd hs (by have := hSlt10 ht; omega)
                atT2 := fun ht hs => absurd hs (by have := hSlt10 ht; omega)
                atWT2 := fun _ hr => by omega
                atR1 := fun _ hr => by omega
                slotOnly := fun i y k m hy ha => by
                  rw [getElem?_append_singleton] at hy
                  split_ifs at hy with hi heq
                  · rcases rl.slotOnly i y k m hy ha with h1 | ⟨hr, _⟩ | ⟨ht, hs, _⟩ | ⟨_, hr, _⟩
                    · exact Or.inl h1
                    · omega
                    · have := hSlt10 ht; omega
                    · omega
                  · cases hy; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                    exact absurd ha.2.1.symm ((tailAddr_ne_other s0 d0).2.2.2.1 s0 d0)
                tailWriteOnly := fun i y k m hy ha hw => by
                  rw [getElem?_append_singleton] at hy
                  split_ifs at hy with hi heq
                  · exact rl.tailWriteOnly i y k m hy ha hw
                  · cases hy; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                    rcases ha with ⟨rfl, _⟩; cases hw
                headWriteOnly := fun i y k m hy ha hw => by
                  rw [getElem?_append_singleton] at hy
                  split_ifs at hy with hi heq
                  · rcases rl.headWriteOnly i y k m hy ha hw with ⟨hr, _⟩ | ⟨_, hr, _⟩ <;> omega
                  · cases hy; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                    rcases ha with ⟨rfl, _⟩; cases hw }
          · simp only [newR, if_neg h]
            exact routeLog_append_other (inv.routeLog s d)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (tailAddr_ne_other s0 d0).2.2.2.1 s d ha.2.1.symm)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha; rcases ha with ⟨rfl, _⟩; rfl)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha; rcases ha with ⟨rfl, _⟩; rfl)
        out0Before := fun s d hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · have hlt' : inv.rSt s d < 14 := by dsimp [newR] at hlt; by_cases h : s = s0 ∧ d = d0; exact (by rcases h with ⟨_, _⟩; subst s; subst d; simp only [and_self, ↓reduceIte] at hlt; omega); exact (by simp only [if_neg h] at hlt; exact hlt)
            exact inv.out0Before s d hlt' i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (tailAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm
        out1Before := fun s d ht hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · have hlt' : inv.rSt s d < 22 := by dsimp [newR] at hlt; by_cases h : s = s0 ∧ d = d0; exact (by rcases h with ⟨_, _⟩; subst s; subst d; simp only [and_self, ↓reduceIte] at hlt; omega); exact (by simp only [if_neg h] at hlt; exact hlt)
            exact inv.out1Before s d ht hlt' i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (tailAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm
        occClean := by
          rw [hFin]
          exact occClean_append_nonOut inv.occClean
            (fun p k m ha => by
              rw [access_issued_iff] at ha; simp [Event.accesses, sysAcq] at ha
              exact Or.inl ⟨.acquire, ha.2.2⟩)
            (fun s d k m =>
              ⟨fun ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (tailAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm,
               fun _ ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (tailAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm⟩) }
  · simp [recvCursor, hEq] at hCur
  · -- Stage 11: ld slotAddr .plain -> Stage 12 (reads `tok0`, records `iR0`)
    simp [recvCursor, hEq] at hCur
    rcases hCur with ⟨rfl, rfl, rfl⟩
    obtain ⟨hFin, rfl⟩ := fireGroup_singleton_load hFg
    have hS8 : 8 ≤ inv.sSt s0 d0 := inv.ordTail1 s0 d0 (by omega)
    have hNotS12 : ¬ ((routeSpec s0 d0).twoTokens = Bool.true ∧ 12 ≤ inv.sSt s0 d0) := by
      rintro ⟨ht, hs⟩; have := inv.ordHead1 s0 d0 ht (by omega); omega
    have hValSlot : readNatD (some (c.mem.cell (slotAddr s0.val d0.val))) = (routeSpec s0 d0).tok0 := by
      rw [inv.memSlot s0 d0, if_neg hNotS12, if_pos (by omega)]
      simp [readNatD]
    let newR := fun s d => if s = s0 ∧ d = d0 then 12 else inv.rSt s d
    constructor
    refine
      { pendingEmpty := by rw [hFin]; exact inv.pendingEmpty
        sSt := inv.sSt, rSt := newR
        validS := inv.validS
        validR := fun s d => by
          dsimp [newR]; split_ifs with h
          · exact ⟨by omega, fun _ => Or.inl (by omega)⟩
          · exact inv.validR s d
        pcS := fun s d => by
          simp [Function.update_of_ne (senderGroup_ne_recvGroup s d d0 s0), inv.pcS s d]
        pcR := fun s d => by
          dsimp [newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp [recvCursor, hValSlot]
          · have hne : recvGroup d s ≠ recvGroup d0 s0 := fun heq => let ⟨hd, hs⟩ := recvGroup_inj heq; h ⟨hs, hd⟩
            simp [h, Function.update_of_ne hne, inv.pcR s d]
        pcOther := fun a hS hR => by
          simp [Function.update_of_ne (hR d0 s0), inv.pcOther a hS hR]
        ordStart := fun s d hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; omega
          · exact inv.ordStart s d hr
        ordEnd := fun s d hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; omega
          · exact inv.ordEnd s d hr
        ordTail1 := fun s d hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact hS8
          · exact inv.ordTail1 s d hr
        ordHead1 := fun s d ht hs => by
          dsimp [newR]; split_ifs with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; have := inv.ordHead1 s0 d0 ht hs; omega
          · exact inv.ordHead1 s d ht hs
        ordTail2 := fun s d ht hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · omega
          · exact inv.ordTail2 s d ht hr
        memStart := fun s d => by rw [hFin]; exact inv.memStart s d
        memEnd := fun s d => by rw [hFin]; exact inv.memEnd s d
        memTail := fun s d => by rw [hFin]; exact inv.memTail s d
        memHead := fun s d => by
          rw [hFin]; dsimp [newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memHead s0 d0
          · simp only [if_neg h]; exact inv.memHead s d
        memSlot := fun s d => by rw [hFin]; exact inv.memSlot s d
        memOut0 := fun s d => by
          rw [hFin]; dsimp [newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memOut0 s0 d0
          · simp only [if_neg h]; exact inv.memOut0 s d
        memOut1 := fun s d ht => by
          rw [hFin]; dsimp [newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memOut1 s0 d0 ht
          · simp only [if_neg h]; exact inv.memOut1 s d ht
        routeLog := fun s d => by
          rw [hFin]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [newR, and_self, ↓reduceIte]
            have rl := inv.routeLog s0 d0
            have ⟨hW0Lt, hW0At⟩ := rl.atW0 (by omega)
            have ⟨hT1Lt, hT1Ord, hT1At⟩ := rl.atT1 hS8
            have ⟨hWT1Lt, hWT1Ord, hWT1At⟩ := rl.atWT1 (by omega)
            have hSlt10 : (routeSpec s0 d0).twoTokens = Bool.true → inv.sSt s0 d0 < 10 := fun ht => by
              by_contra hge; have := inv.ordHead1 s0 d0 ht (by omega); omega
            exact
              { iW0 := rl.iW0, iT1 := rl.iT1, iWT1 := rl.iWT1, iR0 := c.history.length, iH1 := rl.iH1,
                iWH1 := rl.iWH1, iW1 := rl.iW1, iT2 := rl.iT2, iWT2 := rl.iWT2, iR1 := rl.iR1
                atW0 := fun _ => ⟨by simp; omega, by rw [getElem?_append_old hW0Lt]; exact hW0At⟩
                atT1 := fun _ => ⟨by simp; omega, hT1Ord, by rw [getElem?_append_old hT1Lt]; exact hT1At⟩
                atWT1 := fun _ => ⟨by simp; omega, hWT1Ord, by rw [getElem?_append_old hWT1Lt]; exact hWT1At⟩
                atR0 := fun _ => ⟨by simp, hWT1Lt, getElem?_append_last _ _⟩
                atH1 := fun hr => by omega
                atWH1 := fun ht hs => absurd hs (by have := hSlt10 ht; omega)
                atW1 := fun ht hs => absurd hs (by have := hSlt10 ht; omega)
                atT2 := fun ht hs => absurd hs (by have := hSlt10 ht; omega)
                atWT2 := fun _ hr => by omega
                atR1 := fun _ hr => by omega
                slotOnly := fun i y k m hy ha => by
                  rw [getElem?_append_singleton] at hy
                  split_ifs at hy with hi heq
                  · rcases rl.slotOnly i y k m hy ha with h1 | ⟨hr, _⟩ | ⟨ht, hs, _⟩ | ⟨_, hr, _⟩
                    · exact Or.inl h1
                    · omega
                    · have := hSlt10 ht; omega
                    · omega
                  · exact Or.inr (Or.inl ⟨by omega, heq⟩)
                tailWriteOnly := fun i y k m hy ha hw => by
                  rw [getElem?_append_singleton] at hy
                  split_ifs at hy with hi heq
                  · exact rl.tailWriteOnly i y k m hy ha hw
                  · cases hy; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                    rcases ha with ⟨rfl, _⟩; cases hw
                headWriteOnly := fun i y k m hy ha hw => by
                  rw [getElem?_append_singleton] at hy
                  split_ifs at hy with hi heq
                  · rcases rl.headWriteOnly i y k m hy ha hw with ⟨hr, _⟩ | ⟨_, hr, _⟩ <;> omega
                  · cases hy; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                    rcases ha with ⟨rfl, _⟩; cases hw }
          · simp only [newR, if_neg h]
            exact routeLog_append_other (inv.routeLog s d)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact h (slotAddr_inj ha.2.1))
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha; rcases ha with ⟨rfl, _⟩; rfl)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha; rcases ha with ⟨rfl, _⟩; rfl)
        out0Before := fun s d hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · have hlt' : inv.rSt s d < 14 := by dsimp [newR] at hlt; by_cases h : s = s0 ∧ d = d0; exact (by rcases h with ⟨_, _⟩; subst s; subst d; simp only [and_self, ↓reduceIte] at hlt; omega); exact (by simp only [if_neg h] at hlt; exact hlt)
            exact inv.out0Before s d hlt' i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (slotAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm
        out1Before := fun s d ht hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · have hlt' : inv.rSt s d < 22 := by dsimp [newR] at hlt; by_cases h : s = s0 ∧ d = d0; exact (by rcases h with ⟨_, _⟩; subst s; subst d; simp only [and_self, ↓reduceIte] at hlt; omega); exact (by simp only [if_neg h] at hlt; exact hlt)
            exact inv.out1Before s d ht hlt' i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (slotAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm
        occClean := by
          rw [hFin]
          exact occClean_append_nonOut inv.occClean
            (fun p k m ha => by
              rw [access_issued_iff] at ha; simp [Event.accesses] at ha
              exact Or.inr ⟨s0, d0, ha.2.1⟩)
            (fun s d k m =>
              ⟨fun ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (slotAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm,
               fun _ ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (slotAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm⟩) }
  · simp [recvCursor, hEq] at hCur
  · -- Stage 13: st (recvOut d0 startVal) tok0 .plain -> Stage 14 (unique write to this recvOut cell!)
    simp [recvCursor, hEq] at hCur
    rcases hCur with ⟨rfl, rfl, rfl⟩
    obtain ⟨hFin, rfl⟩ := fireGroup_singleton_store hFg
    let newR := fun s d => if s = s0 ∧ d = d0 then 14 else inv.rSt s d
    constructor
    refine
      { pendingEmpty := by rw [hFin]; exact inv.pendingEmpty
        sSt := inv.sSt, rSt := newR
        validS := inv.validS
        validR := fun s d => by
          dsimp [newR]; split_ifs with h
          · exact ⟨by omega, fun _ => Or.inl (by omega)⟩
          · exact inv.validR s d
        pcS := fun s d => by
          simp [Function.update_of_ne (senderGroup_ne_recvGroup s d d0 s0), inv.pcS s d]
        pcR := fun s d => by
          dsimp [newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp [recvCursor]
          · have hne : recvGroup d s ≠ recvGroup d0 s0 := fun heq => let ⟨hd, hs⟩ := recvGroup_inj heq; h ⟨hs, hd⟩
            simp [h, Function.update_of_ne hne, inv.pcR s d]
        pcOther := fun a hS hR => by
          simp [Function.update_of_ne (hR d0 s0), inv.pcOther a hS hR]
        ordStart := fun s d hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact inv.ordStart s0 d0 (by omega)
          · exact inv.ordStart s d hr
        ordEnd := fun s d hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact inv.ordEnd s0 d0 (by omega)
          · exact inv.ordEnd s d hr
        ordTail1 := fun s d hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact inv.ordTail1 s0 d0 (by omega)
          · exact inv.ordTail1 s d hr
        ordHead1 := fun s d ht hs => by
          dsimp [newR]; split_ifs with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; have := inv.ordHead1 s0 d0 ht hs; omega
          · exact inv.ordHead1 s d ht hs
        ordTail2 := fun s d ht hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · omega
          · exact inv.ordTail2 s d ht hr
        memStart := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites]
          rw [DistState.cell_putCell_ne _ ((startOff_ne_other s d).2.2.2.2 d0.val _)]
          exact inv.memStart s d
        memEnd := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites]
          rw [DistState.cell_putCell_ne _ ((endOff_ne_other s d).2.2.2.2 d0.val _)]
          exact inv.memEnd s d
        memTail := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites]
          rw [DistState.cell_putCell_ne _ ((tailAddr_ne_other s d).2.2.2.2 d0.val _)]
          exact inv.memTail s d
        memHead := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newR]
          rw [DistState.cell_putCell_ne _ ((headAddr_ne_other s d).2.2.2.2 d0.val _)]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memHead s0 d0
          · simp only [if_neg h]; exact inv.memHead s d
        memSlot := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites]
          rw [DistState.cell_putCell_ne _ ((slotAddr_ne_other s d).2.2.2.2 d0.val _)]
          exact inv.memSlot s d
        memOut0 := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp [DistState.cell_putCell]
          · have hne : recvOut d.val (routeSpec s d).startVal ≠ recvOut d0.val (routeSpec s0 d0).startVal :=
              fun heq => h (recvOut_disjoint_00 s d s0 d0 heq)
            simp [h, DistState.cell_putCell_ne _ hne, inv.memOut0 s d]
        memOut1 := fun s d ht => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newR]
          have hne : recvOut d.val ((routeSpec s d).startVal + 1) ≠ recvOut d0.val (routeSpec s0 d0).startVal :=
            (recvOut_disjoint_01 s0 d0 s d ht).symm
          rw [DistState.cell_putCell_ne _ hne]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memOut1 s0 d0 ht
          · simp only [if_neg h]; exact inv.memOut1 s d ht
        routeLog := fun s d => by
          have rl : RouteLog s d final.history (inv.sSt s d) (inv.rSt s d) := by
            rw [hFin]; dsimp only
            exact routeLog_append_other (inv.routeLog s d)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (slotAddr_ne_other s d).2.2.2.2 d0.val _ ha.2.1)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact absurd ha.2.1 ((tailAddr_ne_other s d).2.2.2.2 d0.val _))
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact absurd ha.2.1 ((headAddr_ne_other s d).2.2.2.2 d0.val _))
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [newR, and_self, ↓reduceIte]
            exact
              { iW0 := rl.iW0, iT1 := rl.iT1, iWT1 := rl.iWT1, iR0 := rl.iR0, iH1 := rl.iH1,
                iWH1 := rl.iWH1, iW1 := rl.iW1, iT2 := rl.iT2, iWT2 := rl.iWT2, iR1 := rl.iR1
                atW0 := rl.atW0, atT1 := rl.atT1
                atWT1 := fun _ => rl.atWT1 (by omega)
                atR0 := fun _ => rl.atR0 (by omega)
                atH1 := fun hr => by omega
                atWH1 := rl.atWH1, atW1 := rl.atW1, atT2 := rl.atT2
                atWT2 := fun _ hr => by omega
                atR1 := fun _ hr => by omega
                slotOnly := fun i y k m hy ha => by
                  rcases rl.slotOnly i y k m hy ha with h1 | ⟨_, rfl⟩ | h3 | ⟨_, hr, _⟩
                  · exact Or.inl h1
                  · exact Or.inr (Or.inl ⟨by omega, rfl⟩)
                  · exact Or.inr (Or.inr (Or.inl h3))
                  · omega
                tailWriteOnly := rl.tailWriteOnly
                headWriteOnly := fun i y k m hy ha hw => by
                  rcases rl.headWriteOnly i y k m hy ha hw with ⟨hr, _⟩ | ⟨_, hr, _⟩ <;> omega }
          · simp only [newR, if_neg h]; exact rl
        out0Before := fun s d hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · have hlt' : inv.rSt s d < 14 := by dsimp [newR] at hlt; by_cases h : s = s0 ∧ d = d0; exact (by rcases h with ⟨_, _⟩; subst s; subst d; simp only [and_self, ↓reduceIte] at hlt; omega); exact (by simp only [if_neg h] at hlt; exact hlt)
            exact inv.out0Before s d hlt' i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            have ⟨hs, hd⟩ := recvOut_disjoint_00 s d s0 d0 ha.2.1
            subst hs; subst hd; simp [newR] at hlt
        out1Before := fun s d ht hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · have hlt' : inv.rSt s d < 22 := by dsimp [newR] at hlt; by_cases h : s = s0 ∧ d = d0; exact (by rcases h with ⟨_, _⟩; subst s; subst d; simp only [and_self, ↓reduceIte] at hlt; omega); exact (by simp only [if_neg h] at hlt; exact hlt)
            exact inv.out1Before s d ht hlt' i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (recvOut_disjoint_01 s0 d0 s d ht) ha.2.1.symm
        occClean := by
          rw [hFin]
          intro i y p k m hy ha
          rw [getElem?_append_singleton] at hy
          split_ifs at hy with hi heq
          · rcases inv.occClean i y p k m hy ha with hSys | hSlot | ⟨s, d, ⟨hp, hUniq⟩ | ⟨ht, hp, hUniq⟩⟩
            · exact Or.inl hSys
            · exact Or.inr (Or.inl hSlot)
            · refine Or.inr (Or.inr ⟨s, d, Or.inl ⟨hp, fun j z k' m' hz haz => ?_⟩⟩)
              rw [getElem?_append_singleton] at hz
              split_ifs at hz with hj heqj
              · exact hUniq j z k' m' hz haz
              · cases hz; rw [access_issued_iff] at haz; simp [Event.accesses] at haz
                subst hp; have ⟨hs, hd⟩ := recvOut_disjoint_00 s d s0 d0 haz.2.1
                subst s; subst d
                exact absurd ha (inv.out0Before s0 d0 (by omega) i y k m hy)
            · refine Or.inr (Or.inr ⟨s, d, Or.inr ⟨ht, hp, fun j z k' m' hz haz => ?_⟩⟩)
              rw [getElem?_append_singleton] at hz
              split_ifs at hz with hj heqj
              · exact hUniq j z k' m' hz haz
              · cases hz; rw [access_issued_iff] at haz; simp [Event.accesses] at haz
                subst hp; exact absurd haz.2.1.symm (recvOut_disjoint_01 s0 d0 s d ht)
          · cases hy; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            rcases ha with ⟨rfl, rfl, rfl⟩
            refine Or.inr (Or.inr ⟨s0, d0, Or.inl ⟨rfl, fun j z k' m' hz haz => ?_⟩⟩)
            rw [getElem?_append_singleton] at hz
            split_ifs at hz with hj heqj
            · exact absurd haz (inv.out0Before s0 d0 (by omega) j z k' m' hz)
            · omega }
  · simp [recvCursor, hEq] at hCur
  · -- Stage 15: st headAddr 1 sysRel -> Stage 16 (if twoTokens) else Stage 24 (records `iH1`)
    simp [recvCursor, hEq] at hCur
    rcases hCur with ⟨rfl, rfl, rfl⟩
    obtain ⟨hFin, rfl⟩ := fireGroup_singleton_store hFg
    let st' := if (routeSpec s0 d0).twoTokens = Bool.true then 16 else 24
    let newR := fun s d => if s = s0 ∧ d = d0 then st' else inv.rSt s d
    constructor
    refine
      { pendingEmpty := by rw [hFin]; exact inv.pendingEmpty
        sSt := inv.sSt, rSt := newR
        validS := inv.validS
        validR := fun s d => by
          dsimp [newR, st']; by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]
            by_cases ht : (routeSpec s0 d0).twoTokens = Bool.true
            · simp only [ht, ↓reduceIte]; exact ⟨by omega, fun hf => by rw [ht] at hf; cases hf⟩
            · simp only [if_neg ht]; exact ⟨by omega, fun _ => Or.inr (Or.inl rfl)⟩
          · simp only [if_neg h]; exact inv.validR s d
        pcS := fun s d => by
          simp [Function.update_of_ne (senderGroup_ne_recvGroup s d d0 s0), inv.pcS s d]
        pcR := fun s d => by
          dsimp [newR, st']
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d
            by_cases ht : (routeSpec s0 d0).twoTokens = Bool.true <;> simp [recvCursor, ht]
          · have hne : recvGroup d s ≠ recvGroup d0 s0 := fun heq => let ⟨hd, hs⟩ := recvGroup_inj heq; h ⟨hs, hd⟩
            simp [h, Function.update_of_ne hne, inv.pcR s d]
        pcOther := fun a hS hR => by
          simp [Function.update_of_ne (hR d0 s0), inv.pcOther a hS hR]
        ordStart := fun s d hr => by
          dsimp [newR, st'] at hr; split_ifs at hr with h ht
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact inv.ordStart s0 d0 (by omega)
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact inv.ordStart s0 d0 (by omega)
          · exact inv.ordStart s d hr
        ordEnd := fun s d hr => by
          dsimp [newR, st'] at hr; split_ifs at hr with h ht
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact inv.ordEnd s0 d0 (by omega)
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact inv.ordEnd s0 d0 (by omega)
          · exact inv.ordEnd s d hr
        ordTail1 := fun s d hr => by
          dsimp [newR, st'] at hr; split_ifs at hr with h ht
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact inv.ordTail1 s0 d0 (by omega)
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact inv.ordTail1 s0 d0 (by omega)
          · exact inv.ordTail1 s d hr
        ordHead1 := fun s d ht hs => by
          dsimp [newR, st']; split_ifs <;> try omega
          exact inv.ordHead1 s d ht hs
        ordTail2 := fun s d ht hr => by
          dsimp [newR, st'] at hr; split_ifs at hr with h ht'
          · omega
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact absurd ht ht'
          · exact inv.ordTail2 s d ht hr
        memStart := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites]
          rw [DistState.cell_putCell_ne _ ((headAddr_ne_other s0 d0).1 s d).symm]
          exact inv.memStart s d
        memEnd := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites]
          rw [DistState.cell_putCell_ne _ ((headAddr_ne_other s0 d0).2.1 s d).symm]
          exact inv.memEnd s d
        memTail := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites]
          rw [DistState.cell_putCell_ne _ ((headAddr_ne_other s0 d0).2.2.1 s d).symm]
          exact inv.memTail s d
        memHead := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newR, st']
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d
            by_cases ht : (routeSpec s0 d0).twoTokens = Bool.true <;> simp [DistState.cell_putCell, ht]
          · have hne : headAddr s.val d.val ≠ headAddr s0.val d0.val := fun heq => h (headAddr_inj heq)
            simp [h, DistState.cell_putCell_ne _ hne, inv.memHead s d]
        memSlot := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites]
          rw [DistState.cell_putCell_ne _ ((headAddr_ne_other s0 d0).2.2.2.1 s d).symm]
          exact inv.memSlot s d
        memOut0 := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newR, st']
          rw [DistState.cell_putCell_ne _ ((headAddr_ne_other s0 d0).2.2.2.2 d.val _).symm]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d
            have hm := inv.memOut0 s0 d0; rw [hEq] at hm
            by_cases ht : (routeSpec s0 d0).twoTokens = Bool.true <;> simpa [ht] using hm
          · simp [h, inv.memOut0 s d]
        memOut1 := fun s d ht => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newR, st']
          rw [DistState.cell_putCell_ne _ ((headAddr_ne_other s0 d0).2.2.2.2 d.val _).symm]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d
            have hm := inv.memOut1 s0 d0 ht; rw [hEq] at hm
            simpa [ht] using hm
          · simp [h, inv.memOut1 s d ht]
        routeLog := fun s d => by
          rw [hFin]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [newR, and_self, ↓reduceIte]
            have rl := inv.routeLog s0 d0
            have hS8 := inv.ordTail1 s0 d0 (by omega)
            have ⟨hW0Lt, hW0At⟩ := rl.atW0 (by omega)
            have ⟨hT1Lt, hT1Ord, hT1At⟩ := rl.atT1 hS8
            have ⟨hWT1Lt, hWT1Ord, hWT1At⟩ := rl.atWT1 (by omega)
            have ⟨hR0Lt, hR0Ord, hR0At⟩ := rl.atR0 (by omega)
            have hSlt10 : (routeSpec s0 d0).twoTokens = Bool.true → inv.sSt s0 d0 < 10 := fun ht => by
              by_contra hge; have := inv.ordHead1 s0 d0 ht (by omega); omega
            exact
              { iW0 := rl.iW0, iT1 := rl.iT1, iWT1 := rl.iWT1, iR0 := rl.iR0, iH1 := c.history.length,
                iWH1 := rl.iWH1, iW1 := rl.iW1, iT2 := rl.iT2, iWT2 := rl.iWT2, iR1 := rl.iR1
                atW0 := fun _ => ⟨by simp; omega, by rw [getElem?_append_old hW0Lt]; exact hW0At⟩
                atT1 := fun _ => ⟨by simp; omega, hT1Ord, by rw [getElem?_append_old hT1Lt]; exact hT1At⟩
                atWT1 := fun _ => ⟨by simp; omega, hWT1Ord, by rw [getElem?_append_old hWT1Lt]; exact hWT1At⟩
                atR0 := fun _ => ⟨by simp; omega, hR0Ord, by rw [getElem?_append_old hR0Lt]; exact hR0At⟩
                atH1 := fun _ => ⟨by simp, hR0Lt, getElem?_append_last _ _⟩
                atWH1 := fun ht hs => absurd hs (by have := hSlt10 ht; omega)
                atW1 := fun ht hs => absurd hs (by have := hSlt10 ht; omega)
                atT2 := fun ht hs => absurd hs (by have := hSlt10 ht; omega)
                atWT2 := fun ht hr => by dsimp [st'] at hr; rw [ht] at hr; simp at hr
                atR1 := fun ht hr => by dsimp [st'] at hr; rw [ht] at hr; simp at hr
                slotOnly := fun i y k m hy ha => by
                  rw [getElem?_append_singleton] at hy
                  split_ifs at hy with hi heq
                  · rcases rl.slotOnly i y k m hy ha with h1 | ⟨_, rfl⟩ | ⟨ht, hs, _⟩ | ⟨_, hr, _⟩
                    · exact Or.inl h1
                    · exact Or.inr (Or.inl ⟨by dsimp [st']; split_ifs <;> omega, rfl⟩)
                    · have := hSlt10 ht; omega
                    · omega
                  · cases hy; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                    exact absurd ha.2.1.symm ((headAddr_ne_other s0 d0).2.2.2.1 s0 d0)
                tailWriteOnly := fun i y k m hy ha hw => by
                  rw [getElem?_append_singleton] at hy
                  split_ifs at hy with hi heq
                  · exact rl.tailWriteOnly i y k m hy ha hw
                  · cases hy; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                    exact absurd ha.2.1.symm ((headAddr_ne_other s0 d0).2.2.1 s0 d0)
                headWriteOnly := fun i y k m hy ha hw => by
                  rw [getElem?_append_singleton] at hy
                  split_ifs at hy with hi heq
                  · rcases rl.headWriteOnly i y k m hy ha hw with ⟨hr, _⟩ | ⟨_, hr, _⟩ <;> omega
                  · exact Or.inl ⟨by dsimp [st']; split_ifs <;> omega, heq⟩ }
          · simp only [newR, if_neg h]
            exact routeLog_append_other (inv.routeLog s d)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (headAddr_ne_other s0 d0).2.2.2.1 s d ha.2.1.symm)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact absurd ha.2.1.symm ((headAddr_ne_other s0 d0).2.2.1 s d))
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact absurd (headAddr_inj ha.2.1) h)
        out0Before := fun s d hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · have hlt' : inv.rSt s d < 14 := by dsimp [newR, st'] at hlt; by_cases h : s = s0 ∧ d = d0; exact (by rcases h with ⟨_, _⟩; subst s; subst d; simp only [and_self, ↓reduceIte] at hlt; split_ifs at hlt <;> omega); exact (by simp only [if_neg h] at hlt; exact hlt)
            exact inv.out0Before s d hlt' i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (headAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm
        out1Before := fun s d ht hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · have hlt' : inv.rSt s d < 22 := by
              dsimp [newR, st'] at hlt; split_ifs at hlt with h ht'
              · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; omega
              · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact absurd ht ht'
              · exact hlt
            exact inv.out1Before s d ht hlt' i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (headAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm
        occClean := by
          rw [hFin]
          exact occClean_append_nonOut inv.occClean
            (fun p k m ha => by
              rw [access_issued_iff] at ha; simp [Event.accesses, sysRel] at ha
              exact Or.inl ⟨.release, ha.2.2⟩)
            (fun s d k m =>
              ⟨fun ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (headAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm,
               fun _ ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (headAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm⟩) }
  · simp [recvCursor, hEq] at hCur
  · -- Stage 17: waitGe tailAddr 2 -> Stage 18 (only twoTokens; forces `14 ≤ sSt`, records `iWT2`)
    simp [recvCursor, hEq] at hCur
    rcases hCur with ⟨rfl, rfl, rfl⟩
    have ht0 : (routeSpec s0 d0).twoTokens = Bool.true := by
      cases h : (routeSpec s0 d0).twoTokens
      · have := h1 h; omega
      · rfl
    obtain ⟨old, hRead, hGe, hFin, rfl⟩ := fireGroup_singleton_wait hFg
    have hS14 : 14 ≤ inv.sSt s0 d0 := by
      by_contra hlt
      have hm := inv.memTail s0 d0
      rw [if_neg (by intro hc; exact hlt hc.2)] at hm
      split_ifs at hm <;> (simp [hm] at hRead; subst hRead; simp [Cmp.holds] at hGe)
    let newR := fun s d => if s = s0 ∧ d = d0 then 18 else inv.rSt s d
    constructor
    refine
      { pendingEmpty := by rw [hFin]; exact inv.pendingEmpty
        sSt := inv.sSt, rSt := newR
        validS := inv.validS
        validR := fun s d => by
          dsimp [newR]; split_ifs with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact ⟨by omega, fun hf => by rw [ht0] at hf; cases hf⟩
          · exact inv.validR s d
        pcS := fun s d => by
          simp [Function.update_of_ne (senderGroup_ne_recvGroup s d d0 s0), inv.pcS s d]
        pcR := fun s d => by
          dsimp [newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp [recvCursor]
          · have hne : recvGroup d s ≠ recvGroup d0 s0 := fun heq => let ⟨hd, hs⟩ := recvGroup_inj heq; h ⟨hs, hd⟩
            simp [h, Function.update_of_ne hne, inv.pcR s d]
        pcOther := fun a hS hR => by
          simp [Function.update_of_ne (hR d0 s0), inv.pcOther a hS hR]
        ordStart := fun s d hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; omega
          · exact inv.ordStart s d hr
        ordEnd := fun s d hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; omega
          · exact inv.ordEnd s d hr
        ordTail1 := fun s d hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; omega
          · exact inv.ordTail1 s d hr
        ordHead1 := fun s d ht hs => by
          dsimp [newR]; split_ifs <;> try omega
          exact inv.ordHead1 s d ht hs
        ordTail2 := fun s d ht hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact hS14
          · exact inv.ordTail2 s d ht hr
        memStart := fun s d => by rw [hFin]; exact inv.memStart s d
        memEnd := fun s d => by rw [hFin]; exact inv.memEnd s d
        memTail := fun s d => by rw [hFin]; exact inv.memTail s d
        memHead := fun s d => by
          rw [hFin]; dsimp [newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memHead s0 d0
          · simp only [if_neg h]; exact inv.memHead s d
        memSlot := fun s d => by rw [hFin]; exact inv.memSlot s d
        memOut0 := fun s d => by
          rw [hFin]; dsimp [newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memOut0 s0 d0
          · simp only [if_neg h]; exact inv.memOut0 s d
        memOut1 := fun s d ht => by
          rw [hFin]; dsimp [newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memOut1 s0 d0 ht
          · simp only [if_neg h]; exact inv.memOut1 s d ht
        routeLog := fun s d => by
          rw [hFin]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [newR, and_self, ↓reduceIte]
            have rl := inv.routeLog s0 d0
            have ⟨hW0Lt, hW0At⟩ := rl.atW0 (by omega)
            have ⟨hT1Lt, hT1Ord, hT1At⟩ := rl.atT1 (by omega)
            have ⟨hWT1Lt, hWT1Ord, hWT1At⟩ := rl.atWT1 (by omega)
            have ⟨hR0Lt, hR0Ord, hR0At⟩ := rl.atR0 (by omega)
            have ⟨hH1Lt, hH1Ord, hH1At⟩ := rl.atH1 (by omega)
            have ⟨hWH1Lt, hWH1Ord, hWH1At⟩ := rl.atWH1 ht0 (by omega)
            have ⟨hW1Lt, hW1Ord, hW1At⟩ := rl.atW1 ht0 (by omega)
            have ⟨hT2Lt, hT2Ord, hT2At⟩ := rl.atT2 ht0 hS14
            exact
              { iW0 := rl.iW0, iT1 := rl.iT1, iWT1 := rl.iWT1, iR0 := rl.iR0, iH1 := rl.iH1,
                iWH1 := rl.iWH1, iW1 := rl.iW1, iT2 := rl.iT2, iWT2 := c.history.length, iR1 := rl.iR1
                atW0 := fun _ => ⟨by simp; omega, by rw [getElem?_append_old hW0Lt]; exact hW0At⟩
                atT1 := fun _ => ⟨by simp; omega, hT1Ord, by rw [getElem?_append_old hT1Lt]; exact hT1At⟩
                atWT1 := fun _ => ⟨by simp; omega, hWT1Ord, by rw [getElem?_append_old hWT1Lt]; exact hWT1At⟩
                atR0 := fun _ => ⟨by simp; omega, hR0Ord, by rw [getElem?_append_old hR0Lt]; exact hR0At⟩
                atH1 := fun _ => ⟨by simp; omega, hH1Ord, by rw [getElem?_append_old hH1Lt]; exact hH1At⟩
                atWH1 := fun _ _ => ⟨by simp; omega, hWH1Ord, by rw [getElem?_append_old hWH1Lt]; exact hWH1At⟩
                atW1 := fun _ _ => ⟨by simp; omega, hW1Ord, by rw [getElem?_append_old hW1Lt]; exact hW1At⟩
                atT2 := fun _ _ => ⟨by simp; omega, hT2Ord, by rw [getElem?_append_old hT2Lt]; exact hT2At⟩
                atWT2 := fun _ _ => ⟨by simp, hT2Lt, getElem?_append_last _ _⟩
                atR1 := fun _ hr => by omega
                slotOnly := fun i y k m hy ha => by
                  rw [getElem?_append_singleton] at hy
                  split_ifs at hy with hi heq
                  · rcases rl.slotOnly i y k m hy ha with h1 | ⟨_, rfl⟩ | h3 | ⟨_, hr, _⟩
                    · exact Or.inl h1
                    · exact Or.inr (Or.inl ⟨by omega, rfl⟩)
                    · exact Or.inr (Or.inr (Or.inl h3))
                    · omega
                  · cases hy; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                    exact absurd ha.2.1.symm ((tailAddr_ne_other s0 d0).2.2.2.1 s0 d0)
                tailWriteOnly := fun i y k m hy ha hw => by
                  rw [getElem?_append_singleton] at hy
                  split_ifs at hy with hi heq
                  · exact rl.tailWriteOnly i y k m hy ha hw
                  · cases hy; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                    rcases ha with ⟨rfl, _⟩; cases hw
                headWriteOnly := fun i y k m hy ha hw => by
                  rw [getElem?_append_singleton] at hy
                  split_ifs at hy with hi heq
                  · rcases rl.headWriteOnly i y k m hy ha hw with ⟨_, rfl⟩ | ⟨_, hr, _⟩
                    · exact Or.inl ⟨by omega, rfl⟩
                    · omega
                  · cases hy; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                    rcases ha with ⟨rfl, _⟩; cases hw }
          · simp only [newR, if_neg h]
            exact routeLog_append_other (inv.routeLog s d)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (tailAddr_ne_other s0 d0).2.2.2.1 s d ha.2.1.symm)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha; rcases ha with ⟨rfl, _⟩; rfl)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha; rcases ha with ⟨rfl, _⟩; rfl)
        out0Before := fun s d hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · have hlt' : inv.rSt s d < 14 := by dsimp [newR] at hlt; by_cases h : s = s0 ∧ d = d0; exact (by rcases h with ⟨_, _⟩; subst s; subst d; simp only [and_self, ↓reduceIte] at hlt; omega); exact (by simp only [if_neg h] at hlt; exact hlt)
            exact inv.out0Before s d hlt' i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (tailAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm
        out1Before := fun s d ht hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · have hlt' : inv.rSt s d < 22 := by dsimp [newR] at hlt; by_cases h : s = s0 ∧ d = d0; exact (by rcases h with ⟨_, _⟩; subst s; subst d; simp only [and_self, ↓reduceIte] at hlt; omega); exact (by simp only [if_neg h] at hlt; exact hlt)
            exact inv.out1Before s d ht hlt' i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (tailAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm
        occClean := by
          rw [hFin]
          exact occClean_append_nonOut inv.occClean
            (fun p k m ha => by
              rw [access_issued_iff] at ha; simp [Event.accesses, sysAcq] at ha
              exact Or.inl ⟨.acquire, ha.2.2⟩)
            (fun s d k m =>
              ⟨fun ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (tailAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm,
               fun _ ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (tailAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm⟩) }
  · simp [recvCursor, hEq] at hCur
  · -- Stage 19: ld slotAddr .plain -> Stage 20 (only twoTokens; reads `tok1`, records `iR1`)
    simp [recvCursor, hEq] at hCur
    rcases hCur with ⟨rfl, rfl, rfl⟩
    have ht0 : (routeSpec s0 d0).twoTokens = Bool.true := by
      cases h : (routeSpec s0 d0).twoTokens
      · have := h1 h; omega
      · rfl
    obtain ⟨hFin, rfl⟩ := fireGroup_singleton_load hFg
    have hS14 : 14 ≤ inv.sSt s0 d0 := inv.ordTail2 s0 d0 ht0 (by omega)
    have hValSlot : readNatD (some (c.mem.cell (slotAddr s0.val d0.val))) = (routeSpec s0 d0).tok1 := by
      rw [inv.memSlot s0 d0, if_pos ⟨ht0, by omega⟩]
      simp [readNatD]
    let newR := fun s d => if s = s0 ∧ d = d0 then 20 else inv.rSt s d
    constructor
    refine
      { pendingEmpty := by rw [hFin]; exact inv.pendingEmpty
        sSt := inv.sSt, rSt := newR
        validS := inv.validS
        validR := fun s d => by
          dsimp [newR]; split_ifs with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact ⟨by omega, fun hf => by rw [ht0] at hf; cases hf⟩
          · exact inv.validR s d
        pcS := fun s d => by
          simp [Function.update_of_ne (senderGroup_ne_recvGroup s d d0 s0), inv.pcS s d]
        pcR := fun s d => by
          dsimp [newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp [recvCursor, hValSlot]
          · have hne : recvGroup d s ≠ recvGroup d0 s0 := fun heq => let ⟨hd, hs⟩ := recvGroup_inj heq; h ⟨hs, hd⟩
            simp [h, Function.update_of_ne hne, inv.pcR s d]
        pcOther := fun a hS hR => by
          simp [Function.update_of_ne (hR d0 s0), inv.pcOther a hS hR]
        ordStart := fun s d hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; omega
          · exact inv.ordStart s d hr
        ordEnd := fun s d hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; omega
          · exact inv.ordEnd s d hr
        ordTail1 := fun s d hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; omega
          · exact inv.ordTail1 s d hr
        ordHead1 := fun s d ht hs => by
          dsimp [newR]; split_ifs <;> try omega
          exact inv.ordHead1 s d ht hs
        ordTail2 := fun s d ht hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact hS14
          · exact inv.ordTail2 s d ht hr
        memStart := fun s d => by rw [hFin]; exact inv.memStart s d
        memEnd := fun s d => by rw [hFin]; exact inv.memEnd s d
        memTail := fun s d => by rw [hFin]; exact inv.memTail s d
        memHead := fun s d => by
          rw [hFin]; dsimp [newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memHead s0 d0
          · simp only [if_neg h]; exact inv.memHead s d
        memSlot := fun s d => by rw [hFin]; exact inv.memSlot s d
        memOut0 := fun s d => by
          rw [hFin]; dsimp [newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memOut0 s0 d0
          · simp only [if_neg h]; exact inv.memOut0 s d
        memOut1 := fun s d ht => by
          rw [hFin]; dsimp [newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memOut1 s0 d0 ht
          · simp only [if_neg h]; exact inv.memOut1 s d ht
        routeLog := fun s d => by
          rw [hFin]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [newR, and_self, ↓reduceIte]
            have rl := inv.routeLog s0 d0
            have ⟨hW0Lt, hW0At⟩ := rl.atW0 (by omega)
            have ⟨hT1Lt, hT1Ord, hT1At⟩ := rl.atT1 (by omega)
            have ⟨hWT1Lt, hWT1Ord, hWT1At⟩ := rl.atWT1 (by omega)
            have ⟨hR0Lt, hR0Ord, hR0At⟩ := rl.atR0 (by omega)
            have ⟨hH1Lt, hH1Ord, hH1At⟩ := rl.atH1 (by omega)
            have ⟨hWH1Lt, hWH1Ord, hWH1At⟩ := rl.atWH1 ht0 (by omega)
            have ⟨hW1Lt, hW1Ord, hW1At⟩ := rl.atW1 ht0 (by omega)
            have ⟨hT2Lt, hT2Ord, hT2At⟩ := rl.atT2 ht0 hS14
            have ⟨hWT2Lt, hWT2Ord, hWT2At⟩ := rl.atWT2 ht0 (by omega)
            exact
              { iW0 := rl.iW0, iT1 := rl.iT1, iWT1 := rl.iWT1, iR0 := rl.iR0, iH1 := rl.iH1,
                iWH1 := rl.iWH1, iW1 := rl.iW1, iT2 := rl.iT2, iWT2 := rl.iWT2, iR1 := c.history.length
                atW0 := fun _ => ⟨by simp; omega, by rw [getElem?_append_old hW0Lt]; exact hW0At⟩
                atT1 := fun _ => ⟨by simp; omega, hT1Ord, by rw [getElem?_append_old hT1Lt]; exact hT1At⟩
                atWT1 := fun _ => ⟨by simp; omega, hWT1Ord, by rw [getElem?_append_old hWT1Lt]; exact hWT1At⟩
                atR0 := fun _ => ⟨by simp; omega, hR0Ord, by rw [getElem?_append_old hR0Lt]; exact hR0At⟩
                atH1 := fun _ => ⟨by simp; omega, hH1Ord, by rw [getElem?_append_old hH1Lt]; exact hH1At⟩
                atWH1 := fun _ _ => ⟨by simp; omega, hWH1Ord, by rw [getElem?_append_old hWH1Lt]; exact hWH1At⟩
                atW1 := fun _ _ => ⟨by simp; omega, hW1Ord, by rw [getElem?_append_old hW1Lt]; exact hW1At⟩
                atT2 := fun _ _ => ⟨by simp; omega, hT2Ord, by rw [getElem?_append_old hT2Lt]; exact hT2At⟩
                atWT2 := fun _ _ => ⟨by simp; omega, hWT2Ord, by rw [getElem?_append_old hWT2Lt]; exact hWT2At⟩
                atR1 := fun _ _ => ⟨by simp, hWT2Lt, getElem?_append_last _ _⟩
                slotOnly := fun i y k m hy ha => by
                  rw [getElem?_append_singleton] at hy
                  split_ifs at hy with hi heq
                  · rcases rl.slotOnly i y k m hy ha with h1 | ⟨_, rfl⟩ | h3 | ⟨_, hr, _⟩
                    · exact Or.inl h1
                    · exact Or.inr (Or.inl ⟨by omega, rfl⟩)
                    · exact Or.inr (Or.inr (Or.inl h3))
                    · omega
                  · exact Or.inr (Or.inr (Or.inr ⟨ht0, by omega, heq⟩))
                tailWriteOnly := fun i y k m hy ha hw => by
                  rw [getElem?_append_singleton] at hy
                  split_ifs at hy with hi heq
                  · exact rl.tailWriteOnly i y k m hy ha hw
                  · cases hy; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                    rcases ha with ⟨rfl, _⟩; cases hw
                headWriteOnly := fun i y k m hy ha hw => by
                  rw [getElem?_append_singleton] at hy
                  split_ifs at hy with hi heq
                  · rcases rl.headWriteOnly i y k m hy ha hw with ⟨_, rfl⟩ | ⟨_, hr, _⟩
                    · exact Or.inl ⟨by omega, rfl⟩
                    · omega
                  · cases hy; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                    rcases ha with ⟨rfl, _⟩; cases hw }
          · simp only [newR, if_neg h]
            exact routeLog_append_other (inv.routeLog s d)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact h (slotAddr_inj ha.2.1))
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha; rcases ha with ⟨rfl, _⟩; rfl)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha; rcases ha with ⟨rfl, _⟩; rfl)
        out0Before := fun s d hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · have hlt' : inv.rSt s d < 14 := by dsimp [newR] at hlt; by_cases h : s = s0 ∧ d = d0; exact (by rcases h with ⟨_, _⟩; subst s; subst d; simp only [and_self, ↓reduceIte] at hlt; omega); exact (by simp only [if_neg h] at hlt; exact hlt)
            exact inv.out0Before s d hlt' i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (slotAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm
        out1Before := fun s d ht hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · have hlt' : inv.rSt s d < 22 := by dsimp [newR] at hlt; by_cases h : s = s0 ∧ d = d0; exact (by rcases h with ⟨_, _⟩; subst s; subst d; simp only [and_self, ↓reduceIte] at hlt; omega); exact (by simp only [if_neg h] at hlt; exact hlt)
            exact inv.out1Before s d ht hlt' i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (slotAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm
        occClean := by
          rw [hFin]
          exact occClean_append_nonOut inv.occClean
            (fun p k m ha => by
              rw [access_issued_iff] at ha; simp [Event.accesses] at ha
              exact Or.inr ⟨s0, d0, ha.2.1⟩)
            (fun s d k m =>
              ⟨fun ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (slotAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm,
               fun _ ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (slotAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm⟩) }
  · simp [recvCursor, hEq] at hCur
  · -- Stage 21: st (recvOut d0 (startVal + 1)) tok1 .plain -> Stage 22 (unique write!)
    simp [recvCursor, hEq] at hCur
    rcases hCur with ⟨rfl, rfl, rfl⟩
    have ht0 : (routeSpec s0 d0).twoTokens = Bool.true := by
      cases h : (routeSpec s0 d0).twoTokens
      · have := h1 h; omega
      · rfl
    obtain ⟨hFin, rfl⟩ := fireGroup_singleton_store hFg
    let newR := fun s d => if s = s0 ∧ d = d0 then 22 else inv.rSt s d
    constructor
    refine
      { pendingEmpty := by rw [hFin]; exact inv.pendingEmpty
        sSt := inv.sSt, rSt := newR
        validS := inv.validS
        validR := fun s d => by
          dsimp [newR]; split_ifs with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact ⟨by omega, fun hf => by rw [ht0] at hf; cases hf⟩
          · exact inv.validR s d
        pcS := fun s d => by
          simp [Function.update_of_ne (senderGroup_ne_recvGroup s d d0 s0), inv.pcS s d]
        pcR := fun s d => by
          dsimp [newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp [recvCursor]
          · have hne : recvGroup d s ≠ recvGroup d0 s0 := fun heq => let ⟨hd, hs⟩ := recvGroup_inj heq; h ⟨hs, hd⟩
            simp [h, Function.update_of_ne hne, inv.pcR s d]
        pcOther := fun a hS hR => by
          simp [Function.update_of_ne (hR d0 s0), inv.pcOther a hS hR]
        ordStart := fun s d hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact inv.ordStart s0 d0 (by omega)
          · exact inv.ordStart s d hr
        ordEnd := fun s d hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact inv.ordEnd s0 d0 (by omega)
          · exact inv.ordEnd s d hr
        ordTail1 := fun s d hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact inv.ordTail1 s0 d0 (by omega)
          · exact inv.ordTail1 s d hr
        ordHead1 := fun s d ht hs => by
          dsimp [newR]; split_ifs <;> try omega
          exact inv.ordHead1 s d ht hs
        ordTail2 := fun s d ht hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact inv.ordTail2 s0 d0 ht (by omega)
          · exact inv.ordTail2 s d ht hr
        memStart := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites]
          rw [DistState.cell_putCell_ne _ ((startOff_ne_other s d).2.2.2.2 d0.val _)]
          exact inv.memStart s d
        memEnd := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites]
          rw [DistState.cell_putCell_ne _ ((endOff_ne_other s d).2.2.2.2 d0.val _)]
          exact inv.memEnd s d
        memTail := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites]
          rw [DistState.cell_putCell_ne _ ((tailAddr_ne_other s d).2.2.2.2 d0.val _)]
          exact inv.memTail s d
        memHead := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newR]
          rw [DistState.cell_putCell_ne _ ((headAddr_ne_other s d).2.2.2.2 d0.val _)]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memHead s0 d0
          · simp only [if_neg h]; exact inv.memHead s d
        memSlot := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites]
          rw [DistState.cell_putCell_ne _ ((slotAddr_ne_other s d).2.2.2.2 d0.val _)]
          exact inv.memSlot s d
        memOut0 := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newR]
          rw [DistState.cell_putCell_ne _ (recvOut_disjoint_01 s d s0 d0 ht0)]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memOut0 s0 d0
          · simp only [if_neg h]; exact inv.memOut0 s d
        memOut1 := fun s d ht => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp [DistState.cell_putCell]
          · have hne : recvOut d.val ((routeSpec s d).startVal + 1) ≠
                recvOut d0.val ((routeSpec s0 d0).startVal + 1) :=
              fun heq => h (recvOut_disjoint_11 s d s0 d0 ht ht0 heq)
            simp [h, DistState.cell_putCell_ne _ hne, inv.memOut1 s d ht]
        routeLog := fun s d => by
          have rl : RouteLog s d final.history (inv.sSt s d) (inv.rSt s d) := by
            rw [hFin]; dsimp only
            exact routeLog_append_other (inv.routeLog s d)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (slotAddr_ne_other s d).2.2.2.2 d0.val _ ha.2.1)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact absurd ha.2.1 ((tailAddr_ne_other s d).2.2.2.2 d0.val _))
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact absurd ha.2.1 ((headAddr_ne_other s d).2.2.2.2 d0.val _))
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [newR, and_self, ↓reduceIte]
            exact
              { iW0 := rl.iW0, iT1 := rl.iT1, iWT1 := rl.iWT1, iR0 := rl.iR0, iH1 := rl.iH1,
                iWH1 := rl.iWH1, iW1 := rl.iW1, iT2 := rl.iT2, iWT2 := rl.iWT2, iR1 := rl.iR1
                atW0 := rl.atW0, atT1 := rl.atT1
                atWT1 := fun _ => rl.atWT1 (by omega)
                atR0 := fun _ => rl.atR0 (by omega)
                atH1 := fun _ => rl.atH1 (by omega)
                atWH1 := rl.atWH1, atW1 := rl.atW1, atT2 := rl.atT2
                atWT2 := fun ht _ => rl.atWT2 ht (by omega)
                atR1 := fun ht _ => rl.atR1 ht (by omega)
                slotOnly := fun i y k m hy ha => by
                  rcases rl.slotOnly i y k m hy ha with h1 | ⟨_, rfl⟩ | h3 | ⟨ht, _, rfl⟩
                  · exact Or.inl h1
                  · exact Or.inr (Or.inl ⟨by omega, rfl⟩)
                  · exact Or.inr (Or.inr (Or.inl h3))
                  · exact Or.inr (Or.inr (Or.inr ⟨ht, by omega, rfl⟩))
                tailWriteOnly := rl.tailWriteOnly
                headWriteOnly := fun i y k m hy ha hw => by
                  rcases rl.headWriteOnly i y k m hy ha hw with ⟨_, rfl⟩ | ⟨_, hr, _⟩
                  · exact Or.inl ⟨by omega, rfl⟩
                  · omega }
          · simp only [newR, if_neg h]; exact rl
        out0Before := fun s d hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · have hlt' : inv.rSt s d < 14 := by dsimp [newR] at hlt; by_cases h : s = s0 ∧ d = d0; exact (by rcases h with ⟨_, _⟩; subst s; subst d; simp only [and_self, ↓reduceIte] at hlt; omega); exact (by simp only [if_neg h] at hlt; exact hlt)
            exact inv.out0Before s d hlt' i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (recvOut_disjoint_01 s d s0 d0 ht0) ha.2.1
        out1Before := fun s d ht hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · have hlt' : inv.rSt s d < 22 := by dsimp [newR] at hlt; by_cases h : s = s0 ∧ d = d0; exact (by rcases h with ⟨_, _⟩; subst s; subst d; simp only [and_self, ↓reduceIte] at hlt; omega); exact (by simp only [if_neg h] at hlt; exact hlt)
            exact inv.out1Before s d ht hlt' i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            have ⟨hs, hd⟩ := recvOut_disjoint_11 s d s0 d0 ht ht0 ha.2.1
            subst hs; subst hd; simp [newR] at hlt
        occClean := by
          rw [hFin]
          intro i y p k m hy ha
          rw [getElem?_append_singleton] at hy
          split_ifs at hy with hi heq
          · rcases inv.occClean i y p k m hy ha with hSys | hSlot | ⟨s, d, ⟨hp, hUniq⟩ | ⟨ht, hp, hUniq⟩⟩
            · exact Or.inl hSys
            · exact Or.inr (Or.inl hSlot)
            · refine Or.inr (Or.inr ⟨s, d, Or.inl ⟨hp, fun j z k' m' hz haz => ?_⟩⟩)
              rw [getElem?_append_singleton] at hz
              split_ifs at hz with hj heqj
              · exact hUniq j z k' m' hz haz
              · cases hz; rw [access_issued_iff] at haz; simp [Event.accesses] at haz
                subst hp; exact absurd haz.2.1 (recvOut_disjoint_01 s d s0 d0 ht0)
            · refine Or.inr (Or.inr ⟨s, d, Or.inr ⟨ht, hp, fun j z k' m' hz haz => ?_⟩⟩)
              rw [getElem?_append_singleton] at hz
              split_ifs at hz with hj heqj
              · exact hUniq j z k' m' hz haz
              · cases hz; rw [access_issued_iff] at haz; simp [Event.accesses] at haz
                subst hp; have ⟨hs, hd⟩ := recvOut_disjoint_11 s d s0 d0 ht ht0 haz.2.1
                subst s; subst d
                exact absurd ha (inv.out1Before s0 d0 ht0 (by omega) i y k m hy)
          · cases hy; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            rcases ha with ⟨rfl, rfl, rfl⟩
            refine Or.inr (Or.inr ⟨s0, d0, Or.inr ⟨ht0, rfl, fun j z k' m' hz haz => ?_⟩⟩)
            rw [getElem?_append_singleton] at hz
            split_ifs at hz with hj heqj
            · exact absurd haz (inv.out1Before s0 d0 ht0 (by omega) j z k' m' hz)
            · omega }
  · simp [recvCursor, hEq] at hCur
  · -- Stage 23: st headAddr 2 sysRel -> Stage 24 (only twoTokens; `iT2 < c.history.length`)
    simp [recvCursor, hEq] at hCur
    rcases hCur with ⟨rfl, rfl, rfl⟩
    have ht0 : (routeSpec s0 d0).twoTokens = Bool.true := by
      cases h : (routeSpec s0 d0).twoTokens
      · have := h1 h; omega
      · rfl
    obtain ⟨hFin, rfl⟩ := fireGroup_singleton_store hFg
    let newR := fun s d => if s = s0 ∧ d = d0 then 24 else inv.rSt s d
    constructor
    refine
      { pendingEmpty := by rw [hFin]; exact inv.pendingEmpty
        sSt := inv.sSt, rSt := newR
        validS := inv.validS
        validR := fun s d => by
          dsimp [newR]; split_ifs with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact ⟨by omega, fun hf => by rw [ht0] at hf; cases hf⟩
          · exact inv.validR s d
        pcS := fun s d => by
          simp [Function.update_of_ne (senderGroup_ne_recvGroup s d d0 s0), inv.pcS s d]
        pcR := fun s d => by
          dsimp [newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp [recvCursor]
          · have hne : recvGroup d s ≠ recvGroup d0 s0 := fun heq => let ⟨hd, hs⟩ := recvGroup_inj heq; h ⟨hs, hd⟩
            simp [h, Function.update_of_ne hne, inv.pcR s d]
        pcOther := fun a hS hR => by
          simp [Function.update_of_ne (hR d0 s0), inv.pcOther a hS hR]
        ordStart := fun s d hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact inv.ordStart s0 d0 (by omega)
          · exact inv.ordStart s d hr
        ordEnd := fun s d hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact inv.ordEnd s0 d0 (by omega)
          · exact inv.ordEnd s d hr
        ordTail1 := fun s d hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact inv.ordTail1 s0 d0 (by omega)
          · exact inv.ordTail1 s d hr
        ordHead1 := fun s d ht hs => by
          dsimp [newR]; split_ifs <;> try omega
          exact inv.ordHead1 s d ht hs
        ordTail2 := fun s d ht hr => by
          dsimp [newR] at hr; split_ifs at hr with h
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; exact inv.ordTail2 s0 d0 ht (by omega)
          · exact inv.ordTail2 s d ht hr
        memStart := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites]
          rw [DistState.cell_putCell_ne _ ((headAddr_ne_other s0 d0).1 s d).symm]
          exact inv.memStart s d
        memEnd := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites]
          rw [DistState.cell_putCell_ne _ ((headAddr_ne_other s0 d0).2.1 s d).symm]
          exact inv.memEnd s d
        memTail := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites]
          rw [DistState.cell_putCell_ne _ ((headAddr_ne_other s0 d0).2.2.1 s d).symm]
          exact inv.memTail s d
        memHead := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newR]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp [DistState.cell_putCell, ht0]
          · have hne : headAddr s.val d.val ≠ headAddr s0.val d0.val := fun heq => h (headAddr_inj heq)
            simp [h, DistState.cell_putCell_ne _ hne, inv.memHead s d]
        memSlot := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites]
          rw [DistState.cell_putCell_ne _ ((headAddr_ne_other s0 d0).2.2.2.1 s d).symm]
          exact inv.memSlot s d
        memOut0 := fun s d => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newR]
          rw [DistState.cell_putCell_ne _ ((headAddr_ne_other s0 d0).2.2.2.2 d.val _).symm]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memOut0 s0 d0
          · simp only [if_neg h]; exact inv.memOut0 s d
        memOut1 := fun s d ht => by
          rw [hFin]; dsimp [twoRankDispatchLaunch, canonicalCellWrites, newR]
          rw [DistState.cell_putCell_ne _ ((headAddr_ne_other s0 d0).2.2.2.2 d.val _).symm]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [and_self, ↓reduceIte]; simpa [hEq] using inv.memOut1 s0 d0 ht
          · simp only [if_neg h]; exact inv.memOut1 s d ht
        routeLog := fun s d => by
          rw [hFin]
          by_cases h : s = s0 ∧ d = d0
          · rcases h with ⟨hEqS_, hEqD_⟩; subst s; subst d; simp only [newR, and_self, ↓reduceIte]
            have rl := inv.routeLog s0 d0
            have hS14 := inv.ordTail2 s0 d0 ht0 (by omega)
            have ⟨hW0Lt, hW0At⟩ := rl.atW0 (by omega)
            have ⟨hT1Lt, hT1Ord, hT1At⟩ := rl.atT1 (by omega)
            have ⟨hWT1Lt, hWT1Ord, hWT1At⟩ := rl.atWT1 (by omega)
            have ⟨hR0Lt, hR0Ord, hR0At⟩ := rl.atR0 (by omega)
            have ⟨hH1Lt, hH1Ord, hH1At⟩ := rl.atH1 (by omega)
            have ⟨hWH1Lt, hWH1Ord, hWH1At⟩ := rl.atWH1 ht0 (by omega)
            have ⟨hW1Lt, hW1Ord, hW1At⟩ := rl.atW1 ht0 (by omega)
            have ⟨hT2Lt, hT2Ord, hT2At⟩ := rl.atT2 ht0 hS14
            have ⟨hWT2Lt, hWT2Ord, hWT2At⟩ := rl.atWT2 ht0 (by omega)
            have ⟨hR1Lt, hR1Ord, hR1At⟩ := rl.atR1 ht0 (by omega)
            exact
              { iW0 := rl.iW0, iT1 := rl.iT1, iWT1 := rl.iWT1, iR0 := rl.iR0, iH1 := rl.iH1,
                iWH1 := rl.iWH1, iW1 := rl.iW1, iT2 := rl.iT2, iWT2 := rl.iWT2, iR1 := rl.iR1
                atW0 := fun _ => ⟨by simp; omega, by rw [getElem?_append_old hW0Lt]; exact hW0At⟩
                atT1 := fun _ => ⟨by simp; omega, hT1Ord, by rw [getElem?_append_old hT1Lt]; exact hT1At⟩
                atWT1 := fun _ => ⟨by simp; omega, hWT1Ord, by rw [getElem?_append_old hWT1Lt]; exact hWT1At⟩
                atR0 := fun _ => ⟨by simp; omega, hR0Ord, by rw [getElem?_append_old hR0Lt]; exact hR0At⟩
                atH1 := fun _ => ⟨by simp; omega, hH1Ord, by rw [getElem?_append_old hH1Lt]; exact hH1At⟩
                atWH1 := fun _ _ => ⟨by simp; omega, hWH1Ord, by rw [getElem?_append_old hWH1Lt]; exact hWH1At⟩
                atW1 := fun _ _ => ⟨by simp; omega, hW1Ord, by rw [getElem?_append_old hW1Lt]; exact hW1At⟩
                atT2 := fun _ _ => ⟨by simp; omega, hT2Ord, by rw [getElem?_append_old hT2Lt]; exact hT2At⟩
                atWT2 := fun _ _ => ⟨by simp; omega, hWT2Ord, by rw [getElem?_append_old hWT2Lt]; exact hWT2At⟩
                atR1 := fun _ _ => ⟨by simp; omega, hR1Ord, by rw [getElem?_append_old hR1Lt]; exact hR1At⟩
                slotOnly := fun i y k m hy ha => by
                  rw [getElem?_append_singleton] at hy
                  split_ifs at hy with hi heq
                  · rcases rl.slotOnly i y k m hy ha with h1 | ⟨_, rfl⟩ | h3 | ⟨ht, _, rfl⟩
                    · exact Or.inl h1
                    · exact Or.inr (Or.inl ⟨by omega, rfl⟩)
                    · exact Or.inr (Or.inr (Or.inl h3))
                    · exact Or.inr (Or.inr (Or.inr ⟨ht, by omega, rfl⟩))
                  · cases hy; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                    exact absurd ha.2.1.symm ((headAddr_ne_other s0 d0).2.2.2.1 s0 d0)
                tailWriteOnly := fun i y k m hy ha hw => by
                  rw [getElem?_append_singleton] at hy
                  split_ifs at hy with hi heq
                  · exact rl.tailWriteOnly i y k m hy ha hw
                  · cases hy; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                    exact absurd ha.2.1.symm ((headAddr_ne_other s0 d0).2.2.1 s0 d0)
                headWriteOnly := fun i y k m hy ha hw => by
                  rw [getElem?_append_singleton] at hy
                  split_ifs at hy with hi heq
                  · rcases rl.headWriteOnly i y k m hy ha hw with ⟨_, rfl⟩ | ⟨_, hr, _⟩
                    · exact Or.inl ⟨by omega, rfl⟩
                    · omega
                  · exact Or.inr ⟨ht0, by omega, by omega⟩ }
          · simp only [newR, if_neg h]
            exact routeLog_append_other (inv.routeLog s d)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (headAddr_ne_other s0 d0).2.2.2.1 s d ha.2.1.symm)
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact absurd ha.2.1.symm ((headAddr_ne_other s0 d0).2.2.1 s d))
              (fun k m ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact absurd (headAddr_inj ha.2.1) h)
        out0Before := fun s d hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · have hlt' : inv.rSt s d < 14 := by dsimp [newR] at hlt; by_cases h : s = s0 ∧ d = d0; exact (by rcases h with ⟨_, _⟩; subst s; subst d; simp only [and_self, ↓reduceIte] at hlt; omega); exact (by simp only [if_neg h] at hlt; exact hlt)
            exact inv.out0Before s d hlt' i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (headAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm
        out1Before := fun s d ht hlt i x k m hx ha => by
          rw [hFin, getElem?_append_singleton] at hx
          split_ifs at hx with hi heq
          · have hlt' : inv.rSt s d < 22 := by dsimp [newR] at hlt; by_cases h : s = s0 ∧ d = d0; exact (by rcases h with ⟨_, _⟩; subst s; subst d; simp only [and_self, ↓reduceIte] at hlt; omega); exact (by simp only [if_neg h] at hlt; exact hlt)
            exact inv.out1Before s d ht hlt' i x k m hx ha
          · cases hx; rw [access_issued_iff] at ha; simp [Event.accesses] at ha
            exact (headAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm
        occClean := by
          rw [hFin]
          exact occClean_append_nonOut inv.occClean
            (fun p k m ha => by
              rw [access_issued_iff] at ha; simp [Event.accesses, sysRel] at ha
              exact Or.inl ⟨.release, ha.2.2⟩)
            (fun s d k m =>
              ⟨fun ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (headAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm,
               fun _ ha => by
                rw [access_issued_iff] at ha; simp [Event.accesses] at ha
                exact (headAddr_ne_other s0 d0).2.2.2.2 d.val _ ha.2.1.symm⟩) }
  · simp [recvCursor, hEq] at hCur
  · simp [recvCursor, hEq] at hCur

private theorem dispatchInv_step {c c' : Config DispatchPC} {ch : Choice}
    (inv : DispatchInv c) (hs : step (twoRankDispatchLaunch repairedVariant) c ch c') :
    Nonempty (DispatchInv c') := by
  cases hs with
  | @segment a pc seg mem atPC hCode _ _ hRun =>
    subst hCode
    cases hRun
    by_cases hS : ∃ s d, a = senderGroup s d
    · rcases hS with ⟨s0, d0, rfl⟩
      exact dispatchInv_segment_sender inv s0 d0 pc atPC
    · by_cases hR' : ∃ d s, a = recvGroup d s
      · rcases hR' with ⟨d0, s0, rfl⟩
        exact dispatchInv_segment_recv inv d0 s0 pc atPC
      · have hNone := inv.pcOther a (fun s d h => hS ⟨s, d, h⟩) (fun d s h => hR' ⟨d, s, h⟩)
        rw [atPC] at hNone; cases hNone
  | @fire a h t k final values atPC owned events =>
    by_cases hS : ∃ s d, a = senderGroup s d
    · rcases hS with ⟨s0, d0, rfl⟩
      exact dispatchInv_fire_sender inv s0 d0 h t k final values atPC events
    · by_cases hR : ∃ d s, a = recvGroup d s
      · rcases hR with ⟨d0, s0, rfl⟩
        exact dispatchInv_fire_recv inv d0 s0 h t k final values atPC events
      · have hNone := inv.pcOther a (fun s d h => hS ⟨s, d, h⟩) (fun d s h => hR ⟨d, s, h⟩)
        rw [atPC] at hNone; cases hNone
  | @deliver pre post o _ _ hEq =>
    exfalso; rw [inv.pendingEmpty] at hEq; cases pre <;> cases hEq

private theorem dispatchInv_run {sched : Schedule} {f : Config DispatchPC}
    (hRun : Run (twoRankDispatchLaunch repairedVariant)
      ((twoRankDispatchLaunch repairedVariant).initial dispatchInit) sched f) :
    Nonempty (DispatchInv f) := by
  have hGo : ∀ {u w : Config DispatchPC} {cs : Schedule},
      Run (twoRankDispatchLaunch repairedVariant) u cs w → Nonempty (DispatchInv u) → Nonempty (DispatchInv w) := by
    intro u w cs hR hU
    induction hR with
    | nil => exact hU
    | cons hst _ ih =>
      obtain ⟨invU⟩ := hU
      exact ih (dispatchInv_step invU hst)
  exact hGo hRun ⟨dispatchInv_init⟩

/-! ## 8. Unconditional `DRF`, `¬ Fault`, `CanCompleteFromEveryPrefix`, `Completes`, `ImplementsAll` -/

private theorem hb_po {l : Launch DispatchPC} {h : History} {p : Addr} {i j : Nat}
    {x y : Occurrence} {a : Agent}
    (hlt : i < j) (hx : h[i]? = some x) (hy : h[j]? = some y)
    (hpx : x.program? = some a) (hpy : y.program? = some a) :
    HB l h p i j :=
  .single ⟨x, y, hx, hy, hlt, Or.inl ⟨a, hpx, hpy⟩⟩

private theorem syncEdge_sys_store_wait (p q : Addr) (a b : Agent) (n : Nat) :
    SyncEdge .global p
      (a, .access .store q sysRel)
      (b, .wait (.word q) .ge n sysAcq) := by
  refine ⟨.word q, sysRel, sysAcq, rfl, rfl, ?_⟩
  simp [Mode.Pairs, sysRel, sysAcq, Scope.covers]; exact ⟨rfl, rfl⟩

private theorem dispatchInv_hb_slot {c : Config DispatchPC} (inv : DispatchInv c) (s d : Fin 2) :
    let rl := inv.routeLog s d
    (12 ≤ inv.rSt s d →
      HB (twoRankDispatchLaunch repairedVariant) c.history (slotAddr s.val d.val) rl.iW0 rl.iR0) ∧
    ((routeSpec s d).twoTokens = Bool.true → 12 ≤ inv.sSt s d →
      HB (twoRankDispatchLaunch repairedVariant) c.history (slotAddr s.val d.val) rl.iR0 rl.iW1) ∧
    ((routeSpec s d).twoTokens = Bool.true → 20 ≤ inv.rSt s d →
      HB (twoRankDispatchLaunch repairedVariant) c.history (slotAddr s.val d.val) rl.iW1 rl.iR1) := by
  dsimp only
  set rl := inv.routeLog s d
  refine ⟨?_, ?_, ?_⟩
  · intro hr12
    have hs8 := inv.ordTail1 s d (by omega)
    have ⟨_, hW0At⟩ := rl.atW0 (by omega)
    have ⟨_, hT1Ord, hT1At⟩ := rl.atT1 hs8
    have ⟨_, hWT1Ord, hWT1At⟩ := rl.atWT1 (by omega)
    have ⟨_, hR0Ord, hR0At⟩ := rl.atR0 hr12
    have hPO1 := hb_po (l := twoRankDispatchLaunch repairedVariant) (p := slotAddr s.val d.val)
      hT1Ord hW0At hT1At rfl rfl
    have hRF : ReadsFrom c.history rl.iT1 rl.iWT1 (.word (tailAddr s.val d.val)) := by
      refine ⟨hWT1Ord, fun k x hlt1 hlt2 hkx => ?_, by simp [Counter.IsBarrier]⟩
      intro ak m ha hw
      rcases rl.tailWriteOnly k x ak m hkx ha hw with ⟨_, rfl⟩ | ⟨ht, hs14, rfl⟩
      · omega
      · have hR16 := inv.ordHead1 s d ht (by omega)
        have ⟨_, hH1Ord, _⟩ := rl.atH1 hR16
        have ⟨_, hWH1Ord, _⟩ := rl.atWH1 ht (by omega)
        have ⟨_, hW1Ord, _⟩ := rl.atW1 ht (by omega)
        have ⟨_, hT2Ord, _⟩ := rl.atT2 ht hs14
        omega
    have hSync : HB (twoRankDispatchLaunch repairedVariant) c.history (slotAddr s.val d.val)
        rl.iT1 rl.iWT1 :=
      SyncEdge.hb_of_readsFrom
        (syncEdge_sys_store_wait (slotAddr s.val d.val) (tailAddr s.val d.val) (senderGroup s d) (recvGroup d s) 1)
        (by rw [hT1At]; rfl) (by rw [hWT1At]; rfl) rfl hRF
    have hPO2 := hb_po (l := twoRankDispatchLaunch repairedVariant) (p := slotAddr s.val d.val)
      hR0Ord hWT1At hR0At rfl rfl
    exact hPO1.trans (hSync.trans hPO2)
  · intro ht hs12
    have hr16 := inv.ordHead1 s d ht (by omega)
    have ⟨_, hR0Ord, hR0At⟩ := rl.atR0 (by omega)
    have ⟨_, hH1Ord, hH1At⟩ := rl.atH1 hr16
    have ⟨_, hWH1Ord, hWH1At⟩ := rl.atWH1 ht (by omega)
    have ⟨_, hW1Ord, hW1At⟩ := rl.atW1 ht hs12
    have hPO1 := hb_po (l := twoRankDispatchLaunch repairedVariant) (p := slotAddr s.val d.val)
      hH1Ord hR0At hH1At rfl rfl
    have hRF : ReadsFrom c.history rl.iH1 rl.iWH1 (.word (headAddr s.val d.val)) := by
      refine ⟨hWH1Ord, fun k x hlt1 hlt2 hkx => ?_, by simp [Counter.IsBarrier]⟩
      intro ak m ha hw
      rcases rl.headWriteOnly k x ak m hkx ha hw with ⟨_, rfl⟩ | ⟨_, hr24, hT2lt⟩
      · omega
      · have hs14 := inv.ordTail2 s d ht (by omega)
        have ⟨_, hT2Ord, _⟩ := rl.atT2 ht hs14
        omega
    have hSync : HB (twoRankDispatchLaunch repairedVariant) c.history (slotAddr s.val d.val)
        rl.iH1 rl.iWH1 :=
      SyncEdge.hb_of_readsFrom
        (syncEdge_sys_store_wait (slotAddr s.val d.val) (headAddr s.val d.val) (recvGroup d s) (senderGroup s d) 1)
        (by rw [hH1At]; rfl) (by rw [hWH1At]; rfl) rfl hRF
    have hPO2 := hb_po (l := twoRankDispatchLaunch repairedVariant) (p := slotAddr s.val d.val)
      hW1Ord hWH1At hW1At rfl rfl
    exact hPO1.trans (hSync.trans hPO2)
  · intro ht hr20
    have hs14 := inv.ordTail2 s d ht (by omega)
    have ⟨_, hW1Ord, hW1At⟩ := rl.atW1 ht (by omega)
    have ⟨_, hT2Ord, hT2At⟩ := rl.atT2 ht hs14
    have ⟨_, hWT2Ord, hWT2At⟩ := rl.atWT2 ht (by omega)
    have ⟨_, hR1Ord, hR1At⟩ := rl.atR1 ht hr20
    have hPO1 := hb_po (l := twoRankDispatchLaunch repairedVariant) (p := slotAddr s.val d.val)
      hT2Ord hW1At hT2At rfl rfl
    have hRF : ReadsFrom c.history rl.iT2 rl.iWT2 (.word (tailAddr s.val d.val)) := by
      refine ⟨hWT2Ord, fun k x hlt1 hlt2 hkx => ?_, by simp [Counter.IsBarrier]⟩
      intro ak m ha hw
      rcases rl.tailWriteOnly k x ak m hkx ha hw with ⟨_, rfl⟩ | ⟨_, _, rfl⟩
      · have hr16 := inv.ordHead1 s d ht (by omega)
        have ⟨_, hWT1Ord, _⟩ := rl.atWT1 (by omega)
        have ⟨_, hR0Ord, _⟩ := rl.atR0 (by omega)
        have ⟨_, hH1Ord, _⟩ := rl.atH1 hr16
        have ⟨_, hWH1Ord, _⟩ := rl.atWH1 ht (by omega)
        omega
      · omega
    have hSync : HB (twoRankDispatchLaunch repairedVariant) c.history (slotAddr s.val d.val)
        rl.iT2 rl.iWT2 :=
      SyncEdge.hb_of_readsFrom
        (syncEdge_sys_store_wait (slotAddr s.val d.val) (tailAddr s.val d.val) (senderGroup s d) (recvGroup d s) 2)
        (by rw [hT2At]; rfl) (by rw [hWT2At]; rfl) rfl hRF
    have hPO2 := hb_po (l := twoRankDispatchLaunch repairedVariant) (p := slotAddr s.val d.val)
      hR1Ord hWT2At hR1At rfl rfl
    exact hPO1.trans (hSync.trans hPO2)

private theorem dispatchInv_noDataRace {c : Config DispatchPC} (inv : DispatchInv c) :
    ¬ DataRace (twoRankDispatchLaunch repairedVariant) c.history := by
  rintro ⟨i, j, x, y, p, k, k', m, m', hlt, hi, hj, hax, hay, -, hNotAtom, hNotHB⟩
  rcases inv.occClean i x p k m hi hax with ⟨o1, rfl⟩ | ⟨s, d, rfl⟩ | ⟨s, d, ⟨rfl, hUniq⟩ | ⟨_, rfl, hUniq⟩⟩
  · -- `x` is `.atomic .sys o1`; `y` must also be `.atomic .sys o2` (same address `p`)
    rcases inv.occClean j y p k' m' hj hay with ⟨o2, rfl⟩ | ⟨s, d, rfl⟩ | ⟨s, d, ⟨rfl, hUniq⟩ | ⟨_, rfl, hUniq⟩⟩
    · exact hNotAtom (by simp [Mode.AtomicFor, Scope.covers])
    · -- `slotAddr` is only ever accessed with `.plain`, contradiction via `slotOnly`
      set rl := inv.routeLog s d
      rcases rl.slotOnly i x k (.atomic .sys o1) hi hax with ⟨hs, rfl⟩ | ⟨hr, rfl⟩ | ⟨ht, hs, rfl⟩ | ⟨ht, hr, rfl⟩
      · have ⟨_, hAt⟩ := rl.atW0 hs; rw [hAt] at hi; cases hi; rw [access_issued_iff] at hax; simp [stNat, Event.accesses] at hax
      · have ⟨_, _, hAt⟩ := rl.atR0 hr; rw [hAt] at hi; cases hi; rw [access_issued_iff] at hax; simp [ldCell, Event.accesses] at hax
      · have ⟨_, _, hAt⟩ := rl.atW1 ht hs; rw [hAt] at hi; cases hi; rw [access_issued_iff] at hax; simp [stNat, Event.accesses] at hax
      · have ⟨_, _, hAt⟩ := rl.atR1 ht hr; rw [hAt] at hi; cases hi; rw [access_issued_iff] at hax; simp [ldCell, Event.accesses] at hax
    · have := hUniq i x k (.atomic .sys o1) hi hax; omega
    · have := hUniq i x k (.atomic .sys o1) hi hax; omega
  · -- Both `i` and `j` access `slotAddr s d`: total HB chain `iW0 <HB iR0 <HB iW1 <HB iR1`
    have ⟨h01, h12, h23⟩ := dispatchInv_hb_slot inv s d
    rcases (inv.routeLog s d).slotOnly i x k m hi hax with ⟨hs1, rfl⟩ | ⟨hr1, rfl⟩ | ⟨ht1, hs1, rfl⟩ | ⟨ht1, hr1, rfl⟩ <;>
    rcases (inv.routeLog s d).slotOnly j y k' m' hj hay with ⟨hs2, rfl⟩ | ⟨hr2, rfl⟩ | ⟨ht2, hs2, rfl⟩ | ⟨ht2, hr2, rfl⟩
    · omega
    · exact hNotHB (h01 hr2)
    · exact hNotHB ((h01 (by have := inv.ordHead1 s d ht2 (by omega); omega)).trans (h12 ht2 hs2))
    · exact hNotHB ((h01 (by omega)).trans ((h12 ht2 (by have := inv.ordTail2 s d ht2 (by omega); omega)).trans (h23 ht2 hr2)))
    · have := (h01 hr1).lt; omega
    · omega
    · exact hNotHB (h12 ht2 hs2)
    · exact hNotHB ((h12 ht2 (by have := inv.ordTail2 s d ht2 (by omega); omega)).trans (h23 ht2 hr2))
    · have := ((h01 (by have := inv.ordHead1 s d ht1 (by omega); omega)).trans (h12 ht1 hs1)).lt; omega
    · have := (h12 ht1 hs1).lt; omega
    · omega
    · exact hNotHB (h23 ht2 hr2)
    · have := ((h01 (by omega)).trans ((h12 ht1 (by have := inv.ordTail2 s d ht1 (by omega); omega)).trans (h23 ht1 hr1))).lt; omega
    · have := ((h12 ht1 (by have := inv.ordTail2 s d ht1 (by omega); omega)).trans (h23 ht1 hr1)).lt; omega
    · have := (h23 ht1 hr1).lt; omega
    · omega
  · have := hUniq j y k' m' hj hay; omega
  · have := hUniq j y k' m' hj hay; omega

/-- **Unconditional `DRF`:** every reachable run of `twoRankDispatchLaunch repairedVariant`
from `dispatchInit` is data-race-free (zero `CountingEdge`s, pure `sys`-scope release/acquire). -/
theorem twoRankDispatch_drf : DRF (twoRankDispatchLaunch repairedVariant) dispatchInit := by
  intro _ _ hRun
  obtain ⟨inv⟩ := dispatchInv_run hRun
  exact dispatchInv_noDataRace inv

-- Helpers to construct single `step` transitions on `repairedVariant`
private theorem not_inFlight_of_pending_empty {c : Config DispatchPC}
    (_hp : c.pending = []) (hNoInit : ∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t))
    (p : Addr) : ¬ InFlight c.trace p := by
  rintro ⟨t, hpos, _⟩
  have hZero : c.trace.countP (fun x => decide (x.2 = .initiate t)) = 0 := by
    rw [List.countP_eq_zero]
    intro ae hae
    obtain ⟨occ, hOcc, hEv⟩ := List.mem_filterMap.mp hae
    simp only [decide_eq_true_eq]
    intro heq
    exact hNoInit occ hOcc ae.1 t (by rw [hEv, ← heq])
  unfold Transfer.pending at hpos
  omega

private theorem no_init_in_dispatchInv {v : DispatchVariant} {s : DistState}
    {sched : Schedule} {c : Config DispatchPC}
    (hRun : Run (twoRankDispatchLaunch v) ((twoRankDispatchLaunch v).initial s) sched c) :
    ∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
  have hGo : ∀ {u w : Config DispatchPC} {cs : Schedule},
      Run (twoRankDispatchLaunch v) u cs w → SoundInv v u →
      (∀ x ∈ u.history, ∀ a t, x.event? ≠ some (a, .initiate t)) →
      (∀ x ∈ w.history, ∀ a t, x.event? ≠ some (a, .initiate t)) := by
    intro u w cs hR hU hI
    induction hR with
    | nil => exact hI
    | cons hst _ ih =>
      apply ih (soundInv_step hU hst)
      cases hst with
      | segment =>
        intro x hx a t hev
        rw [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hI x hx a t hev
        · cases hev
      | @fire b h t' k final vals atPC _ events =>
        obtain ⟨rfl, _, _, _, _, hNoInit⟩ := hU.2.1 b h t' k atPC
        cases events with
        | @cons _ _ mem pend _ _ _ _ _ _ _ f1 frest =>
          cases frest
          intro x hx a tr hev
          rw [List.mem_append, List.mem_singleton] at hx
          rcases hx with hx | rfl
          · exact hI x hx a tr hev
          · simp [Occurrence.event?] at hev
            exact hNoInit ⟨tr, hev.2⟩
      | @deliver pre _ _ _ _ hEq =>
        rw [hU.1] at hEq; cases pre <;> cases hEq
  exact hGo hRun (soundInv_init v s) (fun _ hx => by cases hx)

private theorem not_pendingFence_of_empty {m : Machine} (hp : m.pending = []) (x : Emission) :
    ¬ PendingFence m x := by
  simp [PendingFence, hp]

private theorem accessible_repaired (a : Agent) (p : Addr) (hGlob : ∃ r, p.space = .global r) :
    AccessibleAt (twoRankDispatchLaunch repairedVariant).symm a p := by
  obtain ⟨r, hr⟩ := hGlob
  simp [AccessibleAt, Accessible, hr, twoRankDispatchLaunch, repairedVariant]

private theorem step_segment_of_ready {v : DispatchVariant} {c : Config DispatchPC}
    {a : Agent} {pc : DispatchPC} (hAt : c.pc a = some (.ready pc)) :
    step (twoRankDispatchLaunch v) c (.agent a)
      { c with
        history := c.history ++ [.segment a ∅ ∅]
        pc := Function.update c.pc a (((dispatchProgram v a).next pc c.mem).cursor) } :=
  step.segment hAt rfl rfl (fun _ hp => by simp [twoRankDispatchLaunch, dispatchProgram] at hp) rfl

private theorem step_fire_store {c : Config DispatchPC} (hp : c.pending = [])
    (hNoInit : ∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t))
    {a : Agent} {p : Addr} {r : Nat} (hGlob : p.space = .global r)
    {md : Mode} {n : Nat} {k : List (Option MemCell) → DispatchPC}
    (hAt : c.pc a = some (.waiting (stNat a p md n) [] k)) :
    step (twoRankDispatchLaunch repairedVariant) c (.agent a)
      { mem := c.mem.putCell p (.of .nat n)
        history := c.history ++ [.issued a (stNat a p md n)]
        pending := c.pending
        pc := Function.update c.pc a (some (.ready (k [none]))) } := by
  refine step.fire hAt (fun x hx => by simp at hx; subst hx; exact agent_within_refl a) ?_
  refine FireGroup.cons
    (fun _ q _ hq => by simp [stNat, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact accessible_repaired a q ⟨r, hGlob⟩)
    (fun _ q _ hq => by simp [stNat, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact not_inFlight_of_pending_empty hp hNoInit q)
    (not_pendingFence_of_empty hp _)
    (Fire.store a p md (.of .nat n))
    (FireGroup.nil _)

private theorem step_fire_load {c : Config DispatchPC} (hp : c.pending = [])
    (hNoInit : ∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t))
    {a : Agent} {p : Addr} {r : Nat} (hGlob : p.space = .global r)
    {md : Mode} {k : List (Option MemCell) → DispatchPC}
    (hAt : c.pc a = some (.waiting (ldCell a p md) [] k)) :
    step (twoRankDispatchLaunch repairedVariant) c (.agent a)
      { mem := c.mem
        history := c.history ++ [.issued a (ldCell a p md)]
        pending := c.pending
        pc := Function.update c.pc a (some (.ready (k [some (c.mem.cell p)]))) } := by
  refine step.fire hAt (fun x hx => by simp at hx; subst hx; exact agent_within_refl a) ?_
  refine FireGroup.cons
    (fun _ q _ hq => by simp [ldCell, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact accessible_repaired a q ⟨r, hGlob⟩)
    (fun _ q _ hq => by simp [ldCell, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact not_inFlight_of_pending_empty hp hNoInit q)
    (not_pendingFence_of_empty hp _)
    (Fire.load a p md)
    (FireGroup.nil _)

private theorem step_fire_wait {c : Config DispatchPC} (hp : c.pending = [])
    (hNoInit : ∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t))
    {a : Agent} {p : Addr} {r : Nat} (hGlob : p.space = .global r)
    {cmp : Cmp} {n old : Nat} {md : Mode} {k : List (Option MemCell) → DispatchPC}
    (hAt : c.pc a = some (.waiting ⟨a, .wait (.word p) cmp n md, .noValue⟩ [] k))
    (hRead : (c.mem.cell p).readAs .nat = some old) (hHolds : cmp.holds old n) :
    step (twoRankDispatchLaunch repairedVariant) c (.agent a)
      { mem := c.mem
        history := c.history ++ [.issued a ⟨a, .wait (.word p) cmp n md, .noValue⟩]
        pending := c.pending
        pc := Function.update c.pc a (some (.ready (k [some (.of .nat old)]))) } := by
  refine step.fire hAt (fun x hx => by simp at hx; subst hx; exact agent_within_refl a) ?_
  refine FireGroup.cons
    (fun _ q _ hq => by simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact accessible_repaired a q ⟨r, hGlob⟩)
    (fun _ q _ hq => by simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact not_inFlight_of_pending_empty hp hNoInit q)
    (not_pendingFence_of_empty hp _)
    (Fire.wait a (.word p) cmp n md old hRead hHolds)
    (FireGroup.nil _)

private theorem blockedGroup_wait {c : Config DispatchPC} (hp : c.pending = [])
    (hNoInit : ∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t))
    {a : Agent} {p : Addr} {r : Nat} (hGlob : p.space = .global r)
    {cmp : Cmp} {n old : Nat} {md : Mode}
    (hRead : (c.mem.cell p).readAs .nat = some old) (hNot : ¬ cmp.holds old n) :
    BlockedGroup (twoRankDispatchLaunch repairedVariant) a c.toMachine
      [⟨a, .wait (.word p) cmp n md, .noValue⟩] := by
  refine ⟨[], ⟨a, .wait (.word p) cmp n md, .noValue⟩, [], c.toMachine, [], rfl, FireGroup.nil _,
    fun _ q _ hq => by simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact accessible_repaired a q ⟨r, hGlob⟩,
    fun _ q _ hq => by simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact not_inFlight_of_pending_empty hp hNoInit q,
    Or.inr ⟨.word p, cmp, n, md, old, rfl, rfl, hRead, hNot⟩⟩

/-- **Unconditional fault freedom:** no reachable configuration of
`twoRankDispatchLaunch repairedVariant` from `dispatchInit` is faulty. -/
theorem twoRankDispatch_noFault :
    ∀ sched f, Run (twoRankDispatchLaunch repairedVariant)
      ((twoRankDispatchLaunch repairedVariant).initial dispatchInit) sched f →
      ¬ Fault (twoRankDispatchLaunch repairedVariant) f := by
  intro sched f hRun hFault
  obtain ⟨inv⟩ := dispatchInv_run hRun
  have hNoInit := no_init_in_dispatchInv hRun
  rcases hFault with ⟨a, cur, hAt, hNoStep, hKind⟩ | ⟨o, ho, _⟩
  · cases cur with
    | ready pc =>
      exact hNoStep ⟨_, step_segment_of_ready hAt⟩
    | waiting h t k =>
      -- Identify whether `a` is a sender or receiver warp group
      by_cases hS : ∃ s d, a = senderGroup s d
      · rcases hS with ⟨s, d, rfl⟩
        have hCur := inv.pcS s d; rw [hAt] at hCur
        have hle := (inv.validS s d).1
        rcases hEq : inv.sSt s d with _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _
        · simp [senderCursor, hEq] at hCur
        · simp [senderCursor, hEq] at hCur; rcases hCur with ⟨rfl, rfl, rfl⟩
          exact hNoStep ⟨_, step_fire_store inv.pendingEmpty hNoInit (r := d.val) rfl hAt⟩
        · simp [senderCursor, hEq] at hCur
        · simp [senderCursor, hEq] at hCur; rcases hCur with ⟨rfl, rfl, rfl⟩
          exact hNoStep ⟨_, step_fire_store inv.pendingEmpty hNoInit (r := d.val) rfl hAt⟩
        · simp [senderCursor, hEq] at hCur
        · simp [senderCursor, hEq] at hCur; rcases hCur with ⟨rfl, rfl, rfl⟩
          exact hNoStep ⟨_, step_fire_store inv.pendingEmpty hNoInit (r := d.val) rfl hAt⟩
        · simp [senderCursor, hEq] at hCur
        · simp [senderCursor, hEq] at hCur; rcases hCur with ⟨rfl, rfl, rfl⟩
          exact hNoStep ⟨_, step_fire_store inv.pendingEmpty hNoInit (r := d.val) rfl hAt⟩
        · simp [senderCursor, hEq] at hCur
        · -- Stage 9: waitGe headAddr 1
          simp [senderCursor, hEq] at hCur; rcases hCur with ⟨rfl, rfl, rfl⟩
          have hm := inv.memHead s d
          by_cases h16 : 16 ≤ inv.rSt s d
          · split_ifs at hm
            · exact hNoStep ⟨_, step_fire_wait inv.pendingEmpty hNoInit (r := d.val) rfl hAt (by rw [hm]; rfl) (by decide)⟩
            · exact hNoStep ⟨_, step_fire_wait inv.pendingEmpty hNoInit (r := d.val) rfl hAt (by rw [hm]; rfl) (by decide)⟩
          · have hlt24 : ¬ ((routeSpec s d).twoTokens = Bool.true ∧ 24 ≤ inv.rSt s d) := fun hc => h16 (by omega)
            rw [if_neg hlt24, if_neg h16] at hm
            exact hKind ⟨fun x hx => by simp at hx; subst hx; exact agent_within_refl _,
              blockedGroup_wait inv.pendingEmpty hNoInit (r := d.val) rfl (by rw [hm]; rfl) (by decide)⟩
        · simp [senderCursor, hEq] at hCur
        · simp [senderCursor, hEq] at hCur; rcases hCur with ⟨rfl, rfl, rfl⟩
          exact hNoStep ⟨_, step_fire_store inv.pendingEmpty hNoInit (r := d.val) rfl hAt⟩
        · simp [senderCursor, hEq] at hCur
        · simp [senderCursor, hEq] at hCur; rcases hCur with ⟨rfl, rfl, rfl⟩
          exact hNoStep ⟨_, step_fire_store inv.pendingEmpty hNoInit (r := d.val) rfl hAt⟩
        · simp [senderCursor, hEq] at hCur
        · simp [senderCursor, hEq] at hCur
      · by_cases hR : ∃ d s, a = recvGroup d s
        · rcases hR with ⟨d, s, rfl⟩
          have hCur := inv.pcR s d; rw [hAt] at hCur
          have hle := (inv.validR s d).1
          rcases hEq : inv.rSt s d with _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _
          · simp [recvCursor, hEq] at hCur
          · -- Stage 1: waitNeZero startOff
            simp [recvCursor, hEq] at hCur; rcases hCur with ⟨rfl, rfl, rfl⟩
            have hm := inv.memStart s d
            by_cases h2 : 2 ≤ inv.sSt s d
            · rw [if_pos h2] at hm
              exact hNoStep ⟨_, step_fire_wait inv.pendingEmpty hNoInit (r := d.val) rfl hAt (by rw [hm]; rfl)
                (by simp [Cmp.holds, encodeOffset])⟩
            · rw [if_neg h2] at hm
              exact hKind ⟨fun x hx => by simp at hx; subst hx; exact agent_within_refl _,
                blockedGroup_wait inv.pendingEmpty hNoInit (r := d.val) rfl (by rw [hm]; rfl) (by decide)⟩
          · simp [recvCursor, hEq] at hCur
          · simp [recvCursor, hEq] at hCur; rcases hCur with ⟨rfl, rfl, rfl⟩
            exact hNoStep ⟨_, step_fire_load inv.pendingEmpty hNoInit (r := d.val) rfl hAt⟩
          · simp [recvCursor, hEq] at hCur
          · -- Stage 5: waitNeZero endOff
            simp [recvCursor, hEq] at hCur; rcases hCur with ⟨rfl, rfl, rfl⟩
            have hm := inv.memEnd s d
            by_cases h4 : 4 ≤ inv.sSt s d
            · rw [if_pos h4] at hm
              exact hNoStep ⟨_, step_fire_wait inv.pendingEmpty hNoInit (r := d.val) rfl hAt (by rw [hm]; rfl)
                (by simp [Cmp.holds, encodeOffset])⟩
            · rw [if_neg h4] at hm
              exact hKind ⟨fun x hx => by simp at hx; subst hx; exact agent_within_refl _,
                blockedGroup_wait inv.pendingEmpty hNoInit (r := d.val) rfl (by rw [hm]; rfl) (by decide)⟩
          · simp [recvCursor, hEq] at hCur
          · simp [recvCursor, hEq] at hCur; rcases hCur with ⟨rfl, rfl, rfl⟩
            exact hNoStep ⟨_, step_fire_load inv.pendingEmpty hNoInit (r := d.val) rfl hAt⟩
          · simp [recvCursor, hEq] at hCur
          · -- Stage 9: waitGe tailAddr 1
            simp [recvCursor, hEq] at hCur; rcases hCur with ⟨rfl, rfl, rfl⟩
            have hm := inv.memTail s d
            by_cases h8 : 8 ≤ inv.sSt s d
            · split_ifs at hm
              · exact hNoStep ⟨_, step_fire_wait inv.pendingEmpty hNoInit (r := d.val) rfl hAt (by rw [hm]; rfl) (by decide)⟩
              · exact hNoStep ⟨_, step_fire_wait inv.pendingEmpty hNoInit (r := d.val) rfl hAt (by rw [hm]; rfl) (by decide)⟩
            · have hlt14 : ¬ ((routeSpec s d).twoTokens = Bool.true ∧ 14 ≤ inv.sSt s d) := fun hc => h8 (by omega)
              rw [if_neg hlt14, if_neg h8] at hm
              exact hKind ⟨fun x hx => by simp at hx; subst hx; exact agent_within_refl _,
                blockedGroup_wait inv.pendingEmpty hNoInit (r := d.val) rfl (by rw [hm]; rfl) (by decide)⟩
          · simp [recvCursor, hEq] at hCur
          · simp [recvCursor, hEq] at hCur; rcases hCur with ⟨rfl, rfl, rfl⟩
            exact hNoStep ⟨_, step_fire_load inv.pendingEmpty hNoInit (r := d.val) rfl hAt⟩
          · simp [recvCursor, hEq] at hCur
          · simp [recvCursor, hEq] at hCur; rcases hCur with ⟨rfl, rfl, rfl⟩
            exact hNoStep ⟨_, step_fire_store inv.pendingEmpty hNoInit (r := d.val) rfl hAt⟩
          · simp [recvCursor, hEq] at hCur
          · simp [recvCursor, hEq] at hCur; rcases hCur with ⟨rfl, rfl, rfl⟩
            exact hNoStep ⟨_, step_fire_store inv.pendingEmpty hNoInit (r := d.val) rfl hAt⟩
          · simp [recvCursor, hEq] at hCur
          · -- Stage 17: waitGe tailAddr 2
            simp [recvCursor, hEq] at hCur; rcases hCur with ⟨rfl, rfl, rfl⟩
            have ht0 : (routeSpec s d).twoTokens = Bool.true := by
              cases h : (routeSpec s d).twoTokens
              · have := (inv.validR s d).2 h; omega
              · rfl
            have hm := inv.memTail s d
            by_cases h14 : 14 ≤ inv.sSt s d
            · rw [if_pos ⟨ht0, h14⟩] at hm
              exact hNoStep ⟨_, step_fire_wait inv.pendingEmpty hNoInit (r := d.val) rfl hAt (by rw [hm]; rfl) (by decide)⟩
            · rw [if_neg (fun hc => h14 hc.2)] at hm
              split_ifs at hm <;>
                exact hKind ⟨fun x hx => by simp at hx; subst hx; exact agent_within_refl _,
                  blockedGroup_wait inv.pendingEmpty hNoInit (r := d.val) rfl (by rw [hm]; rfl) (by decide)⟩
          · simp [recvCursor, hEq] at hCur
          · simp [recvCursor, hEq] at hCur; rcases hCur with ⟨rfl, rfl, rfl⟩
            exact hNoStep ⟨_, step_fire_load inv.pendingEmpty hNoInit (r := d.val) rfl hAt⟩
          · simp [recvCursor, hEq] at hCur
          · simp [recvCursor, hEq] at hCur; rcases hCur with ⟨rfl, rfl, rfl⟩
            exact hNoStep ⟨_, step_fire_store inv.pendingEmpty hNoInit (r := d.val) rfl hAt⟩
          · simp [recvCursor, hEq] at hCur
          · simp [recvCursor, hEq] at hCur; rcases hCur with ⟨rfl, rfl, rfl⟩
            exact hNoStep ⟨_, step_fire_store inv.pendingEmpty hNoInit (r := d.val) rfl hAt⟩
          · simp [recvCursor, hEq] at hCur
          · simp [recvCursor, hEq] at hCur
        · have hNone := inv.pcOther a (fun s d h => hS ⟨s, d, h⟩) (fun d s h => hR ⟨d, s, h⟩)
          rw [hAt] at hNone; cases hNone
  · rw [inv.pendingEmpty] at ho; cases ho

/-! ### `CanCompleteFromEveryPrefix`, `Completes`, and `ImplementsAll` -/

-- Measure on remaining work across all 8 agents: `(15 - sSt) + (25 - rSt)` summed over the 4 routes
private def remWork (inv : DispatchInv c) : Nat :=
  (15 - inv.sSt 0 0) + (25 - inv.rSt 0 0) +
  (15 - inv.sSt 0 1) + (25 - inv.rSt 0 1) +
  (15 - inv.sSt 1 0) + (25 - inv.rSt 1 0) +
  (15 - inv.sSt 1 1) + (25 - inv.rSt 1 1)

private theorem run_trans {l : Launch DispatchPC} {a b c : Config DispatchPC} {s1 s2 : Schedule}
    (r1 : Run l a s1 b) (r2 : Run l b s2 c) : Run l a (s1 ++ s2) c := by
  induction r1 with
  | nil => exact r2
  | cons st _ ih => exact .cons st (ih r2)

/-- Every incomplete configuration satisfying `DispatchInv` (and `no_init`) admits a single
progress step strictly decreasing the total remaining stage count. -/
private def senderStageTag (r : RouteSpec) : Option (Cursor DispatchPC) → Nat
  | some (.ready .sStartOff) => 0
  | some (.ready .sEndOff) => 2
  | some (.ready .sSlot0) => 4
  | some (.ready .sTail1) => 6
  | some (.ready .sWaitHead1) => 8
  | some (.ready .sSlot1) => 10
  | some (.ready .sTail2) => 12
  | some (.ready .done) => 14
  | none => 15
  | some (.waiting e _ _) =>
    match e.event, e.data with
    | .access .store p _, .store val =>
      if p = startOff r.src.val r.dst.val then 1
      else if p = endOff r.src.val r.dst.val then 3
      else if p = slotAddr r.src.val r.dst.val then
        if val.readAs .nat = some r.tok0 then 5 else 11
      else if val.readAs .nat = some 1 then 7 else 13
    | .wait _ _ _ _, _ => 9
    | _, _ => 99
  | _ => 99

private theorem fin2_cases (x : Fin 2) : x = 0 ∨ x = 1 := by
  rcases x with ⟨v, hv⟩; interval_cases v <;> [exact Or.inl rfl; exact Or.inr rfl]

private theorem senderStageTag_cursor (s d : Fin 2) {st : Nat} (hle : st ≤ 15) :
    senderStageTag (routeSpec s d) (senderCursor (routeSpec s d) st) = st := by
  interval_cases st <;> fin_cases s <;> fin_cases d <;> rfl

private theorem senderCursor_inj (s d : Fin 2) {a b : Nat} (ha : a ≤ 15) (hb : b ≤ 15)
    (hEq : senderCursor (routeSpec s d) a = senderCursor (routeSpec s d) b) : a = b := by
  have := congrArg (senderStageTag (routeSpec s d)) hEq
  rw [senderStageTag_cursor s d ha, senderStageTag_cursor s d hb] at this
  exact this

private def recvStageTag (r : RouteSpec) : Option (Cursor DispatchPC) → Nat
  | some (.ready .rWaitStart) => 0
  | some (.ready .rLdStart) => 2
  | some (.ready (.rWaitEnd _)) => 4
  | some (.ready (.rLdEnd _)) => 6
  | some (.ready (.rWaitTail1 _)) => 8
  | some (.ready (.rLdSlot0 _)) => 10
  | some (.ready (.rStOut0 _ _)) => 12
  | some (.ready (.rStHead1 _)) => 14
  | some (.ready (.rWaitTail2 _)) => 16
  | some (.ready (.rLdSlot1 _)) => 18
  | some (.ready (.rStOut1 _ _)) => 20
  | some (.ready (.rStHead2 _)) => 22
  | some (.ready .done) => 24
  | none => 25
  | some (.waiting e _ _) =>
    match e.event, e.data with
    | .wait (.word p) .ne 0 _, _ =>
      if p = startOff r.src.val r.dst.val then 1 else 5
    | .access .load p _, _ =>
      if p = startOff r.src.val r.dst.val then 3
      else if p = endOff r.src.val r.dst.val then 7
      else 11 -- note: stage 11 vs 19 distinguished below via `r.tok0` vs `r.tok1`? Wait: both emit `ldCell slotAddr`!
    | .wait (.word _) .ge n _, _ =>
      if n = 1 then 9 else 17
    | .access .store p _, .store val =>
      if p = recvOut r.dst.val r.startVal then 13
      else if p = recvOut r.dst.val (r.startVal + 1) then 21
      else if val.readAs .nat = some 1 then 15 else 23
    | _, _ => 99
  | _ => 99

private theorem recvStageTag_cursor (s d : Fin 2) {st : Nat} (hle : st ≤ 25)
    (hne : ¬ (st = 11 ∨ st = 19)) :
    recvStageTag (routeSpec s d) (recvCursor (routeSpec s d) st) = st := by
  interval_cases st
  all_goals first
    | (exfalso; exact hne (Or.inl rfl))
    | (exfalso; exact hne (Or.inr rfl))
    | (rcases fin2_cases s with rfl | rfl <;> rcases fin2_cases d with rfl | rfl <;> rfl)

private theorem recvCursor_inj_11_19 (s d : Fin 2) {a b : Nat} (ha : a = 11 ∨ a = 19) (hleB : b ≤ 25)
    (hEq : recvCursor (routeSpec s d) a = recvCursor (routeSpec s d) b) : a = b := by
  have hTag := congrArg (recvStageTag (routeSpec s d)) hEq
  have hTagA : recvStageTag (routeSpec s d) (recvCursor (routeSpec s d) a) = 11 := by
    rcases ha with rfl | rfl <;> rcases fin2_cases s with rfl | rfl <;> rcases fin2_cases d with rfl | rfl <;> rfl
  rw [hTagA] at hTag
  have hB : b = 11 ∨ b = 19 := by
    by_contra hne
    rw [recvStageTag_cursor s d hleB hne] at hTag
    exact hne (Or.inl hTag.symm)
  rcases ha with rfl | rfl <;> rcases hB with rfl | rfl
  · rfl
  · simp [recvCursor] at hEq; have hk := congrFun hEq [none]; simp at hk
  · simp [recvCursor] at hEq; have hk := congrFun hEq [none]; simp at hk
  · rfl

private theorem recvCursor_inj (s d : Fin 2) {a b : Nat} (hleA : a ≤ 25) (hleB : b ≤ 25)
    (hEq : recvCursor (routeSpec s d) a = recvCursor (routeSpec s d) b) : a = b := by
  by_cases ha : a = 11 ∨ a = 19
  · exact recvCursor_inj_11_19 s d ha hleB hEq
  · by_cases hb : b = 11 ∨ b = 19
    · exact (recvCursor_inj_11_19 s d hb hleA hEq.symm).symm
    · have hTag := congrArg (recvStageTag (routeSpec s d)) hEq
      rw [recvStageTag_cursor s d hleA ha, recvStageTag_cursor s d hleB hb] at hTag
      exact hTag

private theorem senderCursor_of_gt_15 (r : RouteSpec) {n : Nat} (h : 15 < n) :
    senderCursor r n = none := by
  match n with
  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 => omega
  | _ + 16 => rfl

private theorem recvCursor_of_gt_25 (r : RouteSpec) {n : Nat} (h : 25 < n) :
    recvCursor r n = none := by
  match n with
  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15
  | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 24 | 25 => omega
  | _ + 26 => rfl

private theorem nat_remWork_lt_s {s00 s01 s10 s11 s00' s01' s10' s11' r00 r01 r10 r11 : Nat}
    (h1 : s00' ≤ 15) (h2 : s01' ≤ 15) (h3 : s10' ≤ 15) (h4 : s11' ≤ 15)
    (h : (s00 < s00' ∧ s01' = s01 ∧ s10' = s10 ∧ s11' = s11) ∨
         (s00' = s00 ∧ s01 < s01' ∧ s10' = s10 ∧ s11' = s11) ∨
         (s00' = s00 ∧ s01' = s01 ∧ s10 < s10' ∧ s11' = s11) ∨
         (s00' = s00 ∧ s01' = s01 ∧ s10' = s10 ∧ s11 < s11')) :
    (15 - s00') + (25 - r00) + (15 - s01') + (25 - r01) + (15 - s10') + (25 - r10) + (15 - s11') + (25 - r11) <
    (15 - s00) + (25 - r00) + (15 - s01) + (25 - r01) + (15 - s10) + (25 - r10) + (15 - s11) + (25 - r11) := by
  omega

private theorem nat_remWork_lt_r {s00 s01 s10 s11 r00 r01 r10 r11 r00' r01' r10' r11' : Nat}
    (h1 : r00' ≤ 25) (h2 : r01' ≤ 25) (h3 : r10' ≤ 25) (h4 : r11' ≤ 25)
    (h : (r00 < r00' ∧ r01' = r01 ∧ r10' = r10 ∧ r11' = r11) ∨
         (r00' = r00 ∧ r01 < r01' ∧ r10' = r10 ∧ r11' = r11) ∨
         (r00' = r00 ∧ r01' = r01 ∧ r10 < r10' ∧ r11' = r11) ∨
         (r00' = r00 ∧ r01' = r01 ∧ r10' = r10 ∧ r11 < r11')) :
    (15 - s00) + (25 - r00') + (15 - s01) + (25 - r01') + (15 - s10) + (25 - r10') + (15 - s11) + (25 - r11') <
    (15 - s00) + (25 - r00) + (15 - s01) + (25 - r01) + (15 - s10) + (25 - r10) + (15 - s11) + (25 - r11) := by
  omega

private theorem progress_stepS_aux {c : Config DispatchPC} (inv : DispatchInv c) (s d : Fin 2)
    (hLt : inv.sSt s d < 15) {ch c'} (st : step (twoRankDispatchLaunch repairedVariant) c ch c')
    (hOtherS : ∀ s' d', (s' ≠ s ∨ d' ≠ d) → c'.pc (senderGroup s' d') = c.pc (senderGroup s' d'))
    (hOtherR : ∀ s' d', c'.pc (recvGroup d' s') = c.pc (recvGroup d' s'))
    (hCur : ∃ st', inv.sSt s d < st' ∧ c'.pc (senderGroup s d) = senderCursor (routeSpec s d) st') :
    ∃ ch' c'', step (twoRankDispatchLaunch repairedVariant) c ch' c'' ∧
      ∃ inv' : DispatchInv c'', remWork inv' < remWork inv := by
  rcases hCur with ⟨st', hInc, hNewCur⟩
  obtain ⟨inv'⟩ := dispatchInv_step inv st
  refine ⟨ch, c', st, inv', ?_⟩
  have hEqR : ∀ s' d', inv'.rSt s' d' = inv.rSt s' d' := fun s' d' =>
    recvCursor_inj s' d' (inv'.validR s' d').1 (inv.validR s' d').1
      (by rw [← inv'.pcR, hOtherR, inv.pcR])
  have hEqS : ∀ s' d', (s' ≠ s ∨ d' ≠ d) → inv'.sSt s' d' = inv.sSt s' d' := fun s' d' hne =>
    senderCursor_inj s' d' (inv'.validS s' d').1 (inv.validS s' d').1
      (by rw [← inv'.pcS, hOtherS s' d' hne, inv.pcS])
  have hGt : inv.sSt s d < inv'.sSt s d := by
    by_cases hle15 : st' ≤ 15
    · have hEq' := senderCursor_inj s d (inv'.validS s d).1 hle15 (by rw [← inv'.pcS, hNewCur])
      omega
    · have hNone : c'.pc (senderGroup s d) = none :=
        hNewCur.trans (senderCursor_of_gt_15 (routeSpec s d) (by omega))
      have hEq15 := senderCursor_inj s d (inv'.validS s d).1 (Nat.le_refl 15) (by rw [← inv'.pcS, hNone]; rfl)
      omega
  unfold remWork
  rw [hEqR 0 0, hEqR 0 1, hEqR 1 0, hEqR 1 1]
  refine nat_remWork_lt_s (inv'.validS 0 0).1 (inv'.validS 0 1).1 (inv'.validS 1 0).1 (inv'.validS 1 1).1 ?_
  rcases fin2_cases s with rfl | rfl <;> rcases fin2_cases d with rfl | rfl
  · exact Or.inl ⟨hGt, hEqS 0 1 (Or.inr (by decide)), hEqS 1 0 (Or.inl (by decide)), hEqS 1 1 (Or.inl (by decide))⟩
  · exact Or.inr (Or.inl ⟨hEqS 0 0 (Or.inr (by decide)), hGt, hEqS 1 0 (Or.inl (by decide)), hEqS 1 1 (Or.inl (by decide))⟩)
  · exact Or.inr (Or.inr (Or.inl ⟨hEqS 0 0 (Or.inl (by decide)), hEqS 0 1 (Or.inl (by decide)), hGt, hEqS 1 1 (Or.inr (by decide))⟩))
  · exact Or.inr (Or.inr (Or.inr ⟨hEqS 0 0 (Or.inl (by decide)), hEqS 0 1 (Or.inl (by decide)), hEqS 1 0 (Or.inr (by decide)), hGt⟩))

private theorem progress_stepR_aux {c : Config DispatchPC} (inv : DispatchInv c) (s d : Fin 2)
    (hLt : inv.rSt s d < 25) {ch c'} (st : step (twoRankDispatchLaunch repairedVariant) c ch c')
    (hOtherS : ∀ s' d', c'.pc (senderGroup s' d') = c.pc (senderGroup s' d'))
    (hOtherR : ∀ s' d', (s' ≠ s ∨ d' ≠ d) → c'.pc (recvGroup d' s') = c.pc (recvGroup d' s'))
    (hCur : ∃ st', inv.rSt s d < st' ∧ c'.pc (recvGroup d s) = recvCursor (routeSpec s d) st') :
    ∃ ch' c'', step (twoRankDispatchLaunch repairedVariant) c ch' c'' ∧
      ∃ inv' : DispatchInv c'', remWork inv' < remWork inv := by
  rcases hCur with ⟨st', hInc, hNewCur⟩
  obtain ⟨inv'⟩ := dispatchInv_step inv st
  refine ⟨ch, c', st, inv', ?_⟩
  have hEqS : ∀ s' d', inv'.sSt s' d' = inv.sSt s' d' := fun s' d' =>
    senderCursor_inj s' d' (inv'.validS s' d').1 (inv.validS s' d').1
      (by rw [← inv'.pcS, hOtherS, inv.pcS])
  have hEqR : ∀ s' d', (s' ≠ s ∨ d' ≠ d) → inv'.rSt s' d' = inv.rSt s' d' := fun s' d' hne =>
    recvCursor_inj s' d' (inv'.validR s' d').1 (inv.validR s' d').1
      (by rw [← inv'.pcR, hOtherR s' d' hne, inv.pcR])
  have hGt : inv.rSt s d < inv'.rSt s d := by
    by_cases hle25 : st' ≤ 25
    · have hEq' := recvCursor_inj s d (inv'.validR s d).1 hle25 (by rw [← inv'.pcR, hNewCur])
      omega
    · have hNone : c'.pc (recvGroup d s) = none :=
        hNewCur.trans (recvCursor_of_gt_25 (routeSpec s d) (by omega))
      have hEq25 := recvCursor_inj s d (inv'.validR s d).1 (Nat.le_refl 25) (by rw [← inv'.pcR, hNone]; rfl)
      omega
  unfold remWork
  rw [hEqS 0 0, hEqS 0 1, hEqS 1 0, hEqS 1 1]
  refine nat_remWork_lt_r (inv'.validR 0 0).1 (inv'.validR 0 1).1 (inv'.validR 1 0).1 (inv'.validR 1 1).1 ?_
  rcases fin2_cases s with rfl | rfl <;> rcases fin2_cases d with rfl | rfl
  · exact Or.inl ⟨hGt, hEqR 0 1 (Or.inr (by decide)), hEqR 1 0 (Or.inl (by decide)), hEqR 1 1 (Or.inl (by decide))⟩
  · exact Or.inr (Or.inl ⟨hEqR 0 0 (Or.inr (by decide)), hGt, hEqR 1 0 (Or.inl (by decide)), hEqR 1 1 (Or.inl (by decide))⟩)
  · exact Or.inr (Or.inr (Or.inl ⟨hEqR 0 0 (Or.inl (by decide)), hEqR 0 1 (Or.inl (by decide)), hGt, hEqR 1 1 (Or.inr (by decide))⟩))
  · exact Or.inr (Or.inr (Or.inr ⟨hEqR 0 0 (Or.inl (by decide)), hEqR 0 1 (Or.inl (by decide)), hEqR 1 0 (Or.inr (by decide)), hGt⟩))

private theorem progress_step {c : Config DispatchPC} (inv : DispatchInv c)
    (hNoInit : ∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t))
    (hPos : 0 < remWork inv) :
    ∃ ch c', step (twoRankDispatchLaunch repairedVariant) c ch c' ∧
      ∃ inv' : DispatchInv c', remWork inv' < remWork inv := by
  -- Pick a route `(s, d)` that still has unfinished work (`sSt < 15 ∨ rSt < 25`)
  have hEx : ∃ s d : Fin 2, inv.sSt s d < 15 ∨ inv.rSt s d < 25 := by
    by_contra hAll
    push Not at hAll
    have h00 := hAll 0 0; have h01 := hAll 0 1; have h10 := hAll 1 0; have h11 := hAll 1 1
    unfold remWork at hPos; omega
  obtain ⟨s, d, hWork⟩ := hEx
  -- Phase-ordered choice on route `(s, d)`:
  -- (1) If `sSt < 8`, step sender (never waits!).
  -- (2) Else if `rSt < 16`, step receiver (all waits satisfied since `8 ≤ sSt`!).
  -- (3) Else if `sSt < 15`, step sender (`head ≥ 1` satisfied since `16 ≤ rSt`!).
  -- (4) Else `rSt < 25`: step receiver (`tail = 2` satisfied since `sSt = 15`!).
  have hSVal := inv.validS s d
  have hRVal := inv.validR s d
  have hOtherS_upd : ∀ (cur : Option (Cursor DispatchPC)) s' d', (s' ≠ s ∨ d' ≠ d) →
      Function.update c.pc (senderGroup s d) cur (senderGroup s' d') = c.pc (senderGroup s' d') := by
    intro cur s' d' hne
    apply Function.update_of_ne; intro heq; have ⟨hs, hd⟩ := senderGroup_inj heq; rcases hne with h | h <;> exact h (by assumption)
  have hOtherR_updS : ∀ (cur : Option (Cursor DispatchPC)) s' d',
      Function.update c.pc (senderGroup s d) cur (recvGroup d' s') = c.pc (recvGroup d' s') := fun cur s' d' =>
    Function.update_of_ne (senderGroup_ne_recvGroup s d d' s').symm cur c.pc
  have hOtherS_updR : ∀ (cur : Option (Cursor DispatchPC)) s' d',
      Function.update c.pc (recvGroup d s) cur (senderGroup s' d') = c.pc (senderGroup s' d') := fun cur s' d' =>
    Function.update_of_ne (senderGroup_ne_recvGroup s' d' d s) cur c.pc
  have hOtherR_upd : ∀ (cur : Option (Cursor DispatchPC)) s' d', (s' ≠ s ∨ d' ≠ d) →
      Function.update c.pc (recvGroup d s) cur (recvGroup d' s') = c.pc (recvGroup d' s') := by
    intro cur s' d' hne
    apply Function.update_of_ne; intro heq; have ⟨hd, hs⟩ := recvGroup_inj heq; rcases hne with h | h <;> exact h (by assumption)
  by_cases hSlt8 : inv.sSt s d < 8
  · -- Phase 1: sender at `0..7`
    have stepS := fun {ch c'} => @progress_stepS_aux c inv s d (by omega) ch c'
    have hAt := inv.pcS s d
    interval_cases hEq : inv.sSt s d <;> simp only [senderCursor, routeSpec_src, routeSpec_dst] at hAt
    · exact stepS (step_segment_of_ready hAt) (hOtherS_upd _) (hOtherR_updS _)
        ⟨1, by omega, by simp; fin_cases s <;> fin_cases d <;> rfl⟩
    · exact stepS (step_fire_store inv.pendingEmpty hNoInit (r := d.val) rfl hAt)
        (hOtherS_upd _) (hOtherR_updS _) ⟨2, by omega, by simp [senderCursor]⟩
    · exact stepS (step_segment_of_ready hAt) (hOtherS_upd _) (hOtherR_updS _)
        ⟨3, by omega, by simp; fin_cases s <;> fin_cases d <;> rfl⟩
    · exact stepS (step_fire_store inv.pendingEmpty hNoInit (r := d.val) rfl hAt)
        (hOtherS_upd _) (hOtherR_updS _) ⟨4, by omega, by simp [senderCursor]⟩
    · exact stepS (step_segment_of_ready hAt) (hOtherS_upd _) (hOtherR_updS _)
        ⟨5, by omega, by simp; fin_cases s <;> fin_cases d <;> rfl⟩
    · exact stepS (step_fire_store inv.pendingEmpty hNoInit (r := d.val) rfl hAt)
        (hOtherS_upd _) (hOtherR_updS _) ⟨6, by omega, by simp [senderCursor]⟩
    · exact stepS (step_segment_of_ready hAt) (hOtherS_upd _) (hOtherR_updS _)
        ⟨7, by omega, by simp; fin_cases s <;> fin_cases d <;> rfl⟩
    · exact stepS (step_fire_store inv.pendingEmpty hNoInit (r := d.val) rfl hAt)
        (hOtherS_upd _) (hOtherR_updS _)
        ⟨if (routeSpec s d).twoTokens = Bool.true then 8 else 14,
         by split_ifs <;> omega,
         by cases ht : (routeSpec s d).twoTokens <;> simp [senderCursor]⟩
  · by_cases hRlt16 : inv.rSt s d < 16
    · -- Phase 2: receiver at `0..15`, with `8 ≤ sSt`
      have stepR := fun {ch c'} => @progress_stepR_aux c inv s d (by omega) ch c'
      have hAt := inv.pcR s d
      interval_cases hEq : inv.rSt s d <;> simp only [recvCursor, routeSpec_src, routeSpec_dst] at hAt
      · exact stepR (step_segment_of_ready hAt) (hOtherS_updR _) (hOtherR_upd _)
          ⟨1, by omega, by simp; fin_cases s <;> fin_cases d <;> rfl⟩
      ·
        have hm := inv.memStart s d; rw [if_pos (by omega)] at hm
        exact stepR (step_fire_wait inv.pendingEmpty hNoInit (r := d.val) rfl hAt (by rw [hm]; rfl)
          (by simp [Cmp.holds, encodeOffset])) (hOtherS_updR _) (hOtherR_upd _) ⟨2, by omega, by simp [recvCursor]⟩
      · exact stepR (step_segment_of_ready hAt) (hOtherS_updR _) (hOtherR_upd _)
          ⟨3, by omega, by simp; fin_cases s <;> fin_cases d <;> rfl⟩
      ·
        have hm := inv.memStart s d; rw [if_pos (by omega)] at hm
        exact stepR (step_fire_load inv.pendingEmpty hNoInit (r := d.val) rfl hAt)
          (hOtherS_updR _) (hOtherR_upd _)
          ⟨4, by omega, by simp [recvCursor, hm, readNatD, decodeOffset, encodeOffset]⟩
      · exact stepR (step_segment_of_ready hAt) (hOtherS_updR _) (hOtherR_upd _)
          ⟨5, by omega, by simp; fin_cases s <;> fin_cases d <;> rfl⟩
      ·
        have hm := inv.memEnd s d; rw [if_pos (by omega)] at hm
        exact stepR (step_fire_wait inv.pendingEmpty hNoInit (r := d.val) rfl hAt (by rw [hm]; rfl)
          (by simp [Cmp.holds, encodeOffset])) (hOtherS_updR _) (hOtherR_upd _) ⟨6, by omega, by simp [recvCursor]⟩
      · exact stepR (step_segment_of_ready hAt) (hOtherS_updR _) (hOtherR_upd _)
          ⟨7, by omega, by simp; fin_cases s <;> fin_cases d <;> rfl⟩
      · exact stepR (step_fire_load inv.pendingEmpty hNoInit (r := d.val) rfl hAt)
          (hOtherS_updR _) (hOtherR_upd _) ⟨8, by omega, by simp [recvCursor]⟩
      · exact stepR (step_segment_of_ready hAt) (hOtherS_updR _) (hOtherR_upd _)
          ⟨9, by omega, by simp; fin_cases s <;> fin_cases d <;> rfl⟩
      ·
        have hm := inv.memTail s d
        split_ifs at hm with h14 h8
        · exact stepR (step_fire_wait inv.pendingEmpty hNoInit (r := d.val) rfl hAt (by rw [hm]; rfl) (by decide))
            (hOtherS_updR _) (hOtherR_upd _) ⟨10, by omega, by simp [recvCursor]⟩
        · exact stepR (step_fire_wait inv.pendingEmpty hNoInit (r := d.val) rfl hAt (by rw [hm]; rfl) (by decide))
            (hOtherS_updR _) (hOtherR_upd _) ⟨10, by omega, by simp [recvCursor]⟩
        · omega
      · exact stepR (step_segment_of_ready hAt) (hOtherS_updR _) (hOtherR_upd _)
          ⟨11, by omega, by simp; fin_cases s <;> fin_cases d <;> rfl⟩
      ·
        have hNotS12 : ¬ ((routeSpec s d).twoTokens = Bool.true ∧ 12 ≤ inv.sSt s d) := by
          rintro ⟨ht, hs⟩; have := inv.ordHead1 s d ht (by omega); omega
        have hm := inv.memSlot s d; rw [if_neg hNotS12, if_pos (by omega)] at hm
        exact stepR (step_fire_load inv.pendingEmpty hNoInit (r := d.val) rfl hAt)
          (hOtherS_updR _) (hOtherR_upd _) ⟨12, by omega, by simp [recvCursor, hm, readNatD]⟩
      · exact stepR (step_segment_of_ready hAt) (hOtherS_updR _) (hOtherR_upd _)
          ⟨13, by omega, by simp; fin_cases s <;> fin_cases d <;> rfl⟩
      · exact stepR (step_fire_store inv.pendingEmpty hNoInit (r := d.val) rfl hAt)
          (hOtherS_updR _) (hOtherR_upd _) ⟨14, by omega, by simp [recvCursor]⟩
      · exact stepR (step_segment_of_ready hAt) (hOtherS_updR _) (hOtherR_upd _)
          ⟨15, by omega, by simp; fin_cases s <;> fin_cases d <;> rfl⟩
      · exact stepR (step_fire_store inv.pendingEmpty hNoInit (r := d.val) rfl hAt)
          (hOtherS_updR _) (hOtherR_upd _)
          ⟨if (routeSpec s d).twoTokens = Bool.true then 16 else 24,
           by split_ifs <;> omega,
           by cases ht : (routeSpec s d).twoTokens <;> simp [recvCursor]⟩
    · by_cases hSlt15 : inv.sSt s d < 15
      · -- Phase 3: sender at `8..14`, with `16 ≤ rSt`
        have stepS := fun {ch c'} => @progress_stepS_aux c inv s d hSlt15 ch c'
        have hAt := inv.pcS s d
        have hSge8 : 8 ≤ inv.sSt s d := by omega
        interval_cases hEq : inv.sSt s d <;> simp only [senderCursor, routeSpec_src, routeSpec_dst] at hAt
        ·
          have ht0 : (routeSpec s d).twoTokens = Bool.true := by
            cases h : (routeSpec s d).twoTokens
            · have := hSVal.2 h; omega
            · rfl
          exact stepS (step_segment_of_ready hAt) (hOtherS_upd _) (hOtherR_updS _)
            ⟨9, by omega, by simp; fin_cases s <;> fin_cases d <;> simp [routeSpec] at ht0 <;> rfl⟩
        ·
          have hm := inv.memHead s d
          split_ifs at hm with h24 h16
          · exact stepS (step_fire_wait inv.pendingEmpty hNoInit (r := d.val) rfl hAt (by rw [hm]; rfl) (by decide))
              (hOtherS_upd _) (hOtherR_updS _) ⟨10, by omega, by simp [senderCursor]⟩
          · exact stepS (step_fire_wait inv.pendingEmpty hNoInit (r := d.val) rfl hAt (by rw [hm]; rfl) (by decide))
              (hOtherS_upd _) (hOtherR_updS _) ⟨10, by omega, by simp [senderCursor]⟩
          · omega
        ·
          have ht0 : (routeSpec s d).twoTokens = Bool.true := by
            cases h : (routeSpec s d).twoTokens
            · have := hSVal.2 h; omega
            · rfl
          exact stepS (step_segment_of_ready hAt) (hOtherS_upd _) (hOtherR_updS _)
            ⟨11, by omega, by simp; fin_cases s <;> fin_cases d <;> simp [routeSpec] at ht0 <;> rfl⟩
        · exact stepS (step_fire_store inv.pendingEmpty hNoInit (r := d.val) rfl hAt)
            (hOtherS_upd _) (hOtherR_updS _) ⟨12, by omega, by simp [senderCursor]⟩
        ·
          have ht0 : (routeSpec s d).twoTokens = Bool.true := by
            cases h : (routeSpec s d).twoTokens
            · have := hSVal.2 h; omega
            · rfl
          exact stepS (step_segment_of_ready hAt) (hOtherS_upd _) (hOtherR_updS _)
            ⟨13, by omega, by simp; fin_cases s <;> fin_cases d <;> simp [routeSpec] at ht0 <;> rfl⟩
        · exact stepS (step_fire_store inv.pendingEmpty hNoInit (r := d.val) rfl hAt)
            (hOtherS_upd _) (hOtherR_updS _) ⟨14, by omega, by simp [senderCursor]⟩
        · exact stepS (step_segment_of_ready hAt) (hOtherS_upd _) (hOtherR_updS _)
            ⟨15, by omega, by simp; fin_cases s <;> fin_cases d <;> rfl⟩
      · -- Phase 4: receiver at `16..24`, with `sSt = 15`
        have hS15 : inv.sSt s d = 15 := by have := hSVal.1; omega
        have hRlt25 : inv.rSt s d < 25 := by omega
        have stepR := fun {ch c'} => @progress_stepR_aux c inv s d hRlt25 ch c'
        have hAt := inv.pcR s d
        have hRge16 : 16 ≤ inv.rSt s d := by omega
        interval_cases hEq : inv.rSt s d <;> simp only [recvCursor, routeSpec_src, routeSpec_dst] at hAt
        ·
          have ht0 : (routeSpec s d).twoTokens = Bool.true := by
            cases h : (routeSpec s d).twoTokens
            · have := hRVal.2 h; omega
            · rfl
          exact stepR (step_segment_of_ready hAt) (hOtherS_updR _) (hOtherR_upd _)
            ⟨17, by omega, by simp; fin_cases s <;> fin_cases d <;> simp [routeSpec] at ht0 <;> rfl⟩
        ·
          have ht0 : (routeSpec s d).twoTokens = Bool.true := by
            cases h : (routeSpec s d).twoTokens
            · have := hRVal.2 h; omega
            · rfl
          have hm := inv.memTail s d; rw [if_pos ⟨ht0, by omega⟩] at hm
          exact stepR (step_fire_wait inv.pendingEmpty hNoInit (r := d.val) rfl hAt (by rw [hm]; rfl) (by decide))
            (hOtherS_updR _) (hOtherR_upd _) ⟨18, by omega, by simp [recvCursor]⟩
        ·
          have ht0 : (routeSpec s d).twoTokens = Bool.true := by
            cases h : (routeSpec s d).twoTokens
            · have := hRVal.2 h; omega
            · rfl
          exact stepR (step_segment_of_ready hAt) (hOtherS_updR _) (hOtherR_upd _)
            ⟨19, by omega, by simp; fin_cases s <;> fin_cases d <;> simp [routeSpec] at ht0 <;> rfl⟩
        ·
          have ht0 : (routeSpec s d).twoTokens = Bool.true := by
            cases h : (routeSpec s d).twoTokens
            · have := hRVal.2 h; omega
            · rfl
          have hm := inv.memSlot s d; rw [if_pos ⟨ht0, by omega⟩] at hm
          exact stepR (step_fire_load inv.pendingEmpty hNoInit (r := d.val) rfl hAt)
            (hOtherS_updR _) (hOtherR_upd _) ⟨20, by omega, by simp [recvCursor, hm, readNatD]⟩
        ·
          have ht0 : (routeSpec s d).twoTokens = Bool.true := by
            cases h : (routeSpec s d).twoTokens
            · have := hRVal.2 h; omega
            · rfl
          exact stepR (step_segment_of_ready hAt) (hOtherS_updR _) (hOtherR_upd _)
            ⟨21, by omega, by simp; fin_cases s <;> fin_cases d <;> simp [routeSpec] at ht0 <;> rfl⟩
        · exact stepR (step_fire_store inv.pendingEmpty hNoInit (r := d.val) rfl hAt)
            (hOtherS_updR _) (hOtherR_upd _) ⟨22, by omega, by simp [recvCursor]⟩
        ·
          have ht0 : (routeSpec s d).twoTokens = Bool.true := by
            cases h : (routeSpec s d).twoTokens
            · have := hRVal.2 h; omega
            · rfl
          exact stepR (step_segment_of_ready hAt) (hOtherS_updR _) (hOtherR_upd _)
            ⟨23, by omega, by simp; fin_cases s <;> fin_cases d <;> simp [routeSpec] at ht0 <;> rfl⟩
        · exact stepR (step_fire_store inv.pendingEmpty hNoInit (r := d.val) rfl hAt)
            (hOtherS_updR _) (hOtherR_upd _) ⟨24, by omega, by simp [recvCursor]⟩
        · exact stepR (step_segment_of_ready hAt) (hOtherS_updR _) (hOtherR_upd _)
            ⟨25, by omega, by simp; fin_cases s <;> fin_cases d <;> rfl⟩

private theorem complete_of_remWork_zero {c : Config DispatchPC} (inv : DispatchInv c)
    (hZero : remWork inv = 0) : Complete c := by
  have hS : ∀ s d : Fin 2, inv.sSt s d = 15 := by
    intro s d; have hle := (inv.validS s d).1
    unfold remWork at hZero; rcases fin2_cases s with rfl | rfl <;> rcases fin2_cases d with rfl | rfl <;> omega
  have hR : ∀ s d : Fin 2, inv.rSt s d = 25 := by
    intro s d; have hle := (inv.validR s d).1
    unfold remWork at hZero; rcases fin2_cases s with rfl | rfl <;> rcases fin2_cases d with rfl | rfl <;> omega
  refine ⟨fun a => ?_, fun o ho => by rw [inv.pendingEmpty] at ho; cases ho⟩
  by_cases hS' : ∃ s d, a = senderGroup s d
  · rcases hS' with ⟨s, d, rfl⟩; rw [inv.pcS s d, hS s d]; rfl
  · by_cases hR' : ∃ d s, a = recvGroup d s
    · rcases hR' with ⟨d, s, rfl⟩; rw [inv.pcR s d, hR s d]; rfl
    · exact inv.pcOther a (fun s d h => hS' ⟨s, d, h⟩) (fun d s h => hR' ⟨d, s, h⟩)

/-- **Unconditional `CanCompleteFromEveryPrefix`:** every reachable finite prefix of
`twoRankDispatchLaunch repairedVariant` from `dispatchInit` can be continued to completion. -/
theorem twoRankDispatch_canComplete :
    CanCompleteFromEveryPrefix (twoRankDispatchLaunch repairedVariant) dispatchInit := by
  suffices hAux : ∀ n (sched : Schedule) (c : Config DispatchPC)
      (hRun : Run (twoRankDispatchLaunch repairedVariant)
        ((twoRankDispatchLaunch repairedVariant).initial dispatchInit) sched c)
      (inv : DispatchInv c), remWork inv ≤ n →
      ∃ rest g, Run (twoRankDispatchLaunch repairedVariant) c rest g ∧ Complete g by
    intro sched c hRun
    obtain ⟨inv⟩ := dispatchInv_run hRun
    exact hAux (remWork inv) sched c hRun inv (Nat.le_refl _)
  intro n
  induction n with
  | zero =>
    intro _ c _ inv hle
    exact ⟨[], c, .nil c, complete_of_remWork_zero inv (Nat.eq_zero_of_le_zero hle)⟩
  | succ k ih =>
    intro sched c hRun inv hle
    by_cases h0 : remWork inv = 0
    · exact ⟨[], c, .nil c, complete_of_remWork_zero inv h0⟩
    · obtain ⟨ch, c', st, inv', hlt⟩ := progress_step inv (no_init_in_dispatchInv hRun) (by omega)
      have hRun' : Run (twoRankDispatchLaunch repairedVariant)
          ((twoRankDispatchLaunch repairedVariant).initial dispatchInit) (sched ++ [ch]) c' :=
        run_trans hRun (.cons st (.nil c'))
      obtain ⟨rest, g, hRest, hComp⟩ := ih (sched ++ [ch]) c' hRun' inv' (by omega)
      exact ⟨ch :: rest, g, .cons st hRest, hComp⟩

/-- **Unconditional `Completes`:** `twoRankDispatchLaunch repairedVariant` has a completing,
race-free schedule from `dispatchInit`. -/
theorem twoRankDispatch_completes :
    Completes (twoRankDispatchLaunch repairedVariant) dispatchInit := by
  obtain ⟨sched, f, hRun, hComp⟩ := twoRankDispatch_canComplete [] _ (.nil _)
  exact ⟨sched, f, hRun, hComp, twoRankDispatch_drf sched f hRun⟩

/-- Exact postcondition of every complete run of `twoRankDispatchLaunch repairedVariant`:
observed cells equal `expectedDispatchObs` and `recv_x` satisfies frozen `MoEDispatch`. -/
theorem twoRankDispatch_complete_post {sched : Schedule} {f : Config DispatchPC}
    (hRun : Run (twoRankDispatchLaunch repairedVariant)
      ((twoRankDispatchLaunch repairedVariant).initial dispatchInit) sched f)
    (hComp : Complete f) :
    observeCells dispatchObs f = expectedDispatchObs ∧
    MoEDispatch twoRankRouting twoRankRows twoRankTokens (recvOfState f.mem) := by
  obtain ⟨inv⟩ := dispatchInv_run hRun
  have hS15 : ∀ s d : Fin 2, inv.sSt s d = 15 := by
    intro s d
    have hpc := hComp.1 (senderGroup s d)
    rw [inv.pcS s d] at hpc
    exact senderCursor_inj s d (inv.validS s d).1 (Nat.le_refl 15) hpc
  have hR25 : ∀ s d : Fin 2, inv.rSt s d = 25 := by
    intro s d
    have hpc := hComp.1 (recvGroup d s)
    rw [inv.pcR s d] at hpc
    exact recvCursor_inj s d (inv.validR s d).1 (Nat.le_refl 25) hpc
  have hObs : observeCells dispatchObs f = expectedDispatchObs := by
    have hO00 := inv.memOut0 0 0; rw [hR25 0 0] at hO00
    have hO10 := inv.memOut0 1 0; rw [hR25 1 0] at hO10
    have hO10_1 := inv.memOut1 1 0 rfl; rw [hR25 1 0] at hO10_1
    have hO01 := inv.memOut0 0 1; rw [hR25 0 1] at hO01
    have hO01_1 := inv.memOut1 0 1 rfl; rw [hR25 0 1] at hO01_1
    have hO11 := inv.memOut0 1 1; rw [hR25 1 1] at hO11
    have hT00 := inv.memTail 0 0; rw [hS15 0 0] at hT00
    have hT01 := inv.memTail 0 1; rw [hS15 0 1] at hT01
    have hT10 := inv.memTail 1 0; rw [hS15 1 0] at hT10
    have hT11 := inv.memTail 1 1; rw [hS15 1 1] at hT11
    have hH00 := inv.memHead 0 0; rw [hR25 0 0] at hH00
    have hH01 := inv.memHead 0 1; rw [hR25 0 1] at hH01
    have hH10 := inv.memHead 1 0; rw [hR25 1 0] at hH10
    have hH11 := inv.memHead 1 1; rw [hR25 1 1] at hH11
    simp only [observeCells, dispatchObs, expectedDispatchObs, List.map]
    simp [routeSpec] at hO00 hO10 hO10_1 hO01 hO01_1 hO11 hT00 hT01 hT10 hT11 hH00 hH01 hH10 hH11
    simp [hO00, hO10, hO10_1, hO01, hO01_1, hO11, hT00, hT01, hT10, hT11, hH00, hH01, hH10, hH11]
  exact ⟨hObs, expectedDispatchObs_implies_moeDispatch f hObs⟩

/-- **Unconditional `ImplementsAll`:** `twoRankDispatchLaunch repairedVariant` is `Safe`
(`SoundLaunch`, `DRF`, `¬ Fault`) and EVERY complete S4 run from `dispatchInit` satisfies
`expectedDispatchObs` and the repository's frozen `MoEDispatch` specification (100%
kernel-checked, zero `#guard` hypotheses). -/
theorem twoRankDispatch_implementsAll :
    ImplementsAll (twoRankDispatchLaunch repairedVariant) dispatchInit
      (fun f => observeCells dispatchObs f = expectedDispatchObs ∧
        MoEDispatch twoRankRouting twoRankRows twoRankTokens (recvOfState f.mem)) :=
  ⟨⟨twoRankDispatch_soundLaunch repairedVariant, twoRankDispatch_drf, twoRankDispatch_noFault⟩,
   fun _ _ hRun hComp => twoRankDispatch_complete_post hRun hComp⟩

/-- Combined S4 correctness bundle for `twoRankDispatchLaunch repairedVariant`. -/
theorem twoRankDispatch_correct :
    SoundLaunch (twoRankDispatchLaunch repairedVariant) ∧
    DRF (twoRankDispatchLaunch repairedVariant) dispatchInit ∧
    (∀ sched f, Run (twoRankDispatchLaunch repairedVariant)
      ((twoRankDispatchLaunch repairedVariant).initial dispatchInit) sched f →
      ¬ Fault (twoRankDispatchLaunch repairedVariant) f) ∧
    CanCompleteFromEveryPrefix (twoRankDispatchLaunch repairedVariant) dispatchInit ∧
    Completes (twoRankDispatchLaunch repairedVariant) dispatchInit ∧
    ImplementsAll (twoRankDispatchLaunch repairedVariant) dispatchInit
      (fun f => observeCells dispatchObs f = expectedDispatchObs ∧
        MoEDispatch twoRankRouting twoRankRows twoRankTokens (recvOfState f.mem)) :=
  ⟨twoRankDispatch_soundLaunch repairedVariant,
   twoRankDispatch_drf,
   twoRankDispatch_noFault,
   twoRankDispatch_canComplete,
   twoRankDispatch_completes,
   twoRankDispatch_implementsAll⟩

/-! ## 9. Five Single-Change Kernel-Checked Negative Controls -/

-- Generic single-step constructors for any symmetric variant `v` (`v.symmetric = Bool.true`)
private theorem step_fire_store_symm {v : DispatchVariant} (hSymm : v.symmetric = Bool.true)
    {c : Config DispatchPC} (hp : c.pending = [])
    (hNoInit : ∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t))
    {a : Agent} {p : Addr} {r : Nat} (hGlob : p.space = .global r)
    {md : Mode} {n : Nat} {k : List (Option MemCell) → DispatchPC}
    (hAt : c.pc a = some (.waiting (stNat a p md n) [] k)) :
    step (twoRankDispatchLaunch v) c (.agent a)
      { mem := c.mem.putCell p (.of .nat n)
        history := c.history ++ [.issued a (stNat a p md n)]
        pending := c.pending
        pc := Function.update c.pc a (some (.ready (k [none]))) } := by
  refine step.fire hAt (fun x hx => by simp at hx; subst hx; exact agent_within_refl a) ?_
  refine FireGroup.cons
    (fun _ q _ hq => by
      simp [stNat, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
      simp [AccessibleAt, Accessible, hGlob, twoRankDispatchLaunch, hSymm])
    (fun _ q _ hq => by simp [stNat, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact not_inFlight_of_pending_empty hp hNoInit q)
    (not_pendingFence_of_empty hp _)
    (Fire.store a p md (.of .nat n))
    (FireGroup.nil _)

private theorem step_fire_load_symm {v : DispatchVariant} (hSymm : v.symmetric = Bool.true)
    {c : Config DispatchPC} (hp : c.pending = [])
    (hNoInit : ∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t))
    {a : Agent} {p : Addr} {r : Nat} (hGlob : p.space = .global r)
    {md : Mode} {k : List (Option MemCell) → DispatchPC}
    (hAt : c.pc a = some (.waiting (ldCell a p md) [] k)) :
    step (twoRankDispatchLaunch v) c (.agent a)
      { mem := c.mem
        history := c.history ++ [.issued a (ldCell a p md)]
        pending := c.pending
        pc := Function.update c.pc a (some (.ready (k [some (c.mem.cell p)]))) } := by
  refine step.fire hAt (fun x hx => by simp at hx; subst hx; exact agent_within_refl a) ?_
  refine FireGroup.cons
    (fun _ q _ hq => by
      simp [ldCell, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
      simp [AccessibleAt, Accessible, hGlob, twoRankDispatchLaunch, hSymm])
    (fun _ q _ hq => by simp [ldCell, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact not_inFlight_of_pending_empty hp hNoInit q)
    (not_pendingFence_of_empty hp _)
    (Fire.load a p md)
    (FireGroup.nil _)

private theorem step_fire_wait_symm {v : DispatchVariant} (hSymm : v.symmetric = Bool.true)
    {c : Config DispatchPC} (hp : c.pending = [])
    (hNoInit : ∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t))
    {a : Agent} {p : Addr} {r : Nat} (hGlob : p.space = .global r)
    {cmp : Cmp} {n old : Nat} {md : Mode} {k : List (Option MemCell) → DispatchPC}
    (hAt : c.pc a = some (.waiting ⟨a, .wait (.word p) cmp n md, .noValue⟩ [] k))
    (hRead : (c.mem.cell p).readAs .nat = some old) (hHolds : cmp.holds old n) :
    step (twoRankDispatchLaunch v) c (.agent a)
      { mem := c.mem
        history := c.history ++ [.issued a ⟨a, .wait (.word p) cmp n md, .noValue⟩]
        pending := c.pending
        pc := Function.update c.pc a (some (.ready (k [some (.of .nat old)]))) } := by
  refine step.fire hAt (fun x hx => by simp at hx; subst hx; exact agent_within_refl a) ?_
  refine FireGroup.cons
    (fun _ q _ hq => by
      simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
      simp [AccessibleAt, Accessible, hGlob, twoRankDispatchLaunch, hSymm])
    (fun _ q _ hq => by simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact not_inFlight_of_pending_empty hp hNoInit q)
    (not_pendingFence_of_empty hp _)
    (Fire.wait a (.word p) cmp n md old hRead hHolds)
    (FireGroup.nil _)

-- Helper: a `History` whose occurrences never release from `a` (no `releaseOf?`, no `bump?`,
-- no `initiate`, no `delivered`) has no `HB` path from an occurrence of `a` to any occurrence
-- of a different agent `b ≠ a`.
private def modeNoRelease : Mode → Bool
  | .plain => Bool.true
  | .atomic _ o => !o.releases
  | .shmem o => !o.releases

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

private def eventNoRelease (e : Event) : Bool :=
  match e.releaseOf? with
  | none => Bool.true
  | some (_, m) => modeNoRelease m

private theorem no_hb_out_of_agent {l : Launch DispatchPC} {h : History} {p : Addr} {a : Agent}
    (hNoRel : ∀ (k : Nat) (x : Occurrence), h[k]? = some x → x.program? = some a →
      (∀ e, x.event? = some e →
        eventNoRelease e.2 = Bool.true ∧ e.2.bump? = none ∧ (∀ t, e.2 ≠ .initiate t)) ∧
      (∀ b t st, x ≠ .delivered b t st))
    {i j : Nat} {xi xj : Occurrence}
    (hi : h[i]? = some xi) (hpi : xi.program? = some a)
    (hj : h[j]? = some xj) (hHB : HB l h p i j) :
    xj.program? = some a := by
  induction hHB generalizing xj with
  | single d =>
    rcases d with ⟨x, y, hx, hy, -, hEdge⟩
    rw [hi] at hx; cases hx
    rw [hj] at hy; cases hy
    have hNR := hNoRel i xi hi hpi
    rcases hEdge with ⟨c, hpx, hpy⟩ | hRound | ⟨c, t, hInit, _⟩ |
      ⟨ea, eb, c, m, hEv, _, hRel, _, hSync⟩ | hCount | hBar | hQuiet
    · rw [hpi] at hpx; cases hpx; exact hpy
    · rcases hRound with ⟨c, ca, cb, m, m', mems, k', _, _, _, _, _, _, _, _, hAt, _⟩
      rw [hi] at hAt
      have hBump := (hNR.1 _ hAt).2.1
      simp [Event.bump?] at hBump
    · exact absurd rfl ((hNR.1 _ hInit).2.2 t)
    · have hNoR := (hNR.1 _ hEv).1
      simp [eventNoRelease, hRel] at hNoR
      obtain ⟨_, m1, m2, hr1, _, hPairs⟩ := hSync
      rw [hRel] at hr1; cases hr1
      exact absurd hPairs (not_modePairs_of_noRelease hNoR)
    · rcases hCount with ⟨ca, ev, _, _, _, _, _, _, _, _, hAt, hBump, _⟩
      rw [hi] at hAt
      have := (hNR.1 _ hAt).2.1; rw [hBump] at this; cases this
    · rcases hBar with ⟨ca, t, st, _, _, _, hDel, _⟩
      rw [hi] at hDel; cases hDel; exact absurd rfl (hNR.2 ca t st)
    · rcases hQuiet with ⟨ca, t, st, _, _, _, _, _, hDel, _⟩
      rw [hi] at hDel; cases hDel; exact absurd rfl (hNR.2 ca t st)
  | @tail m k _ d ih =>
    rcases d with ⟨x, y, hx, hy, -, hEdge⟩
    rw [hj] at hy; cases hy
    have hpm : x.program? = some a := ih hx
    have hNR := hNoRel m x hx hpm
    rcases hEdge with ⟨c, hpx, hpy⟩ | hRound | ⟨c, t, hInit, _⟩ |
      ⟨ea, eb, c, m', hEv, _, hRel, _, hSync⟩ | hCount | hBar | hQuiet
    · rw [hpm] at hpx; cases hpx; exact hpy
    · rcases hRound with ⟨c, ca, cb, mv, m', mems, k', _, _, _, _, _, _, _, _, hAt, _⟩
      rw [hx] at hAt
      have hBump := (hNR.1 _ hAt).2.1
      simp [Event.bump?] at hBump
    · exact absurd rfl ((hNR.1 _ hInit).2.2 t)
    · have hNoR := (hNR.1 _ hEv).1
      simp [eventNoRelease, hRel] at hNoR
      obtain ⟨_, m1, m2, hr1, _, hPairs⟩ := hSync
      rw [hRel] at hr1; cases hr1
      exact absurd hPairs (not_modePairs_of_noRelease hNoR)
    · rcases hCount with ⟨ca, ev, _, _, _, _, _, _, _, _, hAt, hBump, _⟩
      rw [hx] at hAt
      have := (hNR.1 _ hAt).2.1; rw [hBump] at this; cases this
    · rcases hBar with ⟨ca, t, st, _, _, _, hDel, _⟩
      rw [hx] at hDel; cases hDel; exact absurd rfl (hNR.2 ca t st)
    · rcases hQuiet with ⟨ca, t, st, _, _, _, _, _, hDel, _⟩
      rw [hx] at hDel; cases hDel; exact absurd rfl (hNR.2 ca t st)

-- Helper: a `History` with no `SyncEdge`/`CountingEdge`/`RoundEdge`/`initiate`/`delivered`
-- at all (or no `releaseOf?` on `a` anywhere in `h`) — let's build small executable replay
-- via a direct single-step executor for negative controls so their `Run` witnesses are tiny!

private def allAgents8 : List Agent :=
  [senderGroup 0 0, senderGroup 0 1, senderGroup 1 0, senderGroup 1 1,
   recvGroup 0 0, recvGroup 0 1, recvGroup 1 0, recvGroup 1 1]

private def stepAgent (v : DispatchVariant) (a : Agent) (c : Config DispatchPC) :
    Option (Config DispatchPC) :=
  match c.pc a with
  | some (.ready pc) =>
    some
      { c with
        history := c.history ++ [.segment a ∅ ∅]
        pc := Function.update c.pc a (((dispatchProgram v a).next pc c.mem).cursor) }
  | some (.waiting h [] k) =>
    if v.symmetric then
      match h.event, h.data with
      | .access .store p _md, .store val =>
        if h.actor = a ∧ (match p.space with | .global _ => Bool.true | _ => Bool.false) = Bool.true then
          some
            { mem := c.mem.putCell p val
              history := c.history ++ [.issued a h]
              pending := c.pending
              pc := Function.update c.pc a (some (.ready (k [none]))) }
        else none
      | .access .load p _md, .noValue =>
        if h.actor = a ∧ (match p.space with | .global _ => Bool.true | _ => Bool.false) = Bool.true then
          some
            { mem := c.mem
              history := c.history ++ [.issued a h]
              pending := c.pending
              pc := Function.update c.pc a (some (.ready (k [some (c.mem.cell p)]))) }
        else none
      | .wait (.word p) cmp n _md, .noValue =>
        if h.actor = a ∧ (match p.space with | .global _ => Bool.true | _ => Bool.false) = Bool.true then
          match (c.mem.cell p).readAs .nat with
          | some old =>
            if cmp.holds old n then
              some
                { mem := c.mem
                  history := c.history ++ [.issued a h]
                  pending := c.pending
                  pc := Function.update c.pc a (some (.ready (k [some (.of .nat old)]))) }
            else none
          | none => none
        else none
      | _, _ => none
    else none
  | _ => none

private theorem stepAgent_sound {v : DispatchVariant} {a : Agent} {c c' : Config DispatchPC}
    (hp : c.pending = [])
    (hNoInit : ∀ x ∈ c.history, ∀ b t, x.event? ≠ some (b, .initiate t))
    (hEq : stepAgent v a c = some c') :
    step (twoRankDispatchLaunch v) c (.agent a) c' := by
  unfold stepAgent at hEq
  cases hpc : c.pc a with
  | none => simp [hpc] at hEq
  | some cur =>
    simp [hpc] at hEq
    cases cur with
    | ready pc =>
      cases hEq
      exact step_segment_of_ready hpc
    | waiting h t k =>
      cases t with
      | cons _ _ => simp at hEq
      | nil =>
        simp only at hEq
        split_ifs at hEq with hSymm
        rcases h with ⟨act, ev, dat⟩
        cases ev with
        | access ak p md =>
          cases ak with
          | store =>
            cases dat with
            | store val =>
              simp only at hEq
              split_ifs at hEq with hCond
              cases hEq
              obtain ⟨hAct, hGlob⟩ := hCond; subst act
              cases hSp : p.space with
              | global r =>
                refine step.fire hpc (fun x hx => by simp at hx; subst hx; exact agent_within_refl a) ?_
                refine FireGroup.cons
                  (fun _ q _ hq => by
                    simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
                    simp [AccessibleAt, Accessible, hSp, twoRankDispatchLaunch, hSymm])
                  (fun _ q _ hq => by
                    simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
                    exact not_inFlight_of_pending_empty hp hNoInit q)
                  (not_pendingFence_of_empty hp _)
                  (Fire.store a p md val)
                  (FireGroup.nil _)
              | _ => simp [hSp] at hGlob
            | _ => simp at hEq
          | load =>
            cases dat with
            | noValue =>
              simp only at hEq
              split_ifs at hEq with hCond
              cases hEq
              obtain ⟨hAct, hGlob⟩ := hCond; subst act
              cases hSp : p.space with
              | global r =>
                refine step.fire hpc (fun x hx => by simp at hx; subst hx; exact agent_within_refl a) ?_
                refine FireGroup.cons
                  (fun _ q _ hq => by
                    simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
                    simp [AccessibleAt, Accessible, hSp, twoRankDispatchLaunch, hSymm])
                  (fun _ q _ hq => by
                    simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
                    exact not_inFlight_of_pending_empty hp hNoInit q)
                  (not_pendingFence_of_empty hp _)
                  (Fire.load a p md)
                  (FireGroup.nil _)
              | _ => simp [hSp] at hGlob
            | _ => simp at hEq
          | update => simp at hEq
        | wait ctr cmp n md =>
          cases ctr with
          | word p =>
            cases dat with
            | noValue =>
              simp only at hEq
              split_ifs at hEq with hCond
              obtain ⟨hAct, hGlob⟩ := hCond; subst act
              cases hRead : (c.mem.cell p).readAs .nat with
              | none => simp [hRead] at hEq
              | some old =>
                simp only [hRead] at hEq
                split_ifs at hEq with hHolds
                cases hEq
                cases hSp : p.space with
                | global r =>
                  refine step.fire hpc (fun x hx => by simp at hx; subst hx; exact agent_within_refl a) ?_
                  refine FireGroup.cons
                    (fun _ q _ hq => by
                      simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
                      simp [AccessibleAt, Accessible, hSp, twoRankDispatchLaunch, hSymm])
                    (fun _ q _ hq => by
                      simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
                      exact not_inFlight_of_pending_empty hp hNoInit q)
                    (not_pendingFence_of_empty hp _)
                    (Fire.wait a (.word p) cmp n md old hRead hHolds)
                    (FireGroup.nil _)
                | _ => simp [hSp] at hGlob
            | _ => simp at hEq
          | _ => simp at hEq
        | _ => simp at hEq

private def execAgents (v : DispatchVariant) :
    List Agent → Config DispatchPC → Option (Config DispatchPC)
  | [], c => some c
  | a :: rest, c => (stepAgent v a c).bind (execAgents v rest)

private theorem execAgents_sound {v : DispatchVariant} :
    ∀ {as : List Agent} {c f : Config DispatchPC},
      Run (twoRankDispatchLaunch v) ((twoRankDispatchLaunch v).initial dispatchInit) sched c →
      execAgents v as c = some f →
      Run (twoRankDispatchLaunch v) c (as.map Choice.agent) f
  | [], c, f, _, hEq => by cases hEq; exact .nil c
  | a :: rest, c, f, hPre, hEq => by
    simp only [execAgents, Option.bind_eq_some_iff] at hEq
    obtain ⟨mid, h1, h2⟩ := hEq
    have hPend : c.pending = [] := (soundInv_run hPre).1
    have hSt := stepAgent_sound hPend (no_init_in_dispatchInv hPre) h1
    exact .cons hSt (execAgents_sound (run_trans hPre (.cons hSt (.nil mid))) h2)

-- Helper: `List.replicate n a` executes `a` `n` times
private def repA (n : Nat) (a : Agent) : List Agent := List.replicate n a

private def isComplete8 (c : Config DispatchPC) : Bool :=
  c.pending.isEmpty && allAgents8.all fun a => (c.pc a).isNone

private theorem complete_of_isComplete8 {v : DispatchVariant} {sched : Schedule}
    {c : Config DispatchPC}
    (hRun : Run (twoRankDispatchLaunch v) ((twoRankDispatchLaunch v).initial dispatchInit) sched c)
    (hComp : isComplete8 c = Bool.true) : Complete c := by
  simp only [isComplete8, allAgents8, Bool.and_eq_true, List.isEmpty_iff, List.all_eq_true,
    List.mem_cons, List.not_mem_nil, or_false, Option.isNone_iff_eq_none] at hComp
  obtain ⟨hPend, hDone⟩ := hComp
  have hOther : ∀ a, a ∉ allAgents8 → c.pc a = none := by
    have hPres : ∀ {u w : Config DispatchPC} {cs : Schedule},
        Run (twoRankDispatchLaunch v) u cs w →
        (∀ a, a ∉ allAgents8 → u.pc a = none) →
        (∀ a, a ∉ allAgents8 → w.pc a = none) := by
      intro u w cs hR hU
      induction hR with
      | nil => exact hU
      | cons hst _ ih =>
        apply ih; intro a ha
        cases hst with
        | segment hAt _ _ _ _ =>
          simp only [Function.update]; split_ifs with heq
          · subst heq; rw [hU _ ha] at hAt; cases hAt
          · exact hU _ ha
        | fire hAt _ _ =>
          simp only [Function.update]; split_ifs with heq
          · subst heq; rw [hU _ ha] at hAt; cases hAt
          · exact hU _ ha
        | deliver => exact hU _ ha
    refine hPres hRun (fun a ha => ?_)
    simp only [Launch.initial, twoRankDispatchLaunch]
    cases a with
    | rank _ | cta _ | thread _ _ _ => rfl
    | group c g =>
      rcases c with ⟨r, pid⟩
      cases pid with
      | nil => simp
      | cons x xs =>
        cases xs with
        | cons _ _ => simp
        | nil =>
          cases x with
          | zero =>
            by_cases h : r < 2 ∧ g < 2
            · rcases h with ⟨hr, hg⟩; exfalso; apply ha
              interval_cases r <;> interval_cases g <;> simp [allAgents8, senderGroup]
            · dsimp; rw [if_neg h]; rfl
          | succ x' =>
            cases x' with
            | zero =>
              by_cases h : r < 2 ∧ g < 2
              · rcases h with ⟨hr, hg⟩; exfalso; apply ha
                interval_cases r <;> interval_cases g <;> simp [allAgents8, recvGroup]
              · dsimp; rw [if_neg h]; rfl
            | succ _ => simp
  refine ⟨fun a => ?_, fun o ho => by rw [hPend] at ho; cases ho⟩
  by_cases hMem : a ∈ allAgents8
  · simp only [allAgents8, List.mem_cons, List.not_mem_nil, or_false] at hMem
    exact hDone a hMem
  · exact hOther a hMem

-- Neg Control 1 (`droppedOffsetSyncVariant`, ONLY `offsetWait := false`):
-- `recvGroup 0 1` loads `startOff 1 0 = 0` (stale!) BEFORE `senderGroup 1 0` writes it,
-- decoding `off = 0` instead of `1`, leaving `recvOut 0 2 = 99` (`≠ 23`, violating `MoEDispatch`).
private def neg1Sched : List Agent :=
  -- recvGroup 0 1 does rLdStart (2 steps) + rLdEnd (2 steps) while startOff 1 0 == 0!
  repA 4 (recvGroup 0 1) ++
  -- Now finish all 4 routes completely
  repA 9 (senderGroup 0 0) ++ repA 13 (recvGroup 0 0) ++
  repA 8 (senderGroup 0 1) ++ repA 12 (recvGroup 1 0) ++
  repA 7 (senderGroup 0 1) ++ repA 9 (recvGroup 1 0) ++
  repA 8 (senderGroup 1 0) ++ repA 8 (recvGroup 0 1) ++
  repA 7 (senderGroup 1 0) ++ repA 9 (recvGroup 0 1) ++
  repA 9 (senderGroup 1 1) ++ repA 13 (recvGroup 1 1)

private def neg1Check : Bool :=
  match execAgents droppedOffsetSyncVariant neg1Sched
      ((twoRankDispatchLaunch droppedOffsetSyncVariant).initial dispatchInit) with
  | some f => isComplete8 f && decide ((f.mem.cell (recvOut 0 2)).readAs .nat = some recvSentinel)
  | none => Bool.false

private theorem neg1Check_true : neg1Check = Bool.true := by decide +kernel

/-- **Negative control (i) (single change: `offsetWait := false` only):**
Dropping `T.wait_ne(..., 0)` on cross-rank offsets yields a complete two-rank run whose
`recv_x[0, 2]` stays at sentinel `99 ≠ 23`, violating frozen `MoEDispatch`. -/
theorem neg_droppedOffsetSync_breaks_moeDispatch :
    ∃ sched f,
      Run (twoRankDispatchLaunch droppedOffsetSyncVariant)
        ((twoRankDispatchLaunch droppedOffsetSyncVariant).initial dispatchInit) sched f ∧
      Complete f ∧
      (f.mem.cell (recvOut 0 2)).readAs .nat = some recvSentinel ∧
      ¬ MoEDispatch twoRankRouting twoRankRows twoRankTokens (recvOfState f.mem) := by
  have hc := neg1Check_true
  unfold neg1Check at hc
  cases hEx : execAgents droppedOffsetSyncVariant neg1Sched
      ((twoRankDispatchLaunch droppedOffsetSyncVariant).initial dispatchInit) with
  | none => simp [hEx] at hc
  | some f =>
    simp [hEx, Bool.and_eq_true] at hc
    obtain ⟨hCompB, hCell⟩ := hc
    have hRun := execAgents_sound (Run.nil _) hEx
    refine ⟨_, f, hRun, complete_of_isComplete8 hRun hCompB, hCell, ?_⟩
    intro hMoE
    have hEq := hMoE.2 0 2 1 1 (by decide) ()
    simp [recvOfState, twoRankTokens, fixtureTokenVal, hCell, recvSentinel] at hEq

-- Neg Control 2 (`droppedRoomWaitVariant`, ONLY `roomWait := false`):
-- Route `(0, 1)` interleaves `sSlot0, sTail1, rWaitTail1, sSlot1 (overwrites slot 0 1 := 13!), rLdSlot0`:
-- `rLdSlot0` reads `13` instead of `11` AND has a concrete `DataRace` with `sSlot1` on `slotAddr 0 1`!
private def neg2Prefix : List Agent :=
  -- senderGroup 0 1: sStartOff (2), sEndOff (2), sSlot0 (2), sTail1 (2) -> 8 steps
  repA 8 (senderGroup 0 1) ++
  -- recvGroup 1 0: rWaitStart (2), rLdStart (2), rWaitEnd (2), rLdEnd (2), rWaitTail1 (2) -> 10 steps
  repA 10 (recvGroup 1 0) ++
  -- senderGroup 0 1: sSlot1 (2 steps -> overwrites slot 0 1 := 13 BEFORE rLdSlot0!)
  repA 2 (senderGroup 0 1) ++
  -- recvGroup 1 0: rLdSlot0 (2 steps -> reads 13!), rStOut0 (2), rStHead1 (2) -> 6 steps
  repA 6 (recvGroup 1 0) ++
  -- Finish route (0, 1) and the other 3 routes
  repA 3 (senderGroup 0 1) ++ repA 9 (recvGroup 1 0) ++
  repA 9 (senderGroup 0 0) ++ repA 17 (recvGroup 0 0) ++
  repA 8 (senderGroup 1 0) ++ repA 16 (recvGroup 0 1) ++
  repA 5 (senderGroup 1 0) ++ repA 9 (recvGroup 0 1) ++
  repA 9 (senderGroup 1 1) ++ repA 17 (recvGroup 1 1)

private def neg2Check : Bool :=
  match execAgents droppedRoomWaitVariant neg2Prefix
      ((twoRankDispatchLaunch droppedRoomWaitVariant).initial dispatchInit) with
  | some f => isComplete8 f && decide ((f.mem.cell (recvOut 1 0)).readAs .nat = some 13)
  | none => Bool.false

private theorem neg2Check_true : neg2Check = Bool.true := by decide +kernel

/-- **Negative control (ii) (single change: `roomWait := false` only):**
Dropping `T.wait_ge(head, 1)` lets sender `(0, 1)` overwrite `slot[0, 1]` with round-1
token `13` before receiver `(1, 0)` drains round 0, yielding corrupted `recv_x[1, 0] = 13 ≠ 11`
and violating frozen `MoEDispatch`. -/
theorem neg_droppedRoomWait_breaks_moeDispatch :
    ∃ sched f,
      Run (twoRankDispatchLaunch droppedRoomWaitVariant)
        ((twoRankDispatchLaunch droppedRoomWaitVariant).initial dispatchInit) sched f ∧
      Complete f ∧
      (f.mem.cell (recvOut 1 0)).readAs .nat = some 13 ∧
      ¬ MoEDispatch twoRankRouting twoRankRows twoRankTokens (recvOfState f.mem) := by
  have hc := neg2Check_true
  unfold neg2Check at hc
  cases hEx : execAgents droppedRoomWaitVariant neg2Prefix
      ((twoRankDispatchLaunch droppedRoomWaitVariant).initial dispatchInit) with
  | none => simp [hEx] at hc
  | some f =>
    simp [hEx, Bool.and_eq_true] at hc
    obtain ⟨hCompB, hCell⟩ := hc
    have hRun := execAgents_sound (Run.nil _) hEx
    refine ⟨_, f, hRun, complete_of_isComplete8 hRun hCompB, hCell, ?_⟩
    intro hMoE
    have hEq := hMoE.2 1 0 0 0 (by decide) ()
    simp [recvOfState, twoRankTokens, fixtureTokenVal, hCell] at hEq

-- Neg Control 3 (`unrepairedHeadModeVariant`, ONLY `headMode := .atomic .sys .relaxed` — G2(a)!):
-- Normal sequential prefix on route `(0, 1)` through `sSlot1` (just 29 steps!) produces a
-- concrete cross-rank `DataRace` (`¬ DRF`) on `slotAddr 0 1` between `rLdSlot0` and `sSlot1`
-- because `st head 1 (.atomic .sys .relaxed)` creates NO `SyncEdge` out of `recvGroup 1 0`!
private def neg3Prefix : List Agent :=
  repA 8 (senderGroup 0 1) ++
  repA 16 (recvGroup 1 0) ++
  repA 4 (senderGroup 0 1)

private def isIssuedLdPlain (a : Agent) (p : Addr) : Option Occurrence → Bool
  | some (.issued a' ⟨b, .access .load p' .plain, .noValue⟩) =>
    decide (a' = a) && decide (b = a) && decide (p' = p)
  | _ => Bool.false

private def isIssuedStNat (a : Agent) (p : Addr) (m : Mode) (n : Nat) : Option Occurrence → Bool
  | some (.issued a' ⟨b, .access .store p' m', .store val⟩) =>
    decide (a' = a) && decide (b = a) && decide (p' = p) && decide (m' = m) && decide (val.readAs .nat = some n)
  | _ => Bool.false

private def isIssuedLdMode (a : Agent) (p : Addr) (m : Mode) : Option Occurrence → Bool
  | some (.issued a' ⟨b, .access .load p' m', .noValue⟩) =>
    decide (a' = a) && decide (b = a) && decide (p' = p) && decide (m' = m)
  | _ => Bool.false

private def neg3Check : Bool :=
  match execAgents unrepairedHeadModeVariant neg3Prefix
      ((twoRankDispatchLaunch unrepairedHeadModeVariant).initial dispatchInit) with
  | some f =>
    isIssuedLdPlain (recvGroup 1 0) (slotAddr 0 1) f.history[19]? &&
    isIssuedStNat (senderGroup 0 1) (slotAddr 0 1) .plain 13 f.history[27]? &&
    f.history.all fun x =>
      if x.program? = some (recvGroup 1 0) then
        match x with
        | .segment _ _ _ => Bool.true
        | .issued _ e => eventNoRelease e.event && e.event.bump?.isNone &&
            (match e.event with | .initiate _ => Bool.false | _ => Bool.true)
        | .delivered _ _ _ => Bool.false
      else Bool.true
  | none => Bool.false

private theorem neg3Check_true : neg3Check = Bool.true := by decide +kernel

/-- **Negative control (iii) (single change, G2(a): `headMode := .atomic .sys .relaxed` only):**
With unrepaired `sem="relaxed"` on `channel_head_idx` (`DD:511` / `DD:740`), even a normal
in-order execution of route `(0, 1)` exhibits a concrete cross-rank `DataRace` (`¬ DRF`)
between round-0 receiver `ld(slot[0,1])` and round-1 sender `st(slot[0,1], 13)`, because
the relaxed head store forms no `SyncEdge` out of `recvGroup 1 0`. -/
theorem neg_unrepairedHeadMode_dataRace :
    ¬ DRF (twoRankDispatchLaunch unrepairedHeadModeVariant) dispatchInit := by
  intro hDRF
  have hc := neg3Check_true
  unfold neg3Check at hc
  cases hEx : execAgents unrepairedHeadModeVariant neg3Prefix
      ((twoRankDispatchLaunch unrepairedHeadModeVariant).initial dispatchInit) with
  | none => simp [hEx] at hc
  | some f =>
    simp only [hEx, Bool.and_eq_true, List.all_eq_true] at hc
    obtain ⟨⟨hAt19B, hAt27B⟩, hNoRelAll⟩ := hc
    have hRun := execAgents_sound (Run.nil _) hEx
    cases h19 : f.history[19]? with
    | none => simp [h19, isIssuedLdPlain] at hAt19B
    | some x19 =>
      cases x19 with
      | segment _ _ _ | delivered _ _ _ => simp [h19, isIssuedLdPlain] at hAt19B
      | issued a19 e19 =>
        rcases e19 with ⟨b19, ev19, d19⟩
        cases ev19 <;> simp [h19, isIssuedLdPlain] at hAt19B
        rename_i ak19 p19 m19
        cases ak19 <;> cases m19 <;> cases d19 <;> simp at hAt19B
        rcases hAt19B with ⟨⟨rfl, rfl⟩, rfl⟩
        cases h27 : f.history[27]? with
        | none => simp [h27, isIssuedStNat] at hAt27B
        | some x27 =>
          cases x27 with
          | segment _ _ _ | delivered _ _ _ => simp [h27, isIssuedStNat] at hAt27B
          | issued a27 e27 =>
            rcases e27 with ⟨b27, ev27, d27⟩
            cases ev27 <;> simp [h27, isIssuedStNat] at hAt27B
            rename_i ak27 p27 m27
            cases ak27 <;> cases d27 <;> simp at hAt27B
            rcases hAt27B with ⟨⟨⟨⟨rfl, rfl⟩, rfl⟩, rfl⟩, _⟩
            apply hDRF _ f hRun
            refine ⟨19, 27, _, _, slotAddr 0 1, .load, .store, .plain, .plain,
              by omega, h19, h27, by simp [Occurrence.access, Event.accesses],
              by simp [Occurrence.access, Event.accesses], Or.inr rfl, ?_, ?_⟩
            · rintro ⟨_, _, _, _, h, _⟩
            · intro hHB
              have hNoRel : ∀ (k : Nat) (x : Occurrence), f.history[k]? = some x → x.program? = some (recvGroup 1 0) →
                  (∀ e, x.event? = some e →
                    eventNoRelease e.2 = Bool.true ∧ e.2.bump? = none ∧ (∀ t, e.2 ≠ .initiate t)) ∧
                  (∀ b t s, x ≠ .delivered b t s) := by
                intro k x hkx hpx
                have hMem : x ∈ f.history := List.mem_of_getElem? hkx
                have hB := hNoRelAll x hMem
                simp only [hpx, ↓reduceIte] at hB
                cases x with
                | segment => exact ⟨fun _ he => (by cases he), fun _ _ _ h => (by cases h)⟩
                | issued _ e =>
                  simp only [Bool.and_eq_true, Option.isNone_iff_eq_none] at hB
                  refine ⟨fun e' he => ?_, fun _ _ _ h => by cases h⟩
                  simp [Occurrence.event?] at he; rcases he with rfl
                  refine ⟨hB.1.1, hB.1.2, fun t ht => ?_⟩
                  have := hB.2; dsimp only at ht; rw [ht] at this; cases this
                | delivered => simp at hB
              have hEqProg := no_hb_out_of_agent hNoRel h19 rfl h27 hHB
              simp [Occurrence.program?, senderGroup, recvGroup] at hEqProg

-- Neg Control 4 (`unmodifiedOffsetLdVariant`, ONLY `offsetLdMode := .atomic .gpu .relaxed` — A7!):
-- `senderGroup 1 0` writes `startOff 1 0` (`.atomic .sys .relaxed`), then `recvGroup 0 1`
-- passes `waitNeZero` and loads `startOff 1 0` with unmodified `scope="gpu"` (`.atomic .gpu .relaxed`).
-- No `SyncEdge` leaves `senderGroup 1 0` (its only writes so far are `sys.relaxed`), and
-- `Scope.gpu.covers (senderGroup 1 0) (recvGroup 0 1) = False`, giving a concrete cross-rank `DataRace`!
private def neg4Prefix : List Agent :=
  repA 2 (senderGroup 1 0) ++
  repA 4 (recvGroup 0 1)

private def neg4Check : Bool :=
  match execAgents unmodifiedOffsetLdVariant neg4Prefix
      ((twoRankDispatchLaunch unmodifiedOffsetLdVariant).initial dispatchInit) with
  | some f =>
    isIssuedStNat (senderGroup 1 0) (startOff 1 0) sysRlx 2 f.history[1]? &&
    isIssuedLdMode (recvGroup 0 1) (startOff 1 0) (.atomic .gpu .relaxed) f.history[5]? &&
    f.history.all fun x =>
      if x.program? = some (senderGroup 1 0) then
        match x with
        | .segment _ _ _ => Bool.true
        | .issued _ e => eventNoRelease e.event && e.event.bump?.isNone &&
            (match e.event with | .initiate _ => Bool.false | _ => Bool.true)
        | .delivered _ _ _ => Bool.false
      else Bool.true
  | none => Bool.false

private theorem neg4Check_true : neg4Check = Bool.true := by decide +kernel

/-- **Negative control (iv) (single change, A7: `offsetLdMode := .atomic .gpu .relaxed` only):**
Unmodified `T.ld(..., sem="volatile")` defaulting to `scope="gpu"` (`DD:432, 434, 674, 676`)
produces a concrete cross-rank `DataRace` (`¬ DRF`) on `startOff 1 0` against the sender's
`scope="sys"` offset store, because `Scope.gpu` does not cover agents on different ranks. -/
theorem neg_unmodifiedOffsetLd_dataRace :
    ¬ DRF (twoRankDispatchLaunch unmodifiedOffsetLdVariant) dispatchInit := by
  intro hDRF
  have hc := neg4Check_true
  unfold neg4Check at hc
  cases hEx : execAgents unmodifiedOffsetLdVariant neg4Prefix
      ((twoRankDispatchLaunch unmodifiedOffsetLdVariant).initial dispatchInit) with
  | none => simp [hEx] at hc
  | some f =>
    simp only [hEx, Bool.and_eq_true, List.all_eq_true] at hc
    obtain ⟨⟨hAt1B, hAt5B⟩, hNoRelAll⟩ := hc
    have hRun := execAgents_sound (Run.nil _) hEx
    cases h1 : f.history[1]? with
    | none => simp [h1, isIssuedStNat] at hAt1B
    | some x1 =>
      cases x1 with
      | segment _ _ _ | delivered _ _ _ => simp [h1, isIssuedStNat] at hAt1B
      | issued a1 e1 =>
        rcases e1 with ⟨b1, ev1, d1⟩
        cases ev1 <;> simp [h1, isIssuedStNat] at hAt1B
        rename_i ak1 p1 m1
        cases ak1 <;> cases d1 <;> simp at hAt1B
        rcases hAt1B with ⟨⟨⟨⟨rfl, rfl⟩, rfl⟩, rfl⟩, _⟩
        cases h5 : f.history[5]? with
        | none => simp [h5, isIssuedLdMode] at hAt5B
        | some x5 =>
          cases x5 with
          | segment _ _ _ | delivered _ _ _ => simp [h5, isIssuedLdMode] at hAt5B
          | issued a5 e5 =>
            rcases e5 with ⟨b5, ev5, d5⟩
            cases ev5 <;> simp [h5, isIssuedLdMode] at hAt5B
            rename_i ak5 p5 m5
            cases ak5 <;> cases d5 <;> simp at hAt5B
            rcases hAt5B with ⟨⟨⟨rfl, rfl⟩, rfl⟩, rfl⟩
            apply hDRF _ f hRun
            refine ⟨1, 5, _, _, startOff 1 0, .store, .load, sysRlx, .atomic .gpu .relaxed,
              by omega, h1, h5, by simp [Occurrence.access, Event.accesses],
              by simp [Occurrence.access, Event.accesses], Or.inl rfl, ?_, ?_⟩
            · simp [Mode.AtomicFor, Occurrence.owner, senderGroup, recvGroup, Scope.covers, Agent.rankOf, sysRlx]
            · intro hHB
              have hNoRel : ∀ (k : Nat) (x : Occurrence), f.history[k]? = some x → x.program? = some (senderGroup 1 0) →
                  (∀ e, x.event? = some e →
                    eventNoRelease e.2 = Bool.true ∧ e.2.bump? = none ∧ (∀ t, e.2 ≠ .initiate t)) ∧
                  (∀ b t s, x ≠ .delivered b t s) := by
                intro k x hkx hpx
                have hMem : x ∈ f.history := List.mem_of_getElem? hkx
                have hB := hNoRelAll x hMem
                simp only [hpx, ↓reduceIte] at hB
                cases x with
                | segment => exact ⟨fun _ he => (by cases he), fun _ _ _ h => (by cases h)⟩
                | issued _ e =>
                  simp only [Bool.and_eq_true, Option.isNone_iff_eq_none] at hB
                  refine ⟨fun e' he => ?_, fun _ _ _ h => by cases h⟩
                  simp [Occurrence.event?] at he; rcases he with rfl
                  refine ⟨hB.1.1, hB.1.2, fun t ht => ?_⟩
                  have := hB.2; dsimp only at ht; rw [ht] at this; cases this
                | delivered => simp at hB
              have hEqProg := no_hb_out_of_agent hNoRel h1 rfl h5 hHB
              simp [Occurrence.program?, senderGroup, recvGroup] at hEqProg

/-- **Negative control (v) (single change: `symmetric := false` only):**
With a non-symmetric heap (`symm _ = false`), `senderGroup 0 1`'s cross-rank store to
`startOff 0 1` on rank 1 triggers an S4 `Fault` after 1 step (`¬ Safe`). -/
theorem neg_nonSymmetric_fault :
    ∃ sched f,
      Run (twoRankDispatchLaunch nonSymmetricVariant)
        ((twoRankDispatchLaunch nonSymmetricVariant).initial dispatchInit) sched f ∧
      Fault (twoRankDispatchLaunch nonSymmetricVariant) f := by
  have hAt0 : ((twoRankDispatchLaunch nonSymmetricVariant).initial dispatchInit).pc (senderGroup 0 1) =
      some (.ready .sStartOff) := rfl
  have hSt := step_segment_of_ready (v := nonSymmetricVariant) hAt0
  refine ⟨[.agent (senderGroup 0 1)], _, .cons hSt (.nil _), ?_⟩
  left
  refine ⟨senderGroup 0 1, _, by simp [Function.update_self, senderGroup, dispatchProgram, senderNext, routeSpec, Next.cursor]; rfl, ?_, ?_⟩
  · rintro ⟨next, hNext⟩
    cases hNext with
    | segment hAt _ _ _ _ => simp [Function.update_self, senderGroup, dispatchProgram, senderNext, routeSpec, Next.cursor] at hAt
    | fire hAt _ hFg =>
      simp [Function.update_self, senderGroup, dispatchProgram, senderNext, routeSpec, Next.cursor] at hAt
      rcases hAt with ⟨rfl, rfl, _⟩
      cases hFg with
      | cons hAcc _ _ _ _ =>
        have hBad := hAcc .store (startOff 0 1) sysRlx (by simp [stNat, Event.accesses])
        simp [AccessibleAt, Accessible, stNat, startOff, Agent.rankOf, twoRankDispatchLaunch, nonSymmetricVariant] at hBad
  · rintro ⟨_, pre, x, post, mid, vs, hEq, hFg, hAcc, _, _⟩
    cases pre with
    | nil =>
      simp only [List.nil_append, List.cons.injEq] at hEq
      rcases hEq with ⟨rfl, rfl⟩
      have hBad := hAcc .store (startOff 0 1) sysRlx (by simp [stNat, Event.accesses])
      simp [AccessibleAt, Accessible, stNat, startOff, Agent.rankOf, twoRankDispatchLaunch, nonSymmetricVariant] at hBad
    | cons y ys =>
      simp only [List.cons_append, List.cons.injEq] at hEq
      rcases hEq with ⟨rfl, hNil⟩
      cases ys <;> simp at hNil

#axiomsClean expectedDispatchObs_implies_moeDispatch
#axiomsClean twoRankDispatch_soundLaunch
#axiomsClean twoRankDispatch_drf
#axiomsClean twoRankDispatch_noFault
#axiomsClean twoRankDispatch_canComplete
#axiomsClean twoRankDispatch_completes
#axiomsClean twoRankDispatch_complete_post
#axiomsClean twoRankDispatch_implementsAll
#axiomsClean twoRankDispatch_correct
#axiomsClean neg_droppedOffsetSync_breaks_moeDispatch
#axiomsClean neg_droppedRoomWait_breaks_moeDispatch
#axiomsClean neg_unrepairedHeadMode_dataRace
#axiomsClean neg_unmodifiedOffsetLd_dataRace
#axiomsClean neg_nonSymmetric_fault

end VeriTile.Bench.TileScaleDeepEPV1.DispatchContract
