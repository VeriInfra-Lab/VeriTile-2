import VeriTile.Dist.Explore.Exhaustive
import VeriTile.Dist.Explore.Reduce
import VeriTile.Dist.HB
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.Kernels

/-! # DeepEP v1 Two-Rank Intranode Dispatch Witness (`#179`, Part 1)

Concrete two-rank (`WORLD_SIZE = 2`, `num_sms = 2`, 1 channel, 2 tokens per rank,
asymmetric routing, 1-slot ring buffer per `(src, dst)` channel queue) S4 launch
witnessing K25/K26 intranode dispatch (`dispatch_main` / `cached_dispatch_main`,
TileScale `9ba8a605d347f600a95d0275e2639cb00122c084`, `DD:270-516` and `DD:547-747`)
in the repaired **G2(a) release head-pointer + `scope="sys"` offset-handshake** variant
(`experiments/interp_gpu/deepep_v1/dispatch-release.patch`).

## Stated Boundary: Post-Notify Start-State Precondition (E-TS19)
- K23 (`notify_dispatch_main`, `DD:37-120`) and K24 (`cached_notify_dispatch_main`,
  `DD:192-210`) end with `T.barrier_blocks` (`DD:70, 99, 208`), which has **no exit
  acquire** (E-TS8 / E-TS19; proved in `Kernels.notify_barrier_blocks_no_exit_acquire`).
- This launch therefore takes the post-notify channel state (`dispatchInit`) as an
  explicit **stated boundary / start-state precondition**: zeroed
  `channel_{start,end}_offset`, `channel_head_idx`, `channel_tail_idx`, and
  host-established per-route offsets `(0,0)↦[0,1)`, `(0,1)↦[0,2)`, `(1,0)↦[1,3)`,
  `(1,1)↦[2,3)`. No proof in this file depends on `T.barrier_blocks` exit acquire.

## Concrete Wiring & Model Notes
- **Offset sentinel bijection:** `DD:314, 316, 431–436` (and `DD:584, 586, 673–678`)
  encode offset `k ≥ 0` as `-k - 1` so `0` is the uninitialized sentinel for
  `T.wait_ne(..., 0)`. Because S4 `Counter.word` stores `Nat` (`MemCell.of .nat`), this
  launch encodes `k` as `k + 1` (non-zero `Nat`, `0` sentinel) and decodes `v` as
  `v - 1`.
- **Receiver tail spin (`DD:452–458` / `DD:694–700`):** modeled as the blocking exit
  observation `.wait (.word (tailAddr s d)) .ge (round + 1) (.atomic .sys .acquire)`
  (avoiding unbounded failed-poll loops in finite-fuel exploration while preserving the
  exact `sys`-acquire synchronization edge `Kernels.dispatch_tail_wait_syncEdge`).
- **Reach and transfer counts:** `reach := .global`, zero `Transfer`s (zero `.atomic .sys`
  transfer sites), zero new `CountingEdge`s.
- **Kernel-checked vs `#guard` checks:** `twoRankDispatch_completes_witness` is fully
  kernel-checked; `twoRankDispatch_all_complete_runs_in_report` and
  `twoRankDispatch_all_complete_runs_moeDispatch` are kernel-checked theorems
  *conditional* on `(twoRankDispatchReport repairedVariant true).truncated = false` (and
  `.finals = [expectedDispatchObs]`), which `Client.lean` checks on the concrete fixture
  via `#guard` (compiled evaluation). -/

namespace VeriTile.Bench.TileScaleDeepEPV1.DispatchContract

open VeriTile.Dist VeriTile.Dist.Explore
open VeriTile.Triton (MemCell)
open VeriTile.Bench.TileScaleDeepEPV1

/-! ## 1. Agents and Concrete Global Memory Addresses -/

/-- Even block 0 on rank 0: channel-0 sender (`DD:306`, `bx % 2 == 0`). -/
def sender0 : Agent := .cta ⟨0, [0]⟩
/-- Odd block 1 on rank 0: channel-0 receiver (`DD:420`). -/
def recv0 : Agent := .cta ⟨0, [1]⟩
/-- Even block 0 on rank 1: channel-0 sender (`DD:306`, `bx % 2 == 0`). -/
def sender1 : Agent := .cta ⟨1, [0]⟩
/-- Odd block 1 on rank 1: channel-0 receiver (`DD:420`). -/
def recv1 : Agent := .cta ⟨1, [1]⟩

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

/-! ## 2. Dispatch Protocol Variants (Positive & Negative Controls) -/

structure DispatchVariant where
  /-- Enable `T.wait_ne(..., 0)` on cross-rank offsets (`DD:431, 433` / `DD:673, 675`).
  Setting `false` models missing cross-rank offset ordering (stale `0` offset read). -/
  offsetWait : Bool := Bool.true
  /-- Enable `T.wait_ge(head, 1)` room wait before ring-slot reuse (`DD:334–338` / `DD:603–607`).
  Setting `false` models dropped reuse synchronization (buffer overwrite corruption). -/
  roomWait : Bool := Bool.true
  /-- Mode of receiver `channel_head_idx` store (`DD:511` / `DD:740`):
  `.atomic .sys .release` in G2(a) `dispatch-release.patch`, `.atomic .sys .relaxed` unrepaired. -/
  headMode : Mode := .atomic .sys .release
  /-- Mode of receiver volatile offset load (`DD:432, 434` / `DD:674, 676`):
  `.atomic .sys .relaxed` in `dispatch-release.patch`, `.atomic .gpu .relaxed` unmodified. -/
  offsetLdMode : Mode := .atomic .sys .relaxed
  /-- Symmetric heap accessibility across ranks (`false` triggers cross-rank fault/deadlock). -/
  symmetric : Bool := Bool.true
  deriving DecidableEq, Repr

/-- Repaired DeepEP v1 dispatch variant (`dispatch-release.patch`: `scope="sys"` offset
loads + G2(a) `sem="release"` head stores + active offset and room waits). -/
def repairedVariant : DispatchVariant := {}

/-- Negative control 1: missing cross-rank offset synchronization (`offsetWait = false`,
unmodified `scope="gpu"` offset load) allows stale offset `0` observation and corrupted
`recv_x` placement. -/
def droppedOffsetSyncVariant : DispatchVariant :=
  { offsetWait := Bool.false, offsetLdMode := .atomic .gpu .relaxed }

/-- Negative control 2: dropped `T.wait_ge` room wait (`roomWait = false`, unrepaired
`sem="relaxed"` head store) allows sender round-1 write to overwrite round-0 payload
before the receiver drains it. -/
def droppedRoomWaitVariant : DispatchVariant :=
  { roomWait := Bool.false, headMode := .atomic .sys .relaxed }

/-- Negative control 3: non-symmetric heap (`symmetric = false`) blocks cross-rank
stores with a fault (0 complete schedules, non-empty deadlocks). -/
def nonSymmetricVariant : DispatchVariant :=
  { symmetric := Bool.false }

/-! ## 3. Program State & Per-CTA Emissions -/

/-- Per-agent program counter:
- `step`: phase index (`0..3` for senders, `0..4` for receivers);
- `localOff`, `remoteOff`: decoded start offsets read from the offset handshake;
- `pendingVal`: payload read from the ring slot to be stored into `recv_x`. -/
structure DispatchPC where
  step : Nat
  localOff : Nat := 0
  remoteOff : Nat := 0
  pendingVal : Nat := 0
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

/-- Sender CTA transitions (`sender0` on rank 0, `sender1` on rank 1).
- `step 0`: publish start/end offsets to local and remote peers (`DD:314, 316` / `DD:584, 586`).
- `step 1`: round-0 `put_warp` + `sys` release tail publish for both destinations (`DD:363–418`).
- `step 2`: (optional `T.wait_ge` room wait `DD:334–338`) + round-1 ring-slot reuse write +
  `sys` release tail publish for the 2-token cross-rank route. -/
def senderNext (v : DispatchVariant) (src : Nat) (a : Agent) (pc : DispatchPC) : Next DispatchPC :=
  let dst := 1 - src
  let (locStart, locEnd, remStart, remEnd) :=
    if src = 0 then (0, 1, 0, 2) else (2, 3, 1, 3)
  let (locTok, remTok0, remTok1) :=
    if src = 0 then (11, 11, 13) else (23, 21, 23)
  match pc.step with
  | 0 =>
    .emitGroup (stNat a (startOff src src) sysRlx (encodeOffset locStart))
      [stNat a (endOff src src) sysRlx (encodeOffset locEnd),
       stNat a (startOff src dst) sysRlx (encodeOffset remStart),
       stNat a (endOff src dst) sysRlx (encodeOffset remEnd)]
      (fun _ => { pc with step := 1 })
  | 1 =>
    .emitGroup (stNat a (slotAddr src src) .plain locTok)
      [stNat a (tailAddr src src) sysRel 1,
       stNat a (slotAddr src dst) .plain remTok0,
       stNat a (tailAddr src dst) sysRel 1]
      (fun _ => { pc with step := 2 })
  | 2 =>
    let writeAndTail := [stNat a (slotAddr src dst) .plain remTok1,
                         stNat a (tailAddr src dst) sysRel 2]
    if v.roomWait then
      .emitGroup (waitGe a (headAddr src dst) 1) writeAndTail
        (fun _ => { pc with step := 3 })
    else
      .emitGroup (stNat a (slotAddr src dst) .plain remTok1)
        [stNat a (tailAddr src dst) sysRel 2]
        (fun _ => { pc with step := 3 })
  | _ => .finish

/-- Receiver CTA transitions (`recv0` on rank 0, `recv1` on rank 1).
- `step 0`: offset handshake (`DD:431–434` / `DD:673–676`), acquire local tail (`DD:453`),
  read local ring slot (`DD:471`), publish local head (`DD:511` / `DD:740`).
- `step 1`: store local token to `recv_x[localOff]`, acquire remote tail round 0 (`tail ≥ 1`),
  read remote ring slot round 0, publish remote head `1` (`v.headMode`).
- `step 2`: store remote round-0 token to `recv_x[remoteOff]`, acquire remote tail round 1
  (`tail ≥ 2`), read remote ring slot round 1, publish remote head `2` (`v.headMode`).
- `step 3`: store remote round-1 token to `recv_x[remoteOff + 1]`. -/
def recvNext (v : DispatchVariant) (dst : Nat) (a : Agent) (pc : DispatchPC) : Next DispatchPC :=
  let src := 1 - dst
  match pc.step with
  | 0 =>
    let ldLocStart := ldCell a (startOff dst dst) v.offsetLdMode
    let ldLocEnd   := ldCell a (endOff dst dst) v.offsetLdMode
    let ldRemStart := ldCell a (startOff src dst) v.offsetLdMode
    let ldRemEnd   := ldCell a (endOff src dst) v.offsetLdMode
    let localDrain := [waitGe a (tailAddr dst dst) 1,
                       ldCell a (slotAddr dst dst) .plain,
                       stNat a (headAddr dst dst) v.headMode 1]
    if v.offsetWait then
      .emitGroup (waitNeZero a (startOff dst dst))
        ([ldLocStart, waitNeZero a (endOff dst dst), ldLocEnd,
          waitNeZero a (startOff src dst), ldRemStart,
          waitNeZero a (endOff src dst), ldRemEnd] ++ localDrain)
        (fun vs =>
          -- Indices in `vs`: 0=waitLocS, 1=ldLocS, 2=waitLocE, 3=ldLocE,
          -- 4=waitRemS, 5=ldRemS, 6=waitRemE, 7=ldRemE, 8=waitTail, 9=ldSlot, 10=stHead
          { step := 1,
            localOff := decodeOffset (readNatD (vs[1]?.join)),
            remoteOff := decodeOffset (readNatD (vs[5]?.join)),
            pendingVal := readNatD (vs[9]?.join) })
    else
      .emitGroup ldLocStart
        ([ldLocEnd, ldRemStart, ldRemEnd] ++ localDrain)
        (fun vs =>
          -- Indices in `vs`: 0=ldLocS, 1=ldLocE, 2=ldRemS, 3=ldRemE,
          -- 4=waitTail, 5=ldSlot, 6=stHead
          { step := 1,
            localOff := decodeOffset (readNatD (vs[0]?.join)),
            remoteOff := decodeOffset (readNatD (vs[2]?.join)),
            pendingVal := readNatD (vs[5]?.join) })
  | 1 =>
    .emitGroup (stNat a (recvOut dst pc.localOff) .plain pc.pendingVal)
      [waitGe a (tailAddr src dst) 1,
       ldCell a (slotAddr src dst) .plain,
       stNat a (headAddr src dst) v.headMode 1]
      (fun vs =>
        -- Indices in `vs`: 0=stLocalOut, 1=waitTail1, 2=ldSlot0, 3=stHead1
        { pc with step := 2, pendingVal := readNatD (vs[2]?.join) })
  | 2 =>
    .emitGroup (stNat a (recvOut dst pc.remoteOff) .plain pc.pendingVal)
      [waitGe a (tailAddr src dst) 2,
       ldCell a (slotAddr src dst) .plain,
       stNat a (headAddr src dst) v.headMode 2]
      (fun vs =>
        -- Indices in `vs`: 0=stRemOut0, 1=waitTail2, 2=ldSlot1, 3=stHead2
        { pc with step := 3, pendingVal := readNatD (vs[2]?.join) })
  | 3 =>
    .emitGroup (stNat a (recvOut dst (pc.remoteOff + 1)) .plain pc.pendingVal) []
      (fun _ => { pc with step := 4 })
  | _ => .finish

def dispatchProgram (v : DispatchVariant) (a : Agent) : AgentProgram DispatchPC where
  segment _ := ⟨a, some, fun _ => ∅, fun _ => ∅⟩
  next pc _ :=
    if a = sender0 then senderNext v 0 sender0 pc
    else if a = sender1 then senderNext v 1 sender1 pc
    else if a = recv0 then recvNext v 0 recv0 pc
    else if a = recv1 then recvNext v 1 recv1 pc
    else .finish

def canonicalCellWrites : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other s _ _ v h := DistState.cell_putCell_ne s h v
  local_frame s p v a := by
    unfold DistState.SameLocal DistState.view
    cases a <;> rfl
  commute s _ _ u v h := DistState.putCell_commute s h u v

/-- Two-rank DeepEP v1 intranode dispatch S4 launch (`reach := .global`,
zero transfers, zero `CountingEdge`s). -/
def twoRankDispatchLaunch (v : DispatchVariant) : Launch DispatchPC where
  program := dispatchProgram v
  start a :=
    if a = sender0 ∨ a = recv0 ∨ a = sender1 ∨ a = recv1 then some ⟨0, 0, 0, 0⟩
    else none
  symm _ := v.symmetric
  reach := .global
  gridRank _ := 2
  abstractInitial _ := 0
  roster _ := none
  cells := canonicalCellWrites

/-! ## 4. Post-Notify Initial State & Observation Vector -/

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

/-- Unique expected final observation matching `twoRankExpectedRecv` and full ring drain. -/
def expectedDispatchObs : Observation :=
  [("r0_row0", some 11), ("r0_row1", some 21), ("r0_row2", some 23),
   ("r1_row0", some 11), ("r1_row1", some 13), ("r1_row2", some 23),
   ("tail_0_0", some 1), ("tail_0_1", some 2),
   ("tail_1_0", some 2), ("tail_1_1", some 1),
   ("head_0_0", some 1), ("head_0_1", some 2),
   ("head_1_0", some 2), ("head_1_1", some 1)]

/-! ## 5. `Explorable`, `ReduceSound`, and Exhaustive Explorer Report -/

def twoRankDispatchExplorable (v : DispatchVariant) : Explorable (twoRankDispatchLaunch v) where
  agents := [sender0, recv0, sender1, recv1]
  starts a h := by
    by_cases e : a = sender0 ∨ a = recv0 ∨ a = sender1 ∨ a = recv1
    · rcases e with rfl | rfl | rfl | rfl <;> simp
    · simp [twoRankDispatchLaunch, e] at h
  footprint _ _ _ := []
  footprint_iff _ _ _ _ := by simp [twoRankDispatchLaunch, dispatchProgram]

theorem twoRankDispatchReduceSound (v : DispatchVariant) : ReduceSound (twoRankDispatchLaunch v) where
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

/-- Exhaustive explorer report (step budget `40` covers all 32 steps of any complete run). -/
def twoRankDispatchReport (v : DispatchVariant) (reduce := Bool.true) : Report :=
  explore (twoRankDispatchExplorable v) dispatchInit dispatchObs 40 reduce

/-! ## 6. Bridge from Final Physical State to Frozen `MoEDispatch` -/

/-- Read the real-valued `recv_x` tensor out of a `DistState`. -/
noncomputable def recvOfState (s : DistState) : RankTensor 2 (Nat × Unit) :=
  fun d i =>
    if i.1 < 3 then ((s.cell (recvOut d.val i.1)).readAs .nat |>.getD 0 : ℝ) else 0

/-- If a final configuration `f` matches `expectedDispatchObs`, then its physical `recv_x`
cells satisfy the repository's frozen `MoEDispatch` specification on `twoRankRouting`,
`twoRankRows`, and `twoRankTokens`. -/
theorem expectedDispatchObs_implies_moeDispatch (f : Config DispatchPC)
    (hObs : observe dispatchObs f = expectedDispatchObs) :
    MoEDispatch twoRankRouting twoRankRows twoRankTokens (recvOfState f.mem) := by
  simp only [observe, dispatchObs, expectedDispatchObs, List.map, List.cons.injEq,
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

/-! ## 7. Kernel-Checked Completing Schedule Witness -/

private def agentChoiceEq : Choice → Choice → Bool
  | .agent a, .agent b => decide (a = b)
  | _, _ => Bool.false

private theorem agentChoiceEq_eq {x y : Choice} (h : agentChoiceEq x y = Bool.true) : x = y := by
  cases x <;> cases y <;> simp [agentChoiceEq] at h
  exact congrArg Choice.agent h

/-- Execute one concrete `Choice` using `Explorable.moves` (selecting the matching move). -/
private def execChoice (v : DispatchVariant) (c : Choice) (s : Config DispatchPC) :
    Option (Config DispatchPC) :=
  ((twoRankDispatchExplorable v).moves s).find? (fun m => agentChoiceEq m.1 c) |>.map Prod.snd

private theorem execChoice_sound (v : DispatchVariant) {c : Choice} {s t : Config DispatchPC}
    (h : execChoice v c s = some t) : step (twoRankDispatchLaunch v) s c t := by
  unfold execChoice at h
  cases hf : ((twoRankDispatchExplorable v).moves s).find? (fun m => agentChoiceEq m.1 c) with
  | none => simp [hf] at h
  | some m =>
    simp [hf] at h
    subst h
    have hmem : m ∈ (twoRankDispatchExplorable v).moves s := List.mem_of_find?_eq_some hf
    have hpred := List.find?_some hf
    have heq : m.1 = c := agentChoiceEq_eq hpred
    rw [← heq]
    exact (twoRankDispatchExplorable v).moves_sound hmem

/-- Execute a concrete schedule step-by-step via `execChoice`. -/
private def execSched (v : DispatchVariant) :
    Schedule → Config DispatchPC → Option (Config DispatchPC)
  | [], s => some s
  | c :: cs, s => (execChoice v c s).bind (execSched v cs)

private theorem execSched_sound (v : DispatchVariant) :
    ∀ {cs : Schedule} {s t : Config DispatchPC},
      execSched v cs s = some t → Run (twoRankDispatchLaunch v) s cs t
  | [], _, _, h => by cases h; exact .nil _
  | c :: cs, s, t, h => by
    simp only [execSched, Option.bind_eq_some_iff] at h
    obtain ⟨mid, h1, h2⟩ := h
    exact .cons (execChoice_sound v h1) (execSched_sound v h2)

/-- Decidable completeness predicate on the four active CTAs (with empty `pending`). -/
private def isComplete4 (s : Config DispatchPC) : Bool :=
  s.pending.isEmpty &&
  [sender0, recv0, sender1, recv1].all fun a => (s.pc a).isNone

private theorem complete_of_isComplete4 {v : DispatchVariant} {cs : Schedule}
    {s : Config DispatchPC}
    (hRun : Run (twoRankDispatchLaunch v) ((twoRankDispatchLaunch v).initial dispatchInit) cs s)
    (hComp : isComplete4 s = Bool.true) : Complete s := by
  simp only [isComplete4, Bool.and_eq_true, List.isEmpty_iff, List.all_eq_true,
    List.mem_cons, List.not_mem_nil, or_false, Option.isNone_iff_eq_none] at hComp
  obtain ⟨hPend, hDone⟩ := hComp
  have hNoOther : ∀ a, a ≠ sender0 → a ≠ recv0 → a ≠ sender1 → a ≠ recv1 → s.pc a = none := by
    have hPres : ∀ {u w : Config DispatchPC} {xs : Schedule},
        Run (twoRankDispatchLaunch v) u xs w →
        (∀ a, a ≠ sender0 → a ≠ recv0 → a ≠ sender1 → a ≠ recv1 → u.pc a = none) →
        (∀ a, a ≠ sender0 → a ≠ recv0 → a ≠ sender1 → a ≠ recv1 → w.pc a = none) := by
      intro u w xs hR hU
      induction hR with
      | nil => exact hU
      | cons hst _ ih =>
        apply ih
        intro a ha0 ha1 ha2 ha3
        cases hst with
        | segment ready _ _ _ _ =>
          simp only [Function.update]
          split_ifs with heq
          · subst heq; rw [hU _ ha0 ha1 ha2 ha3] at ready; cases ready
          · exact hU _ ha0 ha1 ha2 ha3
        | fire waiting _ _ =>
          simp only [Function.update]
          split_ifs with heq
          · subst heq; rw [hU _ ha0 ha1 ha2 ha3] at waiting; cases waiting
          · exact hU _ ha0 ha1 ha2 ha3
        | deliver => exact hU _ ha0 ha1 ha2 ha3
    exact hPres hRun (fun a ha0 ha1 ha2 ha3 => by
      simp [Launch.initial, twoRankDispatchLaunch, ha0, ha1, ha2, ha3])
  refine ⟨fun a => ?_, fun o ho => by rw [hPend] at ho; cases ho⟩
  by_cases h0 : a = sender0
  · subst h0; exact hDone sender0 (Or.inl rfl)
  · by_cases h1 : a = recv0
    · subst h1; exact hDone recv0 (Or.inr (Or.inl rfl))
    · by_cases h2 : a = sender1
      · subst h2; exact hDone sender1 (Or.inr (Or.inr (Or.inl rfl)))
      · by_cases h3 : a = recv1
        · subst h3; exact hDone recv1 (Or.inr (Or.inr (Or.inr rfl)))
        · exact hNoOther a h0 h1 h2 h3

/-- Explicit completing 32-step schedule for the two-rank dispatch witness:
1. Both senders emit offsets and round-0 payloads (`11` to ranks 0,1; `23, 21` to ranks 1,0).
2. Both receivers complete offset handshake, drain local and remote round-0 payloads, and
   publish `head = 1` with G2(a) `sys` release.
3. Both senders pass `T.wait_ge(head, 1)` and emit round-1 reuse payloads (`13` to rank 1,
   `23` to rank 0) with `sys` release `tail = 2`.
4. Both receivers acquire `tail = 2`, drain round-1 payloads, publish `head = 2`, store
   the final `recv_x` rows, and finish. -/
def witnessSchedule : Schedule :=
  [ -- sender0 step 0 (seg + fire), step 1 (seg + fire)
    .agent sender0, .agent sender0, .agent sender0, .agent sender0,
    -- sender1 step 0 (seg + fire), step 1 (seg + fire)
    .agent sender1, .agent sender1, .agent sender1, .agent sender1,
    -- recv0 step 0 (seg + fire), step 1 (seg + fire) -> publishes head_1_0 = 1
    .agent recv0, .agent recv0, .agent recv0, .agent recv0,
    -- recv1 step 0 (seg + fire), step 1 (seg + fire) -> publishes head_0_1 = 1
    .agent recv1, .agent recv1, .agent recv1, .agent recv1,
    -- sender0 step 2 (seg + fire: wait_ge head_0_1 >= 1, slot := 13, tail := 2) + finish seg
    .agent sender0, .agent sender0, .agent sender0,
    -- sender1 step 2 (seg + fire: wait_ge head_1_0 >= 1, slot := 23, tail := 2) + finish seg
    .agent sender1, .agent sender1, .agent sender1,
    -- recv0 step 2 (seg + fire), step 3 (seg + fire), finish seg
    .agent recv0, .agent recv0, .agent recv0, .agent recv0, .agent recv0,
    -- recv1 step 2 (seg + fire), step 3 (seg + fire), finish seg
    .agent recv1, .agent recv1, .agent recv1, .agent recv1, .agent recv1 ]

private def witnessCheck : Bool :=
  match execSched repairedVariant witnessSchedule
      ((twoRankDispatchLaunch repairedVariant).initial dispatchInit) with
  | some f => isComplete4 f && decide (observe dispatchObs f = expectedDispatchObs)
  | none => Bool.false

private theorem witnessCheck_true : witnessCheck = Bool.true := by
  decide +kernel

/-- **Kernel-checked completing schedule witness:**
`twoRankDispatchLaunch repairedVariant` reaches a `Complete` final configuration from
`dispatchInit` along `witnessSchedule` whose observed final state equals
`expectedDispatchObs` and whose physical `recv_x` matrix satisfies the repository's
frozen `MoEDispatch` specification. -/
theorem twoRankDispatch_completes_witness :
    ∃ f, Run (twoRankDispatchLaunch repairedVariant)
           ((twoRankDispatchLaunch repairedVariant).initial dispatchInit)
           witnessSchedule f ∧
         Complete f ∧
         observe dispatchObs f = expectedDispatchObs ∧
         MoEDispatch twoRankRouting twoRankRows twoRankTokens (recvOfState f.mem) := by
  have hc := witnessCheck_true
  unfold witnessCheck at hc
  cases hExec : execSched repairedVariant witnessSchedule
      ((twoRankDispatchLaunch repairedVariant).initial dispatchInit) with
  | none => simp [hExec] at hc
  | some f =>
    simp [hExec, Bool.and_eq_true] at hc
    obtain ⟨hComp, hObs⟩ := hc
    have hRun := execSched_sound repairedVariant hExec
    exact ⟨f, hRun, complete_of_isComplete4 hRun hComp, hObs,
      expectedDispatchObs_implies_moeDispatch f hObs⟩

/-! ## 8. Conditional Exhaustive Lifting Theorems -/

/-- **Conditional exhaustive lifting theorem:**
When the reduced explorer report is non-truncated (`truncated = false`, checked on the
concrete fixture via `#guard` in `Client.lean`), EVERY complete S4 run of
`twoRankDispatchLaunch repairedVariant` from `dispatchInit` ends in an observation
present in `(twoRankDispatchReport repairedVariant true).finals`. -/
theorem twoRankDispatch_all_complete_runs_in_report
    (hExh : (twoRankDispatchReport repairedVariant Bool.true).truncated = Bool.false)
    {cs : Schedule} {f : Config DispatchPC}
    (hRun : Run (twoRankDispatchLaunch repairedVariant)
      ((twoRankDispatchLaunch repairedVariant).initial dispatchInit) cs f)
    (hFin : Complete f) :
    observe dispatchObs f ∈ (twoRankDispatchReport repairedVariant Bool.true).finals :=
  explore_reduce_complete (twoRankDispatchReduceSound repairedVariant)
    (twoRankDispatchExplorable repairedVariant) hExh hRun hFin

/-- **Conditional `MoEDispatch` lifting theorem:**
When the reduced explorer report is non-truncated and its unique final observation is
`expectedDispatchObs` (both checked via `#guard` in `Client.lean`), EVERY complete S4
run of `twoRankDispatchLaunch repairedVariant` from `dispatchInit` satisfies the
repository's frozen `MoEDispatch` specification. -/
theorem twoRankDispatch_all_complete_runs_moeDispatch
    (hExh : (twoRankDispatchReport repairedVariant Bool.true).truncated = Bool.false)
    (hFinals : (twoRankDispatchReport repairedVariant Bool.true).finals = [expectedDispatchObs])
    {cs : Schedule} {f : Config DispatchPC}
    (hRun : Run (twoRankDispatchLaunch repairedVariant)
      ((twoRankDispatchLaunch repairedVariant).initial dispatchInit) cs f)
    (hFin : Complete f) :
    MoEDispatch twoRankRouting twoRankRows twoRankTokens (recvOfState f.mem) := by
  have hMem := twoRankDispatch_all_complete_runs_in_report hExh hRun hFin
  rw [hFinals, List.mem_singleton] at hMem
  exact expectedDispatchObs_implies_moeDispatch f hMem

#axiomsClean twoRankDispatchReduceSound
#axiomsClean expectedDispatchObs_implies_moeDispatch
#axiomsClean twoRankDispatch_completes_witness
#axiomsClean twoRankDispatch_all_complete_runs_in_report
#axiomsClean twoRankDispatch_all_complete_runs_moeDispatch

end VeriTile.Bench.TileScaleDeepEPV1.DispatchContract
