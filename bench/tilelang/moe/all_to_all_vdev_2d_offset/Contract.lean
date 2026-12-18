import bench.tilelang.moe.all_to_all_vdev_2d_offset.Kernels
import VeriTile.Dist.Explore.Exhaustive
import VeriTile.Dist.Explore.Reduce
import VeriTile.Dist.Explore.Sample

/-!
# K-M.19 (#284): TileScale `all_to_all_vdev_2d_offset` — Two-Rank S4 Distributed Contract

Defines the two-rank S4 distributed launch `twoRankLaunch` (`reach := .global`, zero
`CountingEdge`s, zero `.atomic .sys` transfer sites) transcribing all four phases of
`all_to_all_vdev_2d_offset.py` on the asymmetric variable-size fixture `TWO_RANK_FIXTURE`:

- **Step 0 (Phases 1–2):** outgoing prefix scan (`in_splits` → `in_offsets`) and plain
  peer-remapped stores of `(out_splits, source_offset)` (`T.st`, `"gpu"`, `"weak"`).
- **Step 1 (Phase 2 CTA handoff + release):** `T.sync_threads()` (`phase` arrive/await)
  followed by system-scope release publication of `meta_flags[rank]` on the peer rank.
- **Step 2 (Phase 2 acquire wait):** `T.wait_eq(meta_flags[peer], metaTarget, scope="sys",
  semantics="acquire")` (skipped in the `metaWait = false` negative control).
- **Step 3 (Phase 3 incoming scan):** dynamic load of received `out_splits` and
  `source_offset` from memory, computing `local_split_offset := exclusiveScan out_splits`.
- **Step 4 (Phase 4 Loop 1 `T.get_block` loads):** store `local_split_offset` and issue
  W1 plain loads from peer `send_data` in D2 round-robin task order using the dynamically
  loaded `(out_splits, source_offset, local_split_offset)`.
- **Step 5 (Phase 4 Loop 1 stores + `cw` Loop 2 writeback + completion release):** write
  pulled rows to `recv_data`, CTA barrier, write back `local_split_offset` into
  `source_offset`, and publish `comp_flags[rank]` with system-scope release.
- **Step 6 (Phase 4 completion acquire wait):** `T.wait_eq(comp_flags[peer], 1,
  scope="sys", semantics="acquire")` (skipped in the `compWait = false` negative control).
- **Step 7 (Post-completion `send_data` buffer reuse):** overwrite `send_data[rank, 0]` and
  `send_data[rank, 6]` with sentinel `999` to model symmetric send-buffer reuse after the
  collective returns.

Proves `Explorable`, `ReduceSound`, lifting of exhaustive `VeriTile.Dist.Explore.explore`
to all complete S4 `Run`s (`twoRank_explore_complete`), plus kernel-checked schedule
witnesses for the normal completing run and negative controls (`metaWait = false`,
`compWait = false`, `symmetric = false`).
-/

namespace VeriTile.Bench.TileScale.AllToAllVdev2DOffset

open VeriTile.Dist VeriTile.Dist.Explore
open VeriTile.Triton (MemCell)

/-! ## Two-Rank Distributed S4 Launch -/

def ctaOf (r : Nat) : Cta := ⟨r, [0]⟩
def rank0 : Agent := .cta (ctaOf 0)
def rank1 : Agent := .cta (ctaOf 1)

def inSplitsAddr (r k : Nat) : Addr := ⟨.global r, "in_splits", k⟩
def inOffsetsAddr (r k : Nat) : Addr := ⟨.global r, "in_offsets", k⟩
def outSplitsAddr (r k : Nat) : Addr := ⟨.global r, "out_splits", k⟩
def sourceOffsetAddr (r k : Nat) : Addr := ⟨.global r, "source_offset", k⟩
def localOffsetAddr (r k : Nat) : Addr := ⟨.global r, "local_split_offset", k⟩
def metaFlagAddr (r peer : Nat) : Addr := ⟨.global r, "meta_flags", peer⟩
def compFlagAddr (r peer : Nat) : Addr := ⟨.global r, "comp_flags", peer⟩
def sendDataAddr (r idx : Nat) : Addr := ⟨.global r, "send_data", idx⟩
def recvDataAddr (r idx : Nat) : Addr := ⟨.global r, "recv_data", idx⟩

/-- Configuration switches for the two-rank S4 launch and its negative controls. -/
structure Variant where
  /-- Phase 2 cross-rank acquire wait on `meta_flags`. -/
  metaWait : Bool := Bool.true
  /-- Phase 4 cross-rank completion acquire wait on `comp_flags`. -/
  compWait : Bool := Bool.true
  /-- Expected flag value for `meta_flags` wait (`99` forces deadlock). -/
  metaTarget : Nat := 1
  /-- Symmetric peer heap reachability (`Bool.false` triggers remote access fault). -/
  symmetric : Bool := Bool.true
  deriving DecidableEq, Repr

def defaultVariant : Variant := {}
def noMetaWaitVariant : Variant := { metaWait := Bool.false }
def noCompWaitVariant : Variant := { compWait := Bool.false }
def deadlockMetaVariant : Variant := { metaTarget := 99 }
def nonSymmetricVariant : Variant := { symmetric := Bool.false }

/-- Per-rank dynamic program counter carrying the values loaded during execution. -/
structure RankPC where
  step : Nat := 0
  outSplits : List Nat := []
  srcOffsets : List Nat := []
  localOffsets : List Nat := []
  pulledVals : List (Nat × Nat) := []
  deriving DecidableEq, Repr

private def decodeNatCell (c : Option MemCell) : Nat :=
  (c.bind fun x => x.readAs .nat).getD 0

private def phaseArrive (r : Nat) : Emission :=
  ⟨.cta (ctaOf r), .bump ⟨.phase (ctaOf r) 0, .add, 1, .atomic .cta .release⟩, .noValue⟩

private def phaseAwait (r n : Nat) : Emission :=
  ⟨.cta (ctaOf r), .wait (.phase (ctaOf r) 0) .ge n (.atomic .cta .acquire), .noValue⟩

/-- Step 0 emissions: Phase 1 outgoing prefix scan stores (`in_offsets`) and Phase 2
plain peer-remapped metadata stores (`out_splits`, `source_offset`). -/
private def step0Emissions (r : Nat) : List Emission :=
  let a : Agent := .cta (ctaOf r)
  let splits := fixtureInSplits.getD r []
  let offs := exclusiveScan splits
  let localStores := (List.range fixtureNSplits).map fun k =>
    ⟨a, .access .store (inOffsetsAddr r k) .plain, .store (.of .nat (offs.getD k 0))⟩
  let remoteStores := (List.range fixtureNSplits).flatMap fun idx =>
    let peerOff := idx / fixtureExpertsPerRank
    let peer := (r + peerOff) % fixtureWorldSize
    let e := idx % fixtureExpertsPerRank
    let dstOff := e * fixtureWorldSize + r
    let ldIdx := peer * fixtureExpertsPerRank + e
    let sVal := splits.getD ldIdx 0
    let oVal := offs.getD ldIdx 0
    [ ⟨a, .access .store (outSplitsAddr peer dstOff) .plain, .store (.of .nat sVal)⟩,
      ⟨a, .access .store (sourceOffsetAddr peer dstOff) .plain, .store (.of .nat oVal)⟩ ]
  localStores ++ remoteStores

/-- Dynamic pull plan for Phase 4 Loop 1 in D2 round-robin order `task_id = (idx + r) % 4`:
returns `(remoteSendAddr, localRecvElemIdx)` for every element of every non-empty split. -/
private def pullPlan (r : Nat) (outSplits srcOffsets localOffsets : List Nat) :
    List (Addr × Nat) :=
  (List.range fixtureNSplits).flatMap fun idx =>
    let taskId := (idx + r) % fixtureNSplits
    let peer := taskId % fixtureWorldSize
    let cnt := outSplits.getD taskId 0
    let srcRow := srcOffsets.getD taskId 0
    let dstRow := localOffsets.getD taskId 0
    (List.range cnt).flatMap fun j =>
      (List.range fixtureTokenStride).map fun c =>
        (sendDataAddr peer ((srcRow + j) * fixtureTokenStride + c),
         (dstRow + j) * fixtureTokenStride + c)

private def rankOfAgent (a : Agent) : Option Nat :=
  if a = rank0 then some 0
  else if a = rank1 then some 1
  else none

/-- S4 `AgentProgram` for rank `r` (`0` or `1`) under `v : Variant`. -/
def rankProgram (v : Variant) (a : Agent) : AgentProgram RankPC where
  segment _ := ⟨a, some, fun _ => ∅, fun _ => ∅⟩
  next pc _ :=
    match rankOfAgent a with
    | none => .finish
    | some r =>
      let peer := 1 - r
      match pc.step with
      | 0 =>
        match step0Emissions r with
        | [] => .finish
        | h :: t => .emitGroup h t fun _ => { pc with step := 1 }
      | 1 =>
        let rel : Emission :=
          ⟨a, .bump ⟨.word (metaFlagAddr peer r), .set, 1, .atomic .sys .release⟩, .noValue⟩
        .emitGroup (phaseArrive r) [phaseAwait r 1, rel] fun _ =>
          { pc with step := if v.metaWait then 2 else 3 }
      | 2 =>
        let acq : Emission :=
          ⟨a, .wait (.word (metaFlagAddr r peer)) .eq v.metaTarget (.atomic .sys .acquire), .noValue⟩
        .emitGroup acq [] fun _ => { pc with step := 3 }
      | 3 =>
        let splitLoads := (List.range fixtureNSplits).map fun k =>
          ⟨a, .access .load (outSplitsAddr r k) .plain, .noValue⟩
        let offLoads := (List.range fixtureNSplits).map fun k =>
          ⟨a, .access .load (sourceOffsetAddr r k) .plain, .noValue⟩
        match splitLoads ++ offLoads with
        | [] => .finish
        | h :: t =>
          .emitGroup h t fun vs =>
            let loadedSplits := (vs.take fixtureNSplits).map decodeNatCell
            let loadedSrcOffs := ((vs.drop fixtureNSplits).take fixtureNSplits).map decodeNatCell
            let localOffs := exclusiveScan loadedSplits
            { pc with
              step := 4
              outSplits := loadedSplits
              srcOffsets := loadedSrcOffs
              localOffsets := localOffs }
      | 4 =>
        let localOffStores := (List.range fixtureNSplits).map fun k =>
          ⟨a, .access .store (localOffsetAddr r k) .plain,
           .store (.of .nat (pc.localOffsets.getD k 0))⟩
        let plan := pullPlan r pc.outSplits pc.srcOffsets pc.localOffsets
        let pullLoads := plan.map fun (srcAddr, _) =>
          ⟨a, .access .load srcAddr .plain, .noValue⟩
        match localOffStores ++ pullLoads with
        | [] => .finish
        | h :: t =>
          .emitGroup h t fun vs =>
            let loadedPayload := (vs.drop fixtureNSplits).map decodeNatCell
            let dstIndices := plan.map Prod.snd
            { pc with step := 5, pulledVals := dstIndices.zip loadedPayload }
      | 5 =>
        let recvStores := pc.pulledVals.map fun (dstIdx, val) =>
          ⟨a, .access .store (recvDataAddr r dstIdx) .plain, .store (.of .nat val)⟩
        let wbStores := (List.range fixtureNSplits).map fun idx =>
          let taskId := (idx + r) % fixtureNSplits
          ⟨a, .access .store (sourceOffsetAddr r taskId) .plain,
           .store (.of .nat (pc.localOffsets.getD taskId 0))⟩
        let compRel : Emission :=
          ⟨a, .bump ⟨.word (compFlagAddr peer r), .set, 1, .atomic .sys .release⟩, .noValue⟩
        let all := recvStores ++ [phaseArrive r, phaseAwait r 2] ++ wbStores ++
          [phaseArrive r, phaseAwait r 3, compRel]
        match all with
        | [] => .finish
        | h :: t => .emitGroup h t fun _ =>
            { pc with step := if v.compWait then 6 else 7 }
      | 6 =>
        let compAcq : Emission :=
          ⟨a, .wait (.word (compFlagAddr r peer)) .eq 1 (.atomic .sys .acquire), .noValue⟩
        .emitGroup compAcq [] fun _ => { pc with step := 7 }
      | 7 =>
        -- Post-completion buffer reuse sentinel (`999` on row 0 and row 3 of own `send_data`).
        let reuse0 : Emission :=
          ⟨a, .access .store (sendDataAddr r 0) .plain, .store (.of .nat 999)⟩
        let reuse6 : Emission :=
          ⟨a, .access .store (sendDataAddr r 6) .plain, .store (.of .nat 999)⟩
        .emitGroup reuse0 [reuse6] fun _ => { pc with step := 8 }
      | _ => .finish

def canonicalWrites : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other s _ _ v h := DistState.cell_putCell_ne s h v
  local_frame s p v a := by
    unfold DistState.SameLocal DistState.view
    cases a <;> rfl
  commute s _ _ u v h := DistState.putCell_commute s h u v

/-- Two-rank distributed S4 launch (`reach := .global`, zero `CountingEdge`s, zero
`.atomic .sys` transfer sites). -/
def twoRankLaunch (v : Variant) : Launch RankPC where
  program := rankProgram v
  start a := if a = rank0 ∨ a = rank1 then some {} else none
  symm _ := v.symmetric
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster c :=
    if c = .phase (ctaOf 0) 0 then some [rank0]
    else if c = .phase (ctaOf 1) 0 then some [rank1]
    else none
  cells := canonicalWrites

def twoRankExplorable (v : Variant) : Explorable (twoRankLaunch v) where
  agents := [rank0, rank1]
  starts a h := by
    by_cases e : a = rank0 ∨ a = rank1
    · rcases e with rfl | rfl <;> simp
    · simp [twoRankLaunch, e] at h
  footprint _ _ _ := []
  footprint_iff _ _ _ _ := by simp [twoRankLaunch, rankProgram]

theorem twoRank_reduceSound (v : Variant) : ReduceSound (twoRankLaunch v) where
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

/-! ## Initial Distributed State, Observations, and Exhaustive Exploration -/

/-- Initial two-rank `DistState`: zero flags/metadata/recv buffers, fixture `in_splits`,
and fixture `send_data`. -/
def initialDistState : DistState :=
  let zeroMeta : List (Addr × Nat) :=
    (List.range 2).flatMap fun r =>
      ((List.range fixtureNSplits).flatMap fun k =>
        [(inSplitsAddr r k, (fixtureInSplits.getD r []).getD k 0),
         (inOffsetsAddr r k, 0),
         (outSplitsAddr r k, 0),
         (sourceOffsetAddr r k, 0),
         (localOffsetAddr r k, 0)]) ++
      ((List.range 2).flatMap fun peer =>
        [(metaFlagAddr r peer, 0), (compFlagAddr r peer, 0)]) ++
      ((List.range 8).map fun i =>
        (sendDataAddr r i, (fixtureSendData.getD r []).getD i 0)) ++
      ((List.range 10).map fun i => (recvDataAddr r i, 0))
  zeroMeta.foldl (fun s c => s.putCell c.1 (.of .nat c.2)) (DistState.single default)

/-- Observed final outputs: both ranks' `recv_data` slices (10 elements on rank 0,
6 elements on rank 1) and post-writeback `source_offset` tables (4 elements per rank). -/
def fixtureObs : List (String × Addr) :=
  ((List.range 10).map fun i => (s!"r0_recv_{i}", recvDataAddr 0 i)) ++
  ((List.range 6).map fun i => (s!"r1_recv_{i}", recvDataAddr 1 i)) ++
  ((List.range 4).map fun k => (s!"r0_wb_{k}", sourceOffsetAddr 0 k)) ++
  ((List.range 4).map fun k => (s!"r1_wb_{k}", sourceOffsetAddr 1 k))

def expectedObservation : Observation :=
  ((List.range 10).map fun i => (s!"r0_recv_{i}", some ((expectedRecvData.getD 0 []).getD i 0))) ++
  ((List.range 6).map fun i => (s!"r1_recv_{i}", some ((expectedRecvData.getD 1 []).getD i 0))) ++
  ((List.range 4).map fun k => (s!"r0_wb_{k}", some ((expectedLocalOffsets.getD 0 []).getD k 0))) ++
  ((List.range 4).map fun k => (s!"r1_wb_{k}", some ((expectedLocalOffsets.getD 1 []).getD k 0)))

/-- Step budget: each rank has at most 9 segments + 8 emission groups = 17 moves, so 40
exceeds the maximum possible schedule length of 34. -/
def exploreFuel : Nat := 40

def twoRankReport (v : Variant) (reduce : Bool := Bool.true) : Report :=
  explore (twoRankExplorable v) initialDistState fixtureObs exploreFuel reduce

/-- Every complete S4 `Run` of `twoRankLaunch v` ends in an observation reported by
`twoRankReport v Bool.true`, whenever the reduced exploration is untruncated. -/
theorem twoRank_explore_complete (v : Variant)
    (h : (twoRankReport v Bool.true).truncated = Bool.false)
    {cs : Schedule} {f : Config RankPC}
    (run : Run (twoRankLaunch v) ((twoRankLaunch v).initial initialDistState) cs f)
    (fin : Complete f) :
    observe fixtureObs f ∈ (twoRankReport v Bool.true).finals :=
  explore_reduce_complete (twoRank_reduceSound v) (twoRankExplorable v) h run fin

/-- If the reduced exploration is untruncated and reports `[expectedObservation]` as its
sole final state, then every complete S4 `Run` produces `expectedObservation`. -/
theorem twoRank_all_runs_exact (v : Variant)
    (htrunc : (twoRankReport v Bool.true).truncated = Bool.false)
    (huniq : (twoRankReport v Bool.true).finals = [expectedObservation])
    {cs : Schedule} {f : Config RankPC}
    (run : Run (twoRankLaunch v) ((twoRankLaunch v).initial initialDistState) cs f)
    (fin : Complete f) :
    observe fixtureObs f = expectedObservation := by
  have hmem := twoRank_explore_complete v htrunc run fin
  rw [huniq] at hmem
  exact List.mem_singleton.mp hmem

/-! ## Kernel-Checked Schedule Replay & Concrete Witnesses -/

/-- Replay an explicit agent schedule using `Explorable.move`. -/
def replayAgents (v : Variant) : List Agent → Config RankPC → Option (Config RankPC)
  | [], s => some s
  | a :: rest, s => do
    let s' ← (twoRankExplorable v).move s a
    replayAgents v rest s'

theorem replayAgents_sound (v : Variant) :
    ∀ (as : List Agent) (s f : Config RankPC),
      replayAgents v as s = some f →
      Run (twoRankLaunch v) s (as.map Choice.agent) f
  | [], s, f, h => by
    simp only [replayAgents, Option.some.injEq] at h
    subst h
    exact .nil _
  | a :: rest, s, f, h => by
    simp only [replayAgents, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨s', hm, hr⟩ := h
    have hstep : step (twoRankLaunch v) s (.agent a) s' :=
      (twoRankExplorable v).move_sound hm
    exact .cons hstep (replayAgents_sound v rest s' f hr)

theorem within_run {v : Variant} {cs : Schedule} {s f : Config RankPC}
    (w : (twoRankExplorable v).Within s) (run : Run (twoRankLaunch v) s cs f) :
    (twoRankExplorable v).Within f := by
  induction run with
  | nil _ => exact w
  | cons mv _ ih => exact ih ((twoRankExplorable v).within_step w mv)

def replayObserve (v : Variant) (as : List Agent) : Option Observation :=
  match replayAgents v as ((twoRankLaunch v).initial initialDistState) with
  | none => none
  | some f => if (twoRankExplorable v).done f then some (observe fixtureObs f) else none

theorem replayObserve_sound (v : Variant) (as : List Agent) (o : Observation)
    (h : replayObserve v as = some o) :
    ∃ f, Run (twoRankLaunch v) ((twoRankLaunch v).initial initialDistState) (as.map Choice.agent) f ∧
      Complete f ∧ observe fixtureObs f = o := by
  unfold replayObserve at h
  cases hr : replayAgents v as ((twoRankLaunch v).initial initialDistState) with
  | none => simp [hr] at h
  | some f =>
    simp only [hr] at h
    split at h
    · rename_i hdone
      simp only [Option.some.injEq] at h
      have hrun := replayAgents_sound v as _ f hr
      have hw := within_run ((twoRankExplorable v).within_initial initialDistState) hrun
      exact ⟨f, hrun, ((twoRankExplorable v).done_iff hw).mp hdone, h⟩
    · simp at h

/-- Explicit completing schedule for the normal two-rank protocol (`defaultVariant`):
each step consumes one segment move + one emission-group move; both ranks pass Phase 2
metadata release/acquire, Phase 3 incoming scan, Phase 4 `T.get_block` + `cw` writeback,
Phase 4 completion release/acquire, and post-completion `send_data` reuse. -/
def completingAgents : List Agent :=
  -- Steps 0–1 on rank 0 (4 moves) and rank 1 (4 moves): publish metadata & meta_flags
  [rank0, rank0, rank0, rank0,
   rank1, rank1, rank1, rank1,
   -- Steps 2–5 on rank 0 (8 moves) and rank 1 (8 moves): acquire meta, scan, pull, wb, release comp
   rank0, rank0, rank0, rank0, rank0, rank0, rank0, rank0,
   rank1, rank1, rank1, rank1, rank1, rank1, rank1, rank1,
   -- Steps 6–7 + finish segment on rank 0 (5 moves) and rank 1 (5 moves)
   rank0, rank0, rank0, rank0, rank0,
   rank1, rank1, rank1, rank1, rank1]

/-- Kernel-checked completing schedule witness for `defaultVariant`: reaches a `Complete`
final state whose observation equals `expectedObservation`. -/
theorem twoRank_complete_witness :
    ∃ f, Run (twoRankLaunch defaultVariant)
        ((twoRankLaunch defaultVariant).initial initialDistState)
        (completingAgents.map Choice.agent) f ∧
      Complete f ∧ observe fixtureObs f = expectedObservation :=
  replayObserve_sound defaultVariant completingAgents expectedObservation (by decide +kernel)

/-- Schedule for Negative Control 1 (`noMetaWaitVariant`): rank 0 skips Phase 2's acquire
wait and runs Steps 0–5 before rank 1 publishes metadata, reading stale `0` splits from
rank 1 and producing a corrupted `recv_data` on rank 0. -/
def corruptNoMetaAgents : List Agent :=
  -- Rank 0 runs steps 0, 1 (skips 2), 3, 4, 5 (10 moves) before rank 1 runs anything!
  [rank0, rank0, rank0, rank0, rank0, rank0, rank0, rank0, rank0, rank0,
   -- Rank 1 runs steps 0, 1 (skips 2), 3, 4, 5, 6, 7 + finish (15 moves)
   rank1, rank1, rank1, rank1, rank1, rank1, rank1, rank1, rank1, rank1,
   rank1, rank1, rank1, rank1, rank1,
   -- Rank 0 finishes steps 6, 7 + finish (5 moves)
   rank0, rank0, rank0, rank0, rank0]

def corruptNoMetaExpected : Observation :=
  -- Rank 0 read stale out_splits = [1, 0, 2, 0] (pulls only its own 3 rows, missing rank 1's rows),
  -- and rank 1's late Step 0 overwrites rank 0's cw writeback slots 1 and 3 to 0 and 2.
  [("r0_recv_0", some 11), ("r0_recv_1", some 12), ("r0_recv_2", some 21), ("r0_recv_3", some 22),
   ("r0_recv_4", some 23), ("r0_recv_5", some 24), ("r0_recv_6", some 0),  ("r0_recv_7", some 0),
   ("r0_recv_8", some 0),  ("r0_recv_9", some 0),
   ("r1_recv_0", some 61), ("r1_recv_1", some 62), ("r1_recv_2", some 31), ("r1_recv_3", some 32),
   ("r1_recv_4", some 71), ("r1_recv_5", some 72),
   ("r0_wb_0", some 0), ("r0_wb_1", some 0), ("r0_wb_2", some 1), ("r0_wb_3", some 2),
   ("r1_wb_0", some 0), ("r1_wb_1", some 0), ("r1_wb_2", some 1), ("r1_wb_3", some 2)]

/-- Kernel-checked negative control 1: omitting Phase 2's cross-rank metadata acquire wait
permits a complete S4 run with corrupted offsets and missing remote payload rows. -/
theorem negative_noMetaWait_corrupt_witness :
    ∃ f, Run (twoRankLaunch noMetaWaitVariant)
        ((twoRankLaunch noMetaWaitVariant).initial initialDistState)
        (corruptNoMetaAgents.map Choice.agent) f ∧
      Complete f ∧ observe fixtureObs f ≠ expectedObservation := by
  obtain ⟨f, hrun, hfin, hobs⟩ :=
    replayObserve_sound noMetaWaitVariant corruptNoMetaAgents corruptNoMetaExpected (by decide +kernel)
  exact ⟨f, hrun, hfin, by rw [hobs]; decide⟩

/-- Schedule for Negative Control 2 (`noCompWaitVariant`): both ranks synchronize Phase 2
metadata cleanly, then rank 1 runs through Step 7 (overwriting `send_data[1, 0] := 999`)
before rank 0 pulls rank 1's rows in Step 4. -/
def corruptNoCompAgents : List Agent :=
  -- Both ranks run steps 0–1 (4 + 4 moves)
  [rank0, rank0, rank0, rank0,
   rank1, rank1, rank1, rank1,
   -- Rank 1 runs steps 2, 3, 4, 5 (skips 6), 7 + finish (11 moves)
   rank1, rank1, rank1, rank1, rank1, rank1, rank1, rank1, rank1, rank1, rank1,
   -- Rank 0 runs steps 2, 3, 4 (pulls 999 from send_data[1, 0]!), 5 (skips 6), 7 + finish (11 moves)
   rank0, rank0, rank0, rank0, rank0, rank0, rank0, rank0, rank0, rank0, rank0]

def corruptNoCompExpected : Observation :=
  [("r0_recv_0", some 11), ("r0_recv_1", some 12), ("r0_recv_2", some 999), ("r0_recv_3", some 52),
   ("r0_recv_4", some 53), ("r0_recv_5", some 54), ("r0_recv_6", some 21),  ("r0_recv_7", some 22),
   ("r0_recv_8", some 23), ("r0_recv_9", some 24),
   ("r1_recv_0", some 61), ("r1_recv_1", some 62), ("r1_recv_2", some 31),  ("r1_recv_3", some 32),
   ("r1_recv_4", some 71), ("r1_recv_5", some 72),
   ("r0_wb_0", some 0), ("r0_wb_1", some 1), ("r0_wb_2", some 3), ("r0_wb_3", some 5),
   ("r1_wb_0", some 0), ("r1_wb_1", some 0), ("r1_wb_2", some 1), ("r1_wb_3", some 2)]

/-- Kernel-checked negative control 2: omitting Phase 4's completion acquire wait allows
premature `send_data` reuse (`999`), corrupting the peer's pulled payload (`r0_recv_2 = 999`). -/
theorem negative_noCompWait_corrupt_witness :
    ∃ f, Run (twoRankLaunch noCompWaitVariant)
        ((twoRankLaunch noCompWaitVariant).initial initialDistState)
        (corruptNoCompAgents.map Choice.agent) f ∧
      Complete f ∧ observe fixtureObs f ≠ expectedObservation := by
  obtain ⟨f, hrun, hfin, hobs⟩ :=
    replayObserve_sound noCompWaitVariant corruptNoCompAgents corruptNoCompExpected (by decide +kernel)
  exact ⟨f, hrun, hfin, by rw [hobs]; decide⟩

/-- Kernel-checked negative control 3: without a symmetric peer heap (`symmetric = false`),
rank 0's first remote metadata store group cannot fire (access fault). -/
theorem negative_nonSymmetric_fault :
    replayAgents nonSymmetricVariant [rank0, rank0]
      ((twoRankLaunch nonSymmetricVariant).initial initialDistState) = none := by
  decide +kernel

end VeriTile.Bench.TileScale.AllToAllVdev2DOffset
