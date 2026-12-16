import bench.dist.tutorials.T03.Contract
import bench.dist.tutorials.T03.Proofs.WaitingCta
import VeriTile.Dist.Judgment
import VeriTile.Dist.Slice
import VeriTile.Staging.Dist.TritonDistProgram
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Full 4-rank (2 nodes × 2 local ranks) K4 (`all_gather_push_2d_kernel`) grid launch,
verbatim typed source extraction (including thread-0 wait + CTA `__syncthreads()` phase
barrier + blocking put on every intra-node relay CTA), all-schedules safety
(`SoundLaunch` with `RosterDiscipline`, `DRF` including relay payload cells, `NoFault`,
`ImplementsAll`), arbitrary-prefix completion (`CanCompleteFromEveryPrefix`, `Completes`),
global S7 allgather postcondition across all 4 ranks × 4 segments (including all four
2-hop relayed segments), global frame on untouched cells, and 2-hop relay HB ordering. -/

namespace VeriTile.Bench.T03.K4Grid
open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Dist.Frontend.TritonDist VeriTile.Dist.Frontend.RegionHandoff
open private typedArgs typedState collectEvents from bench.dist.tutorials.T03.Kernels
open private deliverMemory bumpMem from VeriTile.Dist.Exec
noncomputable section

/-! ### 2-node × 2-local-rank topology (`NNODES = 2`, `WORLD_SIZE = 4`) -/

/-- Cross-node peer with the same local rank (`0 ↔ 2`, `1 ↔ 3`). -/
def otherNode (r : Fin 4) : Fin 4 := ⟨(r.val + 2) % 4, by omega⟩

/-- Intra-node peer on the same node (`0 ↔ 1`, `2 ↔ 3`). -/
def intraPeer (r : Fin 4) : Fin 4 :=
  ⟨if r.val % 2 = 0 then r.val + 1 else r.val - 1, by split <;> omega⟩

/-- Diagonal peer (different node, different local rank: `0 ↔ 3`, `1 ↔ 2`). -/
def diagPeer (r : Fin 4) : Fin 4 := otherNode (intraPeer r)

theorem otherNode_invol (r : Fin 4) : otherNode (otherNode r) = r := by fin_cases r <;> rfl
theorem intraPeer_invol (r : Fin 4) : intraPeer (intraPeer r) = r := by fin_cases r <;> rfl
theorem diagPeer_invol (r : Fin 4) : diagPeer (diagPeer r) = r := by fin_cases r <;> rfl
theorem otherNode_intraPeer_comm (r : Fin 4) :
    otherNode (intraPeer r) = intraPeer (otherNode r) := by fin_cases r <;> rfl
theorem otherNode_ne (r : Fin 4) : otherNode r ≠ r := by fin_cases r <;> decide
theorem intraPeer_ne (r : Fin 4) : intraPeer r ≠ r := by fin_cases r <;> decide
theorem diagPeer_ne (r : Fin 4) : diagPeer r ≠ r := by fin_cases r <;> decide
theorem otherNode_ne_intraPeer (r : Fin 4) : otherNode r ≠ intraPeer r := by fin_cases r <;> decide
theorem otherNode_ne_diagPeer (r : Fin 4) : otherNode r ≠ diagPeer r := by fin_cases r <;> decide
theorem intraPeer_ne_diagPeer (r : Fin 4) : intraPeer r ≠ diagPeer r := by fin_cases r <;> decide

theorem otherNode_inj {r1 r2 : Fin 4} (h : otherNode r1 = otherNode r2) : r1 = r2 := by
  have := congrArg otherNode h; simpa [otherNode_invol] using this

theorem intraPeer_inj {r1 r2 : Fin 4} (h : intraPeer r1 = intraPeer r2) : r1 = r2 := by
  have := congrArg intraPeer h; simpa [intraPeer_invol] using this

theorem diagPeer_inj {r1 r2 : Fin 4} (h : diagPeer r1 = diagPeer r2) : r1 = r2 := by
  have := congrArg diagPeer h; simpa [diagPeer_invol] using this

theorem peer_cases (dst src : Fin 4) (ne : src ≠ dst) :
    src = otherNode dst ∨ src = intraPeer dst ∨ src = diagPeer dst := by
  fin_cases dst <;> fin_cases src <;> first | exact (ne rfl).elim | decide

/-! ### Grid actors, transfers, barrier events, and launch definition -/

abbrev waitCtaId (r : Fin 4) : Cta := Waiting.cta r
def nbiCtaId (r : Fin 4) : Cta := ⟨r.val, [(otherNode r).val]⟩
def directCtaId (r : Fin 4) : Cta := ⟨r.val, [(intraPeer r).val]⟩
def relayCtaId (r : Fin 4) : Cta := ⟨r.val, [(diagPeer r).val]⟩

def waitCta (r : Fin 4) : Agent := .cta (waitCtaId r)
def waitLane (r : Fin 4) (t : Nat) : Agent := Waiting.laneActor r t
def nbiCta (r : Fin 4) : Agent := .cta (nbiCtaId r)
def directCta (r : Fin 4) : Agent := .cta (directCtaId r)
def relayCta (r : Fin 4) : Agent := .cta (relayCtaId r)
def relayThread0 (r : Fin 4) : Agent := .thread (relayCtaId r) 0 0
def relayPhase (r : Fin 4) : Counter := .phase (relayCtaId r) 0

/-- Cross-node non-blocking put-with-signal: rank `r` pushes its own 2-byte segment `r`
to `otherNode r` with `nbi = true` and completion `flag[otherNode r, r] := 11`. -/
def k4NbiPut (r : Fin 4) : Transfer :=
  ⟨[byteAt r (r.val * 2), byteAt r (r.val * 2 + 1)],
   [byteAt (otherNode r) (r.val * 2), byteAt (otherNode r) (r.val * 2 + 1)],
   Bool.true,
   some ⟨.word (signalAt (otherNode r) r), .set, 11, .shmem .release⟩⟩

/-- Intra-node direct blocking put-with-signal: rank `r` pushes its own 2-byte segment `r`
to `intraPeer r` with `nbi = false` and completion `flag[intraPeer r, r] := 11`. -/
def k4DirectPut (r : Fin 4) : Transfer :=
  ⟨[byteAt r (r.val * 2), byteAt r (r.val * 2 + 1)],
   [byteAt (intraPeer r) (r.val * 2), byteAt (intraPeer r) (r.val * 2 + 1)],
   Bool.false,
   some ⟨.word (signalAt (intraPeer r) r), .set, 11, .shmem .release⟩⟩

/-- Intra-node relay blocking put-with-signal: rank `r` forwards cross-node segment
`otherNode r` to `intraPeer r` with `nbi = false` and completion
`flag[intraPeer r, otherNode r] := 11`. -/
def k4RelayPut (r : Fin 4) : Transfer :=
  let seg := otherNode r
  ⟨[byteAt r (seg.val * 2), byteAt r (seg.val * 2 + 1)],
   [byteAt (intraPeer r) (seg.val * 2), byteAt (intraPeer r) (seg.val * 2 + 1)],
   Bool.false,
   some ⟨.word (signalAt (intraPeer r) seg), .set, 11, .shmem .release⟩⟩

/-- Peer acquire wait `EQ 11` on `signalAt dst src`. -/
def k4Poll (dst src : Fin 4) : Event :=
  .wait (.word (signalAt dst src)) .eq 11 (.shmem .acquire)

/-- Relay CTA `__syncthreads()` phase arrival (`add 1`, `.atomic .cta .release`). -/
def relayArrEvent (r : Fin 4) : Event :=
  .bump ⟨relayPhase r, .add, 1, .atomic .cta .release⟩

/-- Relay CTA `__syncthreads()` phase wait (`ge 1`, `.atomic .cta .acquire`). -/
def relayBarEvent (r : Fin 4) : Event :=
  .wait (relayPhase r) .ge 1 (.atomic .cta .acquire)

/-- Four source-derived emissions of K4's intra-node relay CTA on rank `r`:
thread 0's `EQ 11` wait, CTA phase barrier arrival & wait (`__syncthreads()`),
and CTA blocking `putmem_signal_block`. -/
def k4RelayEmissions (r : Fin 4) : List Emission :=
  [⟨relayThread0 r, k4Poll r (otherNode r), .noValue⟩,
   ⟨relayCta r, relayArrEvent r, .noValue⟩,
   ⟨relayCta r, relayBarEvent r, .noValue⟩,
   ⟨relayCta r, .initiate (k4RelayPut r), .noValue⟩]

/-- Event list for waiting parent CTA on rank `r`. -/
def k4ParentEmissions (numThreads : Nat) (r : Fin 4) : List Emission :=
  [⟨waitCta r, ctaEntry perCta (waitCtaId r), .noValue⟩,
   ⟨waitCta r, ctaExit perCta (waitCtaId r) 1 numThreads, .noValue⟩]

/-- Event list for lane `t` of rank `r`'s waiting CTA. -/
def k4LaneEvents (r : Fin 4) (t : Nat) : List Event :=
  [threadEntry perCta (waitCtaId r) 1] ++
    (if h : t < 4 ∧ t ≠ r.val then [k4Poll r ⟨t, h.1⟩] else []) ++
    [threadExit perCta (waitCtaId r)]

def k4LaneEmissions (r : Fin 4) (t : Nat) : List Emission :=
  (k4LaneEvents r t).map fun ev => ⟨waitLane r t, ev, .noValue⟩

def k4LaneLen (r : Fin 4) (t : Nat) : Nat :=
  if t < 4 ∧ t ≠ r.val then 3 else 2

theorem k4LaneEmissions_length (r : Fin 4) (t : Nat) :
    (k4LaneEmissions r t).length = k4LaneLen r t := by
  unfold k4LaneEmissions k4LaneEvents k4LaneLen
  split_ifs <;> rfl

/-- Complete emission script for every active actor in the 4-rank K4 grid:
- 4 cross-node NBI sender CTAs (`pid = otherNode r`)
- 4 intra-node direct blocking sender CTAs (`pid = intraPeer r`)
- 4 intra-node relay CTAs (`pid = diagPeer r`, retaining thread-0 wait + CTA `__syncthreads()` barrier + blocking put)
- 4 waiting parent CTAs (`pid = r`)
- `4 * numThreads` waiting lane actors (`pid = r`, `t < numThreads`). -/
def k4Emissions (numThreads : Nat) : Agent → Option (List Emission)
  | .cta ⟨r, [pid]⟩ =>
      if hr : r < 4 then
        let rf : Fin 4 := ⟨r, hr⟩
        if pid = r then some (k4ParentEmissions numThreads rf)
        else if pid = (otherNode rf).val then some [⟨nbiCta rf, .initiate (k4NbiPut rf), .noValue⟩]
        else if pid = (intraPeer rf).val then some [⟨directCta rf, .initiate (k4DirectPut rf), .noValue⟩]
        else if pid = (diagPeer rf).val then some (k4RelayEmissions rf)
        else none
      else none
  | .thread ⟨r, [pid]⟩ 0 t =>
      if hr : r < 4 then
        if pid = r ∧ t < numThreads then some (k4LaneEmissions ⟨r, hr⟩ t)
        else none
      else none
  | _ => none

/-- Barrier roster for K4's four intra-node relay CTA phase barriers (A13 whole-CTA projection:
singleton roster `[relayCta r]` per relay CTA). -/
def k4Roster : Counter → Option (List Agent)
  | .phase ⟨r, [pid]⟩ 0 =>
      if hr : r < 4 then
        if pid = (diagPeer ⟨r, hr⟩).val then some [relayCta ⟨r, hr⟩] else none
      else none
  | _ => none

/-- Full 4-rank (2-node × 2-local-rank) K4 distributed launch parameterized by waiting
thread count `numThreads` (`4 ≤ numThreads`, covering `4` and pinned `1024`),
NVSHMEM visibility `reach` (covering `.global` and `.ownRank`), and cell writer `w`. -/
def k4Launch (numThreads : Nat) (reach : ShmemReach) (w : CellWrites) : Launch Nat where
  program a :=
    { segment := fun _ => ⟨a, some, fun _ => ∅, fun _ => ∅⟩
      next := fun pc _ =>
        match (k4Emissions numThreads a).bind (·[pc]?) with
        | some em => .emitGroup em [] (fun _ => pc + 1)
        | none => .finish }
  start a := if (k4Emissions numThreads a).isSome then some 0 else none
  symm := fun _ => Bool.true
  reach := reach
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := k4Roster
  cells := w

@[simp] theorem k4Emissions_waitCta (numThreads : Nat) (r : Fin 4) :
    k4Emissions numThreads (waitCta r) = some (k4ParentEmissions numThreads r) := by
  simp [k4Emissions, waitCta, waitCtaId, Waiting.cta, r.isLt]

@[simp] theorem k4Emissions_waitLane (numThreads : Nat) (r : Fin 4) {t : Nat} (ht : t < numThreads) :
    k4Emissions numThreads (waitLane r t) = some (k4LaneEmissions r t) := by
  simp [k4Emissions, waitLane, Waiting.laneActor, Waiting.cta, r.isLt, ht]

@[simp] theorem k4Emissions_nbi (numThreads : Nat) (r : Fin 4) :
    k4Emissions numThreads (nbiCta r) = some [⟨nbiCta r, .initiate (k4NbiPut r), .noValue⟩] := by
  have hne : (otherNode r).val ≠ r.val := fun h => otherNode_ne r (Fin.ext h)
  simp [k4Emissions, nbiCta, nbiCtaId, r.isLt, hne]

@[simp] theorem k4Emissions_direct (numThreads : Nat) (r : Fin 4) :
    k4Emissions numThreads (directCta r) = some [⟨directCta r, .initiate (k4DirectPut r), .noValue⟩] := by
  have h1 : (intraPeer r).val ≠ r.val := fun h => intraPeer_ne r (Fin.ext h)
  have h2 : (intraPeer r).val ≠ (otherNode r).val := fun h => otherNode_ne_intraPeer r (Fin.ext h.symm)
  simp [k4Emissions, directCta, directCtaId, r.isLt, h1, h2]

@[simp] theorem k4Emissions_relay (numThreads : Nat) (r : Fin 4) :
    k4Emissions numThreads (relayCta r) = some (k4RelayEmissions r) := by
  have h1 : (diagPeer r).val ≠ r.val := fun h => diagPeer_ne r (Fin.ext h)
  have h2 : (diagPeer r).val ≠ (otherNode r).val := fun h => otherNode_ne_diagPeer r (Fin.ext h.symm)
  have h3 : (diagPeer r).val ≠ (intraPeer r).val := fun h => intraPeer_ne_diagPeer r (Fin.ext h.symm)
  simp [k4Emissions, relayCta, relayCtaId, r.isLt, h1, h2, h3]

@[simp] theorem k4Roster_relay (r : Fin 4) :
    k4Roster (relayPhase r) = some [relayCta r] := by
  simp [k4Roster, relayPhase, relayCtaId, r.isLt]

/-! ### Machine-checked source extraction from verbatim typed K4 (`SourceCases`) -/

private def k4CtaArgs (numThreads : Nat) (r pid : Fin 4) : LaunchArgs :=
  { (typedArgs r.val pid.val) with threadCount := numThreads }

private def k4State (r pid : Fin 4) : BlockState :=
  (typedState pid.val).setReg "rank" .int [] (Tile.scalar (r.val : Int))

private def k4ParentArgs (numThreads : Nat) (r : Fin 4) : LaunchArgs :=
  { (typedArgs r.val r.val) with
    threadCount := numThreads
    wholeCta := Bool.true
    handoffWords := some ⟨perCta, perCta_separated⟩ }

private def k4LaneArgs (numThreads : Nat) (r : Fin 4) (t : Nat) : LaunchArgs :=
  { (typedArgs r.val r.val) with
    agent := waitLane r t
    wholeCta := Bool.false
    threadCount := numThreads
    handoffWords := some ⟨perCta, perCta_separated⟩ }

/-- Collect actual `Emission`s (preserving per-event actor, e.g. `relayThread0 r` vs `relayCta r`)
from a prepared source `Cursor` until return. -/
private def collectEmissions (args : LaunchArgs) (pc : Cursor) (s : BlockState) :
    Nat → Option (List Emission)
  | 0 => some []
  | fuel + 1 => do
    let cut ← pc.prepare args s
    match cut.next with
    | none => return []
    | some (group, rest) =>
      let ems : List Emission :=
        group.head.emission args.agent :: group.tail.map (·.emission args.agent)
      let more ← collectEmissions args (rest.resume group (List.replicate (group.tail.length + 1) none))
        cut.evaluated.state fuel
      return ems ++ more

set_option maxRecDepth 32000 in
set_option maxHeartbeats 4000000 in
/-- All 4 K4 cross-node NBI sender CTAs at pinned `threadCount = 1024` extract their exact
`Emission` from the verbatim typed K4 body. -/
theorem source_k4_crossnode_1024 (r : Fin 4) :
    collectEmissions (k4CtaArgs 1024 r (otherNode r))
      (SourceCases.all_gather_push_2d_kernel "buf" "flag" 2 4).start
      (k4State r (otherNode r)) 4 = some [⟨nbiCta r, .initiate (k4NbiPut r), .noValue⟩] := by
  fin_cases r <;> rfl'

set_option maxRecDepth 32000 in
set_option maxHeartbeats 4000000 in
/-- All 4 K4 cross-node NBI sender CTAs at `threadCount = 4` extract their exact `Emission`. -/
theorem source_k4_crossnode_4 (r : Fin 4) :
    collectEmissions (k4CtaArgs 4 r (otherNode r))
      (SourceCases.all_gather_push_2d_kernel "buf" "flag" 2 4).start
      (k4State r (otherNode r)) 4 = some [⟨nbiCta r, .initiate (k4NbiPut r), .noValue⟩] := by
  fin_cases r <;> rfl'

set_option maxRecDepth 32000 in
set_option maxHeartbeats 4000000 in
/-- All 4 K4 intra-node direct blocking sender CTAs at pinned `threadCount = 1024` extract their
exact `Emission` from the verbatim typed K4 body. -/
theorem source_k4_direct_1024 (r : Fin 4) :
    collectEmissions (k4CtaArgs 1024 r (intraPeer r))
      (SourceCases.all_gather_push_2d_kernel "buf" "flag" 2 4).start
      (k4State r (intraPeer r)) 4 = some [⟨directCta r, .initiate (k4DirectPut r), .noValue⟩] := by
  fin_cases r <;> rfl'

set_option maxRecDepth 32000 in
set_option maxHeartbeats 4000000 in
/-- All 4 K4 intra-node direct blocking sender CTAs at `threadCount = 4` extract their exact `Emission`. -/
theorem source_k4_direct_4 (r : Fin 4) :
    collectEmissions (k4CtaArgs 4 r (intraPeer r))
      (SourceCases.all_gather_push_2d_kernel "buf" "flag" 2 4).start
      (k4State r (intraPeer r)) 4 = some [⟨directCta r, .initiate (k4DirectPut r), .noValue⟩] := by
  fin_cases r <;> rfl'

set_option maxRecDepth 32000 in
set_option maxHeartbeats 6000000 in
/-- All 4 K4 intra-node relay CTAs at pinned `threadCount = 1024` extract their exact 4-emission
sequence `[thread-0 EQ 11, CTA phase arrival, CTA phase wait, CTA blocking put]` from the
verbatim typed K4 body, retaining the A13 `__syncthreads()` barrier obligation on every rank. -/
theorem source_k4_relay_1024 (r : Fin 4) :
    collectEmissions (k4CtaArgs 1024 r (diagPeer r))
      (SourceCases.all_gather_push_2d_kernel "buf" "flag" 2 4).start
      (k4State r (diagPeer r)) 6 = some (k4RelayEmissions r) := by
  fin_cases r <;> rfl'

set_option maxRecDepth 32000 in
set_option maxHeartbeats 6000000 in
/-- All 4 K4 intra-node relay CTAs at `threadCount = 4` extract their exact 4-emission sequence. -/
theorem source_k4_relay_4 (r : Fin 4) :
    collectEmissions (k4CtaArgs 4 r (diagPeer r))
      (SourceCases.all_gather_push_2d_kernel "buf" "flag" 2 4).start
      (k4State r (diagPeer r)) 6 = some (k4RelayEmissions r) := by
  fin_cases r <;> rfl'

set_option maxRecDepth 32000 in
set_option maxHeartbeats 4000000 in
/-- All 4 K4 waiting parent CTAs at pinned `threadCount = 1024` extract `[ctaEntry, ctaExit]`. -/
theorem source_k4_wait_parents_1024 (r : Fin 4) :
    collectEmissions (k4ParentArgs 1024 r)
      (SourceCases.all_gather_push_2d_kernel "buf" "flag" 2 4).start
      (k4State r r) 12 = some (k4ParentEmissions 1024 r) := by
  fin_cases r <;> rfl'

set_option maxRecDepth 32000 in
set_option maxHeartbeats 4000000 in
/-- All 4 K4 waiting parent CTAs at `threadCount = 4` extract `[ctaEntry, ctaExit]`. -/
theorem source_k4_wait_parents_4 (r : Fin 4) :
    collectEmissions (k4ParentArgs 4 r)
      (SourceCases.all_gather_push_2d_kernel "buf" "flag" 2 4).start
      (k4State r r) 12 = some (k4ParentEmissions 4 r) := by
  fin_cases r <;> rfl'

set_option maxRecDepth 32000 in
set_option maxHeartbeats 6000000 in
/-- All 16 K4 waiting lanes (`4 ranks × 4 lanes`) at `threadCount = 4` extract their exact
`k4LaneEmissions` from the verbatim typed K4 body. -/
theorem source_k4_wait_lanes_4 (r t : Fin 4) :
    collectEmissions (k4LaneArgs 4 r t.val)
      (SourceCases.all_gather_push_2d_kernel "buf" "flag" 2 4).start
      (k4State r r) 12 = some (k4LaneEmissions r t.val) := by
  fin_cases r <;> fin_cases t <;> rfl'

/-- All 16 peer/self K4 waiting lanes (`4 ranks × lanes 0..3`, `t : Fin 4`) at pinned
`threadCount = 1024` match `k4LaneEvents` (reusing `Waiting.k4_peer_lanes`). Combined with
the 16 extracted CTAs (`source_k4_{crossnode,direct,relay,wait_parents}_1024`) and
`Waiting.k4_high_lane` (PE3 lane 1023), source extraction at `1024` threads covers 33 of
4112 actors; the remaining high lanes on PEs 0–3 are not extracted. -/
theorem source_k4_wait_lanes_1024 (r t : Fin 4) :
    Waiting.k4stream r t.val = some ((k4LaneEvents r t.val).map (SiteEvent.mk · none)) := by
  rw [Waiting.k4_peer_lanes]
  fin_cases r <;> fin_cases t <;> rfl

/-- Complete actor-for-actor source correspondence for the `numThreads = 4` K4 launch:
every one of the 32 active actors (4 cross-node NBI + 4 intra-node direct + 4 intra-node
relay + 4 waiting parents + 16 waiting lanes) has its exact `Emission` list extracted from
the verbatim typed K4 body (`SourceCases.all_gather_push_2d_kernel`). -/
theorem source_k4_every_actor_4 (a : Agent) (ems : List Emission) (h : k4Emissions 4 a = some ems) :
    ∃ (args : LaunchArgs) (st : BlockState) (fuel : Nat),
      args.agent = a ∧
      collectEmissions args (SourceCases.all_gather_push_2d_kernel "buf" "flag" 2 4).start st fuel =
        some ems := by
  cases a with
  | rank _ => simp [k4Emissions] at h
  | group _ _ => simp [k4Emissions] at h
  | cta c =>
    rcases c with ⟨r, pids⟩
    cases pids with
    | nil => simp [k4Emissions] at h
    | cons pid rest =>
      cases rest with
      | cons _ _ => simp [k4Emissions] at h
      | nil =>
        simp only [k4Emissions] at h
        split at h
        · rename_i hr
          let rf : Fin 4 := ⟨r, hr⟩
          split at h
          · rename_i heq; subst pid; cases h
            exact ⟨k4ParentArgs 4 rf, k4State rf rf, 12, rfl, source_k4_wait_parents_4 rf⟩
          · split at h
            · rename_i heq; subst pid; cases h
              exact ⟨k4CtaArgs 4 rf (otherNode rf), k4State rf (otherNode rf), 4, rfl,
                source_k4_crossnode_4 rf⟩
            · split at h
              · rename_i heq; subst pid; cases h
                exact ⟨k4CtaArgs 4 rf (intraPeer rf), k4State rf (intraPeer rf), 4, rfl,
                  source_k4_direct_4 rf⟩
              · split at h
                · rename_i heq; subst pid; cases h
                  exact ⟨k4CtaArgs 4 rf (diagPeer rf), k4State rf (diagPeer rf), 6, rfl,
                    source_k4_relay_4 rf⟩
                · cases h
        · cases h
  | thread c g t =>
    rcases c with ⟨r, pids⟩
    cases pids with
    | nil => simp [k4Emissions] at h
    | cons pid rest =>
      cases rest with
      | cons _ _ => simp [k4Emissions] at h
      | nil =>
        cases g with
        | succ _ => simp [k4Emissions] at h
        | zero =>
          simp only [k4Emissions] at h
          split at h
          · rename_i hr
            split at h
            · rename_i hpt; rcases hpt with ⟨heq, ht⟩; subst pid; cases h
              exact ⟨k4LaneArgs 4 ⟨r, hr⟩ t, k4State ⟨r, hr⟩ ⟨r, hr⟩, 12, rfl,
                source_k4_wait_lanes_4 ⟨r, hr⟩ ⟨t, ht⟩⟩
            · cases h
          · cases h

#axiomsClean source_k4_crossnode_1024
#axiomsClean source_k4_crossnode_4
#axiomsClean source_k4_direct_1024
#axiomsClean source_k4_direct_4
#axiomsClean source_k4_relay_1024
#axiomsClean source_k4_relay_4
#axiomsClean source_k4_wait_parents_1024
#axiomsClean source_k4_wait_parents_4
#axiomsClean source_k4_wait_lanes_4
#axiomsClean source_k4_wait_lanes_1024
#axiomsClean source_k4_every_actor_4

/-! ### Initial condition, role classification, and address disjointness -/

/-- Valid initial state for one K4 round at `signal_value = 11`:
every peer flag slot reads as a natural number distinct from 11, and every waiting CTA's
private A14 entry/exit handoff words start at 0. -/
structure InitK4 (init : DistState) : Prop where
  flags : ∀ (dst src : Fin 4), src ≠ dst →
    ∃ n : Nat, (init.cell (signalAt dst src)).readAs .nat = some n ∧ n ≠ 11
  entries : ∀ (r : Fin 4), (init.cell (perCta.entry (waitCtaId r))).readAs .nat = some 0
  exits : ∀ (r : Fin 4), (init.cell (perCta.exit (waitCtaId r))).readAs .nat = some 0

/-- Physical cells that K4 may write during one round. -/
def WrittenByK4 (p : Addr) : Prop :=
  (∃ (dst src : Fin 4) (b : Fin 2), src ≠ dst ∧ p = byteAt dst (src.val * 2 + b.val)) ∨
  (∃ (dst src : Fin 4), src ≠ dst ∧ p = signalAt dst src) ∨
  (∃ (r : Fin 4), p = perCta.entry (waitCtaId r) ∨ p = perCta.exit (waitCtaId r))

private theorem byte_ne_flag (r1 o1 r2 o2 : Nat) : byteAt r1 o1 ≠ signalAt r2 o2 := by
  simp [byteAt, signalAt]
private theorem byte_ne_entry (r1 o1 : Nat) (r2 : Fin 4) : byteAt r1 o1 ≠ perCta.entry (waitCtaId r2) := by
  simp [byteAt, perCta]
private theorem byte_ne_exit (r1 o1 : Nat) (r2 : Fin 4) : byteAt r1 o1 ≠ perCta.exit (waitCtaId r2) := by
  simp [byteAt, perCta]
private theorem flag_ne_entry (r1 o1 : Nat) (r2 : Fin 4) : signalAt r1 o1 ≠ perCta.entry (waitCtaId r2) := by
  simp [signalAt, perCta]
private theorem flag_ne_exit (r1 o1 : Nat) (r2 : Fin 4) : signalAt r1 o1 ≠ perCta.exit (waitCtaId r2) := by
  simp [signalAt, perCta]
private theorem entry_ne_exit (r1 r2 : Fin 4) :
    perCta.entry (waitCtaId r1) ≠ perCta.exit (waitCtaId r2) :=
  perCta_separated.distinct _ _

private theorem entry_inj {r1 r2 : Fin 4}
    (h : perCta.entry (waitCtaId r1) = perCta.entry (waitCtaId r2)) : r1 = r2 := by
  have hc := perCta_separated.entry_injective h
  exact Fin.ext (by simpa [waitCtaId, Waiting.cta] using congrArg Cta.rank hc)

private theorem exit_inj {r1 r2 : Fin 4}
    (h : perCta.exit (waitCtaId r1) = perCta.exit (waitCtaId r2)) : r1 = r2 := by
  have hc := perCta_separated.exit_injective h
  exact Fin.ext (by simpa [waitCtaId, Waiting.cta] using congrArg Cta.rank hc)

private theorem byte_pair_ne (src1 dst1 src2 dst2 : Fin 4) (b1 b2 : Fin 2)
    (h : byteAt dst1 (src1.val * 2 + b1.val) = byteAt dst2 (src2.val * 2 + b2.val)) :
    dst1 = dst2 ∧ src1 = src2 ∧ b1 = b2 := by
  simp only [byteAt, Addr.mk.injEq, Space.global.injEq] at h
  rcases h with ⟨hd, _, ho⟩
  exact ⟨Fin.ext hd, Fin.ext (by omega), Fin.ext (by omega)⟩

private theorem own_byte_not_written (r : Fin 4) (b : Fin 2) :
    ¬ WrittenByK4 (byteAt r (r.val * 2 + b.val)) := by
  rintro (⟨dst, src, b', ne, h⟩ | ⟨_, _, _, h⟩ | ⟨_, h | h⟩)
  · obtain ⟨hd, hs, _⟩ := byte_pair_ne _ _ _ _ _ _ h
    exact ne (hs.symm.trans hd)
  · exact byte_ne_flag _ _ _ _ h
  · exact byte_ne_entry _ _ _ h
  · exact byte_ne_exit _ _ _ h

private theorem flag_pair_ne (dst1 src1 dst2 src2 : Fin 4)
    (h : signalAt dst1 src1 = signalAt dst2 src2) : dst1 = dst2 ∧ src1 = src2 := by
  simp only [signalAt, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2.2⟩

/-- Unified identifier for the 12 K4 transfers (4 cross-node NBI + 4 intra-node direct + 4 relay). -/
inductive K4Job where
  | nbi (r : Fin 4)
  | direct (r : Fin 4)
  | relay (r : Fin 4)
  deriving DecidableEq

def K4Job.owner : K4Job → Agent
  | .nbi r => nbiCta r
  | .direct r => directCta r
  | .relay r => relayCta r

def K4Job.transfer : K4Job → Transfer
  | .nbi r => k4NbiPut r
  | .direct r => k4DirectPut r
  | .relay r => k4RelayPut r

/-- Destination rank of job `j`. -/
def K4Job.dst : K4Job → Fin 4
  | .nbi r => otherNode r
  | .direct r => intraPeer r
  | .relay r => intraPeer r

/-- Source segment owner (whose original bytes are delivered by job `j`). -/
def K4Job.seg : K4Job → Fin 4
  | .nbi r => r
  | .direct r => r
  | .relay r => otherNode r

/-- Rank from whose local buffer job `j` reads its payload. -/
def K4Job.srcRank : K4Job → Fin 4
  | .nbi r => r
  | .direct r => r
  | .relay r => r

def K4Job.isNbi : K4Job → Bool
  | .nbi _ => Bool.true
  | _ => Bool.false

/-- Exact job responsible for remote `(dst, src)` (`src ≠ dst`). -/
def jobOfPair (dst src : Fin 4) : K4Job :=
  if src = otherNode dst then .nbi src
  else if src = intraPeer dst then .direct src
  else .relay (intraPeer dst)

theorem k4Job_seg_ne_dst (j : K4Job) : j.seg ≠ j.dst := by
  cases j with
  | nbi r => exact (otherNode_ne r).symm
  | direct r => exact (intraPeer_ne r).symm
  | relay r => exact otherNode_ne_intraPeer r

theorem k4Job_dst_seg_inj {j1 j2 : K4Job} (hd : j1.dst = j2.dst) (hs : j1.seg = j2.seg) : j1 = j2 := by
  cases j1 with
  | nbi r1 =>
    cases j2 with
    | nbi r2 => exact congrArg K4Job.nbi hs
    | direct r2 =>
      simp only [K4Job.dst, K4Job.seg] at hd hs; subst hs
      exact (otherNode_ne_intraPeer r1 hd).elim
    | relay r2 =>
      simp only [K4Job.dst, K4Job.seg] at hd hs
      have hr : otherNode r1 = r2 := by rw [hs, otherNode_invol]
      rw [hr] at hd; exact (intraPeer_ne r2 hd.symm).elim
  | direct r1 =>
    cases j2 with
    | nbi r2 =>
      simp only [K4Job.dst, K4Job.seg] at hd hs; subst hs
      exact (otherNode_ne_intraPeer r1 hd.symm).elim
    | direct r2 => exact congrArg K4Job.direct hs
    | relay r2 =>
      simp only [K4Job.dst, K4Job.seg] at hd hs
      rw [intraPeer_inj hd] at hs; exact (otherNode_ne r2 hs.symm).elim
  | relay r1 =>
    cases j2 with
    | nbi r2 =>
      simp only [K4Job.dst, K4Job.seg] at hd hs
      have hr : r1 = otherNode r2 := by rw [← hs, otherNode_invol]
      rw [← hr] at hd; exact (intraPeer_ne r1 hd).elim
    | direct r2 =>
      simp only [K4Job.dst, K4Job.seg] at hd hs
      rw [intraPeer_inj hd] at hs; exact (otherNode_ne r2 hs).elim
    | relay r2 =>
      simp only [K4Job.dst, K4Job.seg] at hd hs
      exact congrArg K4Job.relay (intraPeer_inj hd)

theorem k4Job_transfer_inj {j1 j2 : K4Job} (h : j1.transfer = j2.transfer) : j1 = j2 := by
  have hc := congrArg Transfer.completion h
  cases j1 <;> cases j2 <;>
    simp only [K4Job.transfer, k4NbiPut, k4DirectPut, k4RelayPut, Option.some.injEq,
      Bump.mk.injEq, Counter.word.injEq] at hc
  all_goals
    obtain ⟨hd, hs⟩ := flag_pair_ne _ _ _ _ hc.1
    exact k4Job_dst_seg_inj hd hs

theorem jobOfPair_dst_seg (dst src : Fin 4) (ne : src ≠ dst) :
    (jobOfPair dst src).dst = dst ∧ (jobOfPair dst src).seg = src := by
  unfold jobOfPair
  rcases peer_cases dst src ne with h1 | h2 | h3
  · rw [if_pos h1]; exact ⟨by simp [K4Job.dst, h1, otherNode_invol], rfl⟩
  · have hne : src ≠ otherNode dst := by rw [h2]; exact (otherNode_ne_intraPeer dst).symm
    rw [if_neg hne, if_pos h2]; exact ⟨by simp [K4Job.dst, h2, intraPeer_invol], rfl⟩
  · have h1' : src ≠ otherNode dst := by rw [h3]; exact (otherNode_ne_diagPeer dst).symm
    have h2' : src ≠ intraPeer dst := by rw [h3]; exact (intraPeer_ne_diagPeer dst).symm
    rw [if_neg h1', if_neg h2']
    exact ⟨by simp [K4Job.dst, intraPeer_invol], by simp [K4Job.seg, h3, diagPeer]⟩

theorem k4Job_transfer_eq (j : K4Job) :
    j.transfer =
      ⟨[byteAt j.srcRank (j.seg.val * 2), byteAt j.srcRank (j.seg.val * 2 + 1)],
       [byteAt j.dst (j.seg.val * 2), byteAt j.dst (j.seg.val * 2 + 1)],
       j.isNbi,
       some ⟨.word (signalAt j.dst j.seg), .set, 11, .shmem .release⟩⟩ := by
  cases j <;> rfl

/-! ### Actor classification and `SoundLaunch` (including `RosterDiscipline`) -/

private inductive K4Role (numThreads : Nat) : Agent → List Emission → Prop where
  | nbi (r : Fin 4) : K4Role numThreads (nbiCta r) [⟨nbiCta r, .initiate (k4NbiPut r), .noValue⟩]
  | direct (r : Fin 4) : K4Role numThreads (directCta r) [⟨directCta r, .initiate (k4DirectPut r), .noValue⟩]
  | relay (r : Fin 4) : K4Role numThreads (relayCta r) (k4RelayEmissions r)
  | parent (r : Fin 4) : K4Role numThreads (waitCta r) (k4ParentEmissions numThreads r)
  | lane (r : Fin 4) (t : Nat) (ht : t < numThreads) :
      K4Role numThreads (waitLane r t) (k4LaneEmissions r t)

private theorem k4Role_of_some {numThreads : Nat} {a : Agent} {ems : List Emission}
    (h : k4Emissions numThreads a = some ems) : K4Role numThreads a ems := by
  cases a with
  | rank _ => simp [k4Emissions] at h
  | group _ _ => simp [k4Emissions] at h
  | cta c =>
    rcases c with ⟨r, pids⟩
    cases pids with
    | nil => simp [k4Emissions] at h
    | cons pid rest =>
      cases rest with
      | cons _ _ => simp [k4Emissions] at h
      | nil =>
        simp only [k4Emissions] at h
        split at h
        · rename_i hr
          let rf : Fin 4 := ⟨r, hr⟩
          split at h
          · rename_i heq; subst pid; cases h; exact K4Role.parent rf
          · split at h
            · rename_i heq; subst pid; cases h; exact K4Role.nbi rf
            · split at h
              · rename_i heq; subst pid; cases h; exact K4Role.direct rf
              · split at h
                · rename_i heq; subst pid; cases h; exact K4Role.relay rf
                · cases h
        · cases h
  | thread c g t =>
    rcases c with ⟨r, pids⟩
    cases pids with
    | nil => simp [k4Emissions] at h
    | cons pid rest =>
      cases rest with
      | cons _ _ => simp [k4Emissions] at h
      | nil =>
        cases g with
        | succ _ => simp [k4Emissions] at h
        | zero =>
          simp only [k4Emissions] at h
          split at h
          · rename_i hr
            split at h
            · rename_i hpt; rcases hpt with ⟨heq, ht⟩; subst pid; cases h
              exact K4Role.lane ⟨r, hr⟩ t ht
            · cases h
          · cases h

private theorem k4_actor_within {numThreads : Nat} {a : Agent} {ems : List Emission}
    (hA : k4Emissions numThreads a = some ems) {em : Emission} (hem : em ∈ ems) :
    em.actor.within a ∧
    (em.actor = a ∨ ∃ r : Fin 4, a = relayCta r ∧ em.actor = relayThread0 r) := by
  cases k4Role_of_some hA with
  | nbi r => simp at hem; subst hem; exact ⟨by simp [nbiCta, Agent.within, Agent.cta?], Or.inl rfl⟩
  | direct r => simp at hem; subst hem; exact ⟨by simp [directCta, Agent.within, Agent.cta?], Or.inl rfl⟩
  | relay r =>
    simp [k4RelayEmissions] at hem
    rcases hem with rfl | rfl | rfl | rfl
    · exact ⟨by simp [relayThread0, relayCta, Agent.within, Agent.cta?], Or.inr ⟨r, rfl, rfl⟩⟩
    · exact ⟨by simp [relayCta, Agent.within, Agent.cta?], Or.inl rfl⟩
    · exact ⟨by simp [relayCta, Agent.within, Agent.cta?], Or.inl rfl⟩
    · exact ⟨by simp [relayCta, Agent.within, Agent.cta?], Or.inl rfl⟩
  | parent r =>
    simp [k4ParentEmissions] at hem
    rcases hem with rfl | rfl <;> exact ⟨by simp [waitCta, Agent.within, Agent.cta?], Or.inl rfl⟩
  | lane r t _ =>
    obtain ⟨ev, _, rfl⟩ := List.mem_map.mp hem
    exact ⟨by simp [waitLane, Waiting.laneActor, Agent.within], Or.inl rfl⟩

/-- `stepCount` for K4 actors (unchanged by `segment`/`deliver`, incremented by `1` on `fire`). -/
def stepCount (s : Config Nat) (a : Agent) (maxLen : Nat) : Nat :=
  match s.pc a with
  | none => maxLen
  | some (.ready n) => n
  | some (.waiting _ _ cont) => cont [] - 1

/-- Standalone structural + barrier-roster invariant holding from ANY initial `DistState`
(used directly to discharge `nestedPath`, `uniqueThreadPath`, and `rosters` in `SoundLaunch`). -/
private structure K4SoundInv (numThreads : Nat) (reach : ShmemReach) (w : CellWrites) (s : Config Nat) : Prop where
  pcShape : ∀ a,
    match k4Emissions numThreads a with
    | none => s.pc a = none
    | some ems =>
        match s.pc a with
        | none => True
        | some (.ready n) => n ≤ ems.length
        | some (.waiting e tail cont) =>
            tail = [] ∧ ∃ n < ems.length, ∃ em,
              ems[n]? = some em ∧ e = em ∧ cont = fun _ => n + 1
  ownerProgram : ∀ x ∈ s.history, ∀ a, x.program? = some a →
    (k4Emissions numThreads a).isSome ∧
    (x.owner = a ∨ ∃ r : Fin 4, a = relayCta r ∧ x.owner = relayThread0 r)
  pendingNoBar : ∀ o ∈ s.pending, ∀ bp, o.transfer.completion = some bp → ¬ bp.counter.IsBarrier
  arrivalsCount : ∀ (r : Fin 4),
    Trace.arrivals s.trace (relayCta r) (relayPhase r) =
      if 2 ≤ stepCount s (relayCta r) 4 then 1 else 0
  noOtherBar : ∀ x ∈ s.trace, ∀ c, c.IsBarrier →
    (∀ b, x.2.bump? = some b → b.counter = c →
      ∃ r : Fin 4, c = relayPhase r ∧ x.1 = relayCta r ∧ b = ⟨relayPhase r, .add, 1, .atomic .cta .release⟩) ∧
    (∀ cmp n m, x.2 = .wait c cmp n m →
      ∃ r : Fin 4, c = relayPhase r ∧ x.1 = relayCta r ∧ cmp = .ge ∧ n = 1)
  rosterOk : RosterDiscipline (k4Launch numThreads reach w) s.trace

private theorem k4_roster_eq_indep (numThreads : Nat) (r1 r2 : ShmemReach) (w1 w2 : CellWrites)
    (tr : Trace) :
    RosterDiscipline (k4Launch numThreads r1 w1) tr ↔ RosterDiscipline (k4Launch numThreads r2 w2) tr := by
  rfl

private theorem relayPhase_inj {r1 r2 : Fin 4} (h : relayPhase r1 = relayPhase r2) : r1 = r2 := by
  simp [relayPhase, relayCtaId] at h; exact Fin.ext h.1

private theorem relayCta_inj {r1 r2 : Fin 4} (h : relayCta r1 = relayCta r2) : r1 = r2 := by
  simp [relayCta, relayCtaId] at h; exact Fin.ext h.1

private theorem list_append_singleton_split {α : Type _} {xs pre post : List α} {a x : α}
    (h : xs ++ [a] = pre ++ x :: post) :
    (post = [] ∧ pre = xs ∧ x = a) ∨ ∃ mid, xs = pre ++ x :: mid := by
  cases post with
  | nil =>
    have h' : xs ++ [a] = pre ++ [x] := h
    have ⟨hp, hx⟩ := List.append_inj' h' rfl
    exact Or.inl ⟨rfl, hp.symm, (List.cons.inj hx).1.symm⟩
  | cons z zs =>
    have hlen : pre.length < xs.length := by
      have := congrArg List.length h; simp at this; omega
    have hxAt : xs[pre.length]? = some x := by
      have h1 := congrArg (fun l => l[pre.length]?) h
      dsimp only at h1
      rw [List.getElem?_append_left hlen, List.getElem?_append_right (Nat.le_refl _)] at h1
      simpa using h1
    have hpreEq : xs.take pre.length = pre := by
      have h1 := congrArg (List.take pre.length) h
      rw [List.take_append_of_le_length (Nat.le_of_lt hlen)] at h1
      simpa using h1
    refine Or.inr ⟨xs.drop (pre.length + 1), ?_⟩
    conv_lhs => rw [← List.take_append_drop pre.length xs]
    rw [hpreEq]
    congr 1
    rw [List.drop_eq_getElem_cons hlen]
    congr 1
    exact Option.some.inj ((List.getElem?_eq_getElem hlen).symm.trans hxAt)

private theorem k4SoundInv_run {numThreads : Nat} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (k4Launch numThreads reach w) ((k4Launch numThreads reach w).initial init) sched f) :
    K4SoundInv numThreads reach w f := by
  have initOk : K4SoundInv numThreads reach w ((k4Launch numThreads reach w).initial init) := by
    refine ⟨?_, by simp [Launch.initial], by simp [Launch.initial], ?_,
      by simp [Launch.initial, Machine.trace], ?_⟩
    · intro a
      cases he : k4Emissions numThreads a <;> simp [Launch.initial, k4Launch, he]
    · intro r
      have hsc : stepCount ((k4Launch numThreads reach w).initial init) (relayCta r) 4 = 0 := by
        simp [stepCount, Launch.initial, k4Launch, k4Emissions_relay]
      rw [hsc]
      simp [Trace.arrivals, Launch.initial, Machine.trace]
    · intro pre x post h; simp [Launch.initial, Machine.trace] at h
  have stepOk : ∀ {s u : Config Nat} {c : Choice},
      K4SoundInv numThreads reach w s →
      step (k4Launch numThreads reach w) s c u →
      K4SoundInv numThreads reach w u := by
    intro s u c inv st
    cases st with
    | @segment a pc seg mem atPC _ _ _ success =>
      subst seg; change some s.mem = some mem at success; cases success
      have haSome : ∃ ems, k4Emissions numThreads a = some ems := by
        have hsh := inv.pcShape a
        cases he : k4Emissions numThreads a with
        | none => rw [he] at hsh; rw [hsh] at atPC; cases atPC
        | some ems => exact ⟨ems, rfl⟩
      obtain ⟨ems, hA⟩ := haSome
      have hle : pc ≤ ems.length := by have hsh := inv.pcShape a; rw [hA, atPC] at hsh; exact hsh
      let sSeg : Config Nat :=
        { s with
          history := s.history ++ [.segment a ∅ ∅]
          pc := Function.update s.pc a (((k4Launch numThreads reach w).program a).next pc s.mem).cursor }
      have hscRelay : ∀ r : Fin 4, stepCount sSeg (relayCta r) 4 = stepCount s (relayCta r) 4 := by
        intro r
        by_cases hba : relayCta r = a
        · subst a
          rw [k4Emissions_relay] at hA; cases hA
          simp only [sSeg, stepCount, Function.update_self, k4Launch, k4Emissions_relay, Option.bind_some]
          cases hget : (k4RelayEmissions r)[pc]? with
          | some em => simp [Next.cursor, atPC]
          | none =>
            have hge := List.getElem?_eq_none_iff.mp hget
            simp [k4RelayEmissions] at hle hge
            have heq : pc = 4 := by omega
            simp [Next.cursor, atPC, heq]
        · simp [sSeg, stepCount, Function.update_of_ne hba]
      have htr : sSeg.trace = s.trace := by
        simp [sSeg, Machine.trace, Occurrence.event?]
      change K4SoundInv numThreads reach w sSeg
      refine ⟨?_, ?_, inv.pendingNoBar, ?_, by simpa [htr] using inv.noOtherBar, by simpa [htr] using inv.rosterOk⟩
      · intro b
        by_cases hba : b = a
        · subst b; rw [hA]; simp only [sSeg, Function.update_self]
          change match (((k4Launch numThreads reach w).program a).next pc s.mem).cursor with
            | none => True
            | some (.ready n) => n ≤ ems.length
            | some (.waiting e tail cont) =>
                tail = [] ∧ ∃ n < ems.length, ∃ em, ems[n]? = some em ∧ e = em ∧ cont = fun _ => n + 1
          simp only [k4Launch, hA, Option.bind_some]
          cases hget : ems[pc]? with
          | none => simp [Next.cursor]
          | some em =>
            have hlt : pc < ems.length := (List.getElem?_eq_some_iff.mp hget).1
            dsimp only [Next.cursor]
            exact ⟨rfl, pc, hlt, em, hget, rfl, rfl⟩
        · simpa [sSeg, Function.update_of_ne hba] using inv.pcShape b
      · intro x hx b hp
        rcases List.mem_append.mp hx with old | hnew
        · exact inv.ownerProgram x old b hp
        · simp at hnew; subst hnew; simp [Occurrence.program?, Occurrence.owner] at hp ⊢
          subst hp; exact ⟨by simp [hA], Or.inl rfl⟩
      · intro r; rw [htr, hscRelay r]; exact inv.arrivalsCount r
    | @fire a h t k final vs atPC _ fires =>
      have haSome : ∃ ems, k4Emissions numThreads a = some ems := by
        have hsh := inv.pcShape a
        cases he : k4Emissions numThreads a with
        | none => rw [he] at hsh; rw [hsh] at atPC; cases atPC
        | some ems => exact ⟨ems, rfl⟩
      obtain ⟨ems, hA⟩ := haSome
      have hshA := inv.pcShape a; rw [hA, atPC] at hshA
      obtain ⟨rfl, n, hnLt, em, hget, hEq, rfl⟩ := hshA
      subst h
      cases fires with
      | @cons _ _ m' p' v' _ _ _ _ _ _ fire tailFires =>
        cases tailFires
        let u' : Config Nat :=
          { mem := m', history := s.history ++ [.issued a em], pending := p',
            pc := Function.update s.pc a (some (.ready (n + 1))) }
        change K4SoundInv numThreads reach w u'
        have htr' : u'.trace = s.trace ++ [(em.actor, em.event)] := by
          simp [u', Machine.trace, Occurrence.event?]
        have hpc' : ∀ b,
            match k4Emissions numThreads b with
            | none => u'.pc b = none
            | some emsB =>
                match u'.pc b with
                | none => True
                | some (.ready m) => m ≤ emsB.length
                | some (.waiting e tail' cont) =>
                    tail' = [] ∧ ∃ m < emsB.length, ∃ em', emsB[m]? = some em' ∧ e = em' ∧ cont = fun _ => m + 1 := by
          intro b
          by_cases hba : b = a
          · subst b; rw [hA]; simp only [u', Function.update_self]; omega
          · simpa [u', Function.update_of_ne hba] using inv.pcShape b
        have hown' : ∀ x ∈ u'.history, ∀ b, x.program? = some b →
            (k4Emissions numThreads b).isSome ∧
            (x.owner = b ∨ ∃ r : Fin 4, b = relayCta r ∧ x.owner = relayThread0 r) := by
          intro x hx b hp
          rcases List.mem_append.mp hx with old | hnew
          · exact inv.ownerProgram x old b hp
          · simp at hnew; subst hnew
            simp [Occurrence.program?, Occurrence.owner] at hp ⊢
            subst hp
            exact ⟨by simp [hA], (k4_actor_within hA (List.mem_of_getElem? hget)).2⟩
        have hpend' : ∀ o ∈ u'.pending, ∀ bp, o.transfer.completion = some bp → ¬ bp.counter.IsBarrier := by
          intro o ho bp hbp
          cases fire with
          | initiate _ tr _ =>
            rcases List.mem_cons.mp ho with rfl | old
            · have hemM := List.mem_of_getElem? hget
              cases k4Role_of_some hA with
              | nbi r =>
                simp at hemM; rcases hemM with ⟨_, rfl⟩
                simp [k4NbiPut] at hbp; subst hbp; simp [Counter.IsBarrier]
              | direct r =>
                simp at hemM; rcases hemM with ⟨_, rfl⟩
                simp [k4DirectPut] at hbp; subst hbp; simp [Counter.IsBarrier]
              | relay r =>
                simp [k4RelayEmissions, k4Poll, relayArrEvent, relayBarEvent] at hemM
                rcases hemM with ⟨_, rfl⟩
                simp [k4RelayPut] at hbp; subst hbp; simp [Counter.IsBarrier]
              | parent r =>
                simp [k4ParentEmissions, ctaEntry, ctaExit] at hemM
              | lane r t _ =>
                obtain ⟨ev, hev, heq⟩ := List.mem_map.mp hemM
                have hevEq : ev = .initiate tr := congrArg Emission.event heq
                subst hevEq
                unfold k4LaneEvents at hev; simp only [List.mem_append, List.mem_singleton] at hev
                rcases hev with (h1 | hmid) | h2
                · simp [threadEntry] at h1
                · split at hmid <;> simp [k4Poll] at hmid
                · simp [threadExit] at h2
            · exact inv.pendingNoBar o old bp hbp
          | _ => exact inv.pendingNoBar o ho bp hbp
        -- Helper: split whether this emission is a barrier event (only relayArrEvent or relayBarEvent)
        have hbarCases :
            (∃ r : Fin 4, a = relayCta r ∧ n = 1 ∧ em = ⟨relayCta r, relayArrEvent r, .noValue⟩) ∨
            (∃ r : Fin 4, a = relayCta r ∧ n = 2 ∧ em = ⟨relayCta r, relayBarEvent r, .noValue⟩) ∨
            ((∀ r : Fin 4, a = relayCta r → n ≠ 1) ∧
             ∀ c, c.IsBarrier →
               (∀ b, em.event.bump? = some b → b.counter ≠ c) ∧
               ∀ cmp num m, em.event ≠ .wait c cmp num m) := by
          cases k4Role_of_some hA with
          | nbi r =>
            have hn0 : n = 0 := by simp at hnLt; omega
            subst hn0; simp at hget; subst hget
            refine Or.inr (Or.inr ⟨?_, fun c _ => ⟨fun _ hb => (by cases hb), fun _ _ _ h => (by cases h)⟩⟩)
            intro r' e
            simp [nbiCta, nbiCtaId, relayCta, relayCtaId] at e
            have hr : r = r' := Fin.ext e.1; subst hr
            exact (otherNode_ne_diagPeer r (Fin.ext e.2)).elim
          | direct r =>
            have hn0 : n = 0 := by simp at hnLt; omega
            subst hn0; simp at hget; subst hget
            refine Or.inr (Or.inr ⟨?_, fun c _ => ⟨fun _ hb => (by cases hb), fun _ _ _ h => (by cases h)⟩⟩)
            intro r' e
            simp [directCta, directCtaId, relayCta, relayCtaId] at e
            have hr : r = r' := Fin.ext e.1; subst hr
            exact (intraPeer_ne_diagPeer r (Fin.ext e.2)).elim
          | relay r =>
            have hn4 : n = 0 ∨ n = 1 ∨ n = 2 ∨ n = 3 := by simp [k4RelayEmissions] at hnLt; omega
            rcases hn4 with rfl | rfl | rfl | rfl
            · simp [k4RelayEmissions] at hget; subst hget
              exact Or.inr (Or.inr ⟨fun _ _ h => (by cases h),
                fun c hbar => ⟨fun _ hb => (by simp [k4Poll, Event.bump?] at hb),
                  fun _ _ _ h => (by simp [k4Poll] at h; rcases h with ⟨rfl, _⟩; exact hbar)⟩⟩)
            · simp [k4RelayEmissions] at hget; subst hget
              exact Or.inl ⟨r, rfl, rfl, rfl⟩
            · simp [k4RelayEmissions] at hget; subst hget
              exact Or.inr (Or.inl ⟨r, rfl, rfl, rfl⟩)
            · simp [k4RelayEmissions] at hget; subst hget
              exact Or.inr (Or.inr ⟨fun _ _ h => (by cases h),
                fun c _ => ⟨fun _ hb => (by cases hb), fun _ _ _ h => (by cases h)⟩⟩)
          | parent r =>
            have hemM := List.mem_of_getElem? hget
            simp [k4ParentEmissions] at hemM
            have hneR : ∀ r' : Fin 4, waitCta r ≠ relayCta r' := fun r' e => by
              simp [waitCta, waitCtaId, Waiting.cta, relayCta, relayCtaId] at e
              exact (diagPeer_ne r') (Fin.ext (e.2.symm.trans e.1))
            rcases hemM with rfl | rfl
            · exact Or.inr (Or.inr ⟨fun r' e => (hneR r' e).elim,
                fun c hbar => ⟨fun _ hb => by simp [ctaEntry, Event.bump?] at hb; subst hb; intro he; subst he; exact hbar,
                  fun _ _ _ h => by simp [ctaEntry] at h⟩⟩)
            · exact Or.inr (Or.inr ⟨fun r' e => (hneR r' e).elim,
                fun c hbar => ⟨fun _ hb => by simp [ctaExit, Event.bump?] at hb,
                  fun _ _ _ h => by simp [ctaExit] at h; rcases h with ⟨rfl, _⟩; exact hbar⟩⟩)
          | lane r t _ =>
            have hneR : ∀ r' : Fin 4, waitLane r t ≠ relayCta r' := fun r' e => by
              simp [waitLane, Waiting.laneActor, relayCta] at e
            obtain ⟨ev, hev, rfl⟩ := List.mem_map.mp (List.mem_of_getElem? hget)
            unfold k4LaneEvents at hev; simp only [List.mem_append, List.mem_singleton] at hev
            rcases hev with (rfl | hmid) | rfl
            · exact Or.inr (Or.inr ⟨fun r' e => (hneR r' e).elim,
                fun c hbar => ⟨fun _ hb => by simp [threadEntry, Event.bump?] at hb,
                  fun _ _ _ h => by simp [threadEntry] at h; rcases h with ⟨rfl, _⟩; exact hbar⟩⟩)
            · split at hmid
              · simp at hmid; subst hmid
                exact Or.inr (Or.inr ⟨fun r' e => (hneR r' e).elim,
                  fun c hbar => ⟨fun _ hb => by simp [k4Poll, Event.bump?] at hb,
                    fun _ _ _ h => by simp [k4Poll] at h; rcases h with ⟨rfl, _⟩; exact hbar⟩⟩)
              · simp at hmid
            · exact Or.inr (Or.inr ⟨fun r' e => (hneR r' e).elim,
                fun c hbar => ⟨fun _ hb => by simp [threadExit, Event.bump?] at hb; subst hb; intro he; subst he; exact hbar,
                  fun _ _ _ h => by simp [threadExit] at h⟩⟩)
        -- Helper to extend RosterDiscipline by one appended trace event
        have extendRoster :
            (∀ c, c.IsBarrier →
              (∀ b, em.event.bump? = some b → b.counter = c →
                ∃ members m, (k4Launch numThreads reach w).roster c = some members ∧ members.Nodup ∧
                  (k4Launch numThreads reach w).initialCount c = 0 ∧
                  em.actor ∈ members ∧ b = ⟨c, .add, 1, m⟩ ∧
                  (Trace.arrivals s.trace em.actor c = 0 ∨
                    ∃ m', (em.actor, .wait c .ge (Trace.arrivals s.trace em.actor c * members.length) m') ∈ s.trace)) ∧
              ∀ cmp num m members, em.event = .wait c cmp num m →
                (k4Launch numThreads reach w).roster c = some members →
                em.actor ∈ members ∧ cmp = .ge ∧ 0 < Trace.arrivals s.trace em.actor c ∧
                  num = Trace.arrivals s.trace em.actor c * members.length) →
            RosterDiscipline (k4Launch numThreads reach w) u'.trace := by
          intro hlast pre x post heq c hbar
          rw [htr'] at heq
          rcases list_append_singleton_split heq with ⟨rfl, rfl, rfl⟩ | ⟨mid, hmid⟩
          · exact hlast c hbar
          · exact inv.rosterOk pre x mid hmid c hbar
        rcases hbarCases with ⟨r0, rfl, rfl, rfl⟩ | ⟨r0, rfl, rfl, rfl⟩ | ⟨hnotArr, hnoBar⟩
        · -- relayArrEvent r0 (n = 1 → 2)
          have harr0 : Trace.arrivals s.trace (relayCta r0) (relayPhase r0) = 0 := by
            have h := inv.arrivalsCount r0; simp [stepCount, atPC] at h; exact h
          refine ⟨hpc', hown', hpend', ?_, ?_, extendRoster ?_⟩
          · intro r
            rw [htr', Trace.arrivals, List.countP_append]
            by_cases hr : r = r0
            · subst r
              have hsc1 : stepCount u' (relayCta r0) 4 = 2 := by simp [u', stepCount]
              change Trace.arrivals s.trace (relayCta r0) (relayPhase r0) + _ = _
              rw [harr0, hsc1]; simp [relayArrEvent, Event.bump?]
            · have hneC : relayCta r ≠ relayCta r0 := fun e => hr (relayCta_inj e)
              have hscO : stepCount u' (relayCta r) 4 = stepCount s (relayCta r) 4 := by
                simp [u', stepCount, Function.update_of_ne hneC]
              change Trace.arrivals s.trace (relayCta r) (relayPhase r) + _ = _
              rw [inv.arrivalsCount r, hscO]
              have hneP : relayPhase r0 ≠ relayPhase r := fun e => hr (relayPhase_inj e).symm
              simp [relayArrEvent, Event.bump?, hneP]
          · intro x hx c hbar
            rw [htr'] at hx
            rcases List.mem_append.mp hx with old | hnew
            · exact inv.noOtherBar x old c hbar
            · simp at hnew; subst hnew
              exact ⟨fun b hb hc => by
                simp [relayArrEvent, Event.bump?] at hb; subst hb; subst hc
                exact ⟨r0, rfl, rfl, rfl⟩,
                fun _ _ _ hw => by simp [relayArrEvent] at hw⟩
          · intro c _
            refine ⟨fun b hb hc => ?_, fun _ _ _ _ hw _ => by simp [relayArrEvent] at hw⟩
            simp [relayArrEvent, Event.bump?] at hb; subst hb; subst hc
            exact ⟨[relayCta r0], .atomic .cta .release, by simp [k4Launch], by simp,
              by simp [Launch.initialCount, k4Launch, relayPhase], by simp, rfl, Or.inl harr0⟩
        · -- relayBarEvent r0 (n = 2 → 3)
          have harr1 : Trace.arrivals s.trace (relayCta r0) (relayPhase r0) = 1 := by
            have h := inv.arrivalsCount r0; simp [stepCount, atPC] at h; exact h
          refine ⟨hpc', hown', hpend', ?_, ?_, extendRoster ?_⟩
          · intro r
            rw [htr', Trace.arrivals, List.countP_append]
            change Trace.arrivals s.trace (relayCta r) (relayPhase r) + _ = _
            have hzero : List.countP (fun x => decide (x.1 = relayCta r ∧ x.2.bump?.map Bump.counter = some (relayPhase r)))
                [(relayCta r0, relayBarEvent r0)] = 0 := by
              simp [relayBarEvent, Event.bump?]
            rw [hzero, Nat.add_zero, inv.arrivalsCount r]
            by_cases hr : r = r0
            · subst r; simp [u', stepCount, atPC]
            · have hneC : relayCta r ≠ relayCta r0 := fun e => hr (relayCta_inj e)
              simp [u', stepCount, Function.update_of_ne hneC]
          · intro x hx c hbar
            rw [htr'] at hx
            rcases List.mem_append.mp hx with old | hnew
            · exact inv.noOtherBar x old c hbar
            · simp at hnew; subst hnew
              exact ⟨fun b hb _ => by simp [relayBarEvent, Event.bump?] at hb,
                fun cmp num m hw => by
                  simp [relayBarEvent] at hw; rcases hw with ⟨rfl, rfl, rfl, rfl⟩
                  exact ⟨r0, rfl, rfl, rfl, rfl⟩⟩
          · intro c _
            refine ⟨fun b hb _ => by simp [relayBarEvent, Event.bump?] at hb,
              fun cmp num m members hw hros => ?_⟩
            simp [relayBarEvent] at hw; rcases hw with ⟨rfl, rfl, rfl, rfl⟩
            simp [k4Launch] at hros; subst hros
            exact ⟨by simp, rfl, by rw [harr1]; exact Nat.zero_lt_one, by simp [harr1]⟩
        · -- Non-barrier emission
          refine ⟨hpc', hown', hpend', ?_, ?_, extendRoster ?_⟩
          · intro r
            rw [htr', Trace.arrivals, List.countP_append]
            change Trace.arrivals s.trace (relayCta r) (relayPhase r) + _ = _
            have hzero : List.countP (fun x => decide (x.1 = relayCta r ∧ x.2.bump?.map Bump.counter = some (relayPhase r)))
                [(em.actor, em.event)] = 0 := by
              simp only [List.countP_cons, List.countP_nil, Nat.zero_add]
              cases hb : em.event.bump? with
              | none => simp
              | some b =>
                have hne : b.counter ≠ relayPhase r := (hnoBar (relayPhase r) trivial).1 b hb
                simp [hne]
            rw [hzero, Nat.add_zero, inv.arrivalsCount r]
            by_cases hr : relayCta r = a
            · subst a
              have hne1 : n ≠ 1 := hnotArr r rfl
              simp only [u', stepCount, Function.update_self, atPC]
              by_cases h2 : 2 ≤ n <;> simp [h2, show 2 ≤ n + 1 ↔ 2 ≤ n by omega]
            · simp [u', stepCount, Function.update_of_ne hr]
          · intro x hx c hbar
            rw [htr'] at hx
            rcases List.mem_append.mp hx with old | hnew
            · exact inv.noOtherBar x old c hbar
            · simp at hnew; subst hnew
              exact ⟨fun b hb hc => ((hnoBar c hbar).1 b hb hc).elim,
                fun cmp num m hw => ((hnoBar c hbar).2 cmp num m hw).elim⟩
          · intro c hbar
            exact ⟨fun b hb hc => ((hnoBar c hbar).1 b hb hc).elim,
              fun cmp num m _ hw _ => ((hnoBar c hbar).2 cmp num m hw).elim⟩
    | @deliver pre post o bp old queue bound _ _ _ _ _ =>
      have hoMem : o ∈ s.pending := by rw [queue]; simp
      have hnb : ¬ bp.counter.IsBarrier := inv.pendingNoBar o hoMem bp bound
      let sDel : Config Nat :=
        { s with
          mem := deliverMemory w s.toMachine o bp old
          pending := pre ++ post
          history := s.history ++ [.delivered o.owner o.transfer o.start] }
      have htr' : sDel.trace = s.trace ++ [(o.owner, .complete o.transfer)] := by
        simp [sDel, Machine.trace, Occurrence.event?]
      change K4SoundInv numThreads reach w sDel
      refine ⟨inv.pcShape, ?_, fun u hu => inv.pendingNoBar u (by rw [queue]; simp [sDel] at hu ⊢; tauto),
        ?_, ?_, ?_⟩
      · intro x hx b hp
        rcases List.mem_append.mp hx with old | hnew
        · exact inv.ownerProgram x old b hp
        · simp at hnew; subst hnew; simp [Occurrence.program?] at hp
      · intro r
        rw [htr', Trace.arrivals, List.countP_append]
        change Trace.arrivals s.trace (relayCta r) (relayPhase r) + _ = _
        have hne : bp.counter ≠ relayPhase r := fun e => hnb (e ▸ trivial)
        have hzero : List.countP (fun x => decide (x.1 = relayCta r ∧ x.2.bump?.map Bump.counter = some (relayPhase r)))
            [(o.owner, Event.complete o.transfer)] = 0 := by
          simp [Event.bump?, bound, hne]
        rw [hzero, Nat.add_zero]; exact inv.arrivalsCount r
      · intro x hx c hbar
        rw [htr'] at hx
        rcases List.mem_append.mp hx with old | hnew
        · exact inv.noOtherBar x old c hbar
        · simp at hnew; subst hnew
          exact ⟨fun b hb hc => by simp [Event.bump?, bound] at hb; subst hb; subst hc; exact (hnb hbar).elim,
            fun _ _ _ hw => by cases hw⟩
      · intro pre' x post' heq c hbar
        rw [htr'] at heq
        rcases list_append_singleton_split heq with ⟨rfl, rfl, rfl⟩ | ⟨mid, hmid⟩
        · exact ⟨fun b hb hc => by simp [Event.bump?, bound] at hb; subst hb; subst hc; exact (hnb hbar).elim,
            fun _ _ _ _ hw _ => by cases hw⟩
        · exact inv.rosterOk pre' x mid hmid c hbar
  have go : ∀ {s u : Config Nat} {cs : Schedule},
      K4SoundInv numThreads reach w s →
      Run (k4Launch numThreads reach w) s cs u →
      K4SoundInv numThreads reach w u := by
    intro s u cs h r
    induction r with
    | nil => exact h
    | cons st _ ih => exact ih (stepOk h st)
  exact go initOk run

/-- `k4Launch` satisfies all seven `SoundLaunch` obligations, including `nestedPath`
for thread 0 within each relay CTA, `uniqueThreadPath`, and `RosterDiscipline` on
all four relay CTA `__syncthreads()` phase barriers. -/
theorem k4_soundLaunch (numThreads : Nat) (reach : ShmemReach) (w : CellWrites) :
    SoundLaunch (k4Launch numThreads reach w) where
  localNext a _ _ _ _ _ := rfl
  footprints a _ :=
    ⟨fun _ _ h _ _ => by cases h; rfl,
     fun s _ h => by cases h; exact ⟨⟨s.view a, (s.setView_view a).symm⟩, fun _ _ _ => rfl⟩,
     fun _ _ _ hloc => ⟨rfl, rfl, fun _ h => by cases h; exact ⟨_, rfl, fun _ hp => hp.elim, hloc⟩⟩⟩
  pidLength a c hstart hcta := by
    simp only [k4Launch] at hstart
    cases he : k4Emissions numThreads a with
    | none => simp [he] at hstart
    | some ems =>
      cases k4Role_of_some he with
      | nbi r => simp [nbiCta, nbiCtaId, Agent.cta?] at hcta; subst hcta; rfl
      | direct r => simp [directCta, directCtaId, Agent.cta?] at hcta; subst hcta; rfl
      | relay r => simp [relayCta, relayCtaId, Agent.cta?] at hcta; subst hcta; rfl
      | parent r => simp [waitCta, waitCtaId, Waiting.cta, Agent.cta?] at hcta; subst hcta; rfl
      | lane r t _ => simp [waitLane, Waiting.laneActor, Waiting.cta, Agent.cta?] at hcta; subst hcta; rfl
  groups a pc s h t k hnext := by
    simp only [k4Launch] at hnext
    cases hE : k4Emissions numThreads a with
    | none => simp [hE] at hnext
    | some ems =>
      rw [hE] at hnext
      cases hG : ems[pc]? with
      | none => simp [hG] at hnext
      | some em =>
        simp [hG] at hnext
        obtain ⟨rfl, rfl, rfl⟩ := hnext
        exact ⟨Or.inl rfl, fun x hx => by
          simp at hx; subst hx
          exact (k4_actor_within hE (List.mem_of_getElem? hG)).1⟩
  nestedPath s sched f run x hx y hy a hpx hpy := by
    have inv := k4SoundInv_run run
    rcases (inv.ownerProgram x hx a hpx).2 with h1 | ⟨r1, h1a, h1⟩ <;>
      rcases (inv.ownerProgram y hy a hpy).2 with h2 | ⟨r2, h2a, h2⟩
    · rw [h1, h2]; left; cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]
    · rw [h1, h2, h2a]; right; simp [relayThread0, relayCta, Agent.within, Agent.cta?]
    · rw [h1, h2, h1a]; left; simp [relayThread0, relayCta, Agent.within, Agent.cta?]
    · have hr := relayCta_inj (h1a.symm.trans h2a); subst hr
      rw [h1, h2]; left; simp [relayThread0, Agent.within]
  uniqueThreadPath s sched f run x hx y hy c g t hox hoy a b hpx hpy := by
    have inv := k4SoundInv_run run
    have hnoRelayThread : ∀ r : Fin 4, (k4Emissions numThreads (relayThread0 r)).isSome → False := by
      intro r h
      have hne : (diagPeer r).val ≠ r.val := fun e => diagPeer_ne r (Fin.ext e)
      simp [k4Emissions, relayThread0, relayCtaId, r.isLt, hne] at h
    rcases inv.ownerProgram x hx a hpx with ⟨haAct, h1 | ⟨r1, rfl, h1⟩⟩ <;>
      rcases inv.ownerProgram y hy b hpy with ⟨hbAct, h2 | ⟨r2, rfl, h2⟩⟩
    · rw [← h1, ← h2, hox, hoy]
    · have heq : a = relayThread0 r2 := h1.symm.trans (hox.trans (hoy.symm.trans h2))
      exact (hnoRelayThread r2 (heq ▸ haAct)).elim
    · have heq : b = relayThread0 r1 := h2.symm.trans (hoy.trans (hox.symm.trans h1))
      exact (hnoRelayThread r1 (heq ▸ hbAct)).elim
    · have heq : relayThread0 r1 = relayThread0 r2 := h1.symm.trans (hox.trans (hoy.symm.trans h2))
      simp [relayThread0, relayCtaId] at heq
      exact congrArg relayCta (Fin.ext heq.1)
  rosters s sched f run := (k4SoundInv_run run).rosterOk

#axiomsClean k4_soundLaunch

/-! ## All-schedule invariant for full K4 grid (`K4Inv`) -/

private theorem k4LaneEvents_length (r : Fin 4) (t : Nat) :
    (k4LaneEvents r t).length = k4LaneLen r t := by
  unfold k4LaneEvents k4LaneLen
  split_ifs <;> rfl

private def exitCount (numThreads : Nat) (s : Config Nat) (r : Fin 4) : Nat :=
  (List.range numThreads).countP fun t =>
    decide (k4LaneLen r t ≤ stepCount s (waitLane r t) (k4LaneLen r t))

private def K4Job.ownerLen : K4Job → Nat
  | .nbi _ => 1
  | .direct _ => 1
  | .relay _ => 4

private def K4Job.sendStep : K4Job → Nat
  | .nbi _ => 1
  | .direct _ => 1
  | .relay _ => 4

private def K4Job.sent (j : K4Job) (s : Config Nat) : Prop :=
  j.sendStep ≤ stepCount s j.owner j.ownerLen

private def K4JobDelivered (j : K4Job) (h : History) : Prop :=
  ∃ (idx : Nat) (st : Nat), h[idx]? = some (.delivered j.owner j.transfer st)

private def K4Job.expectedValues (init : DistState) (j : K4Job) : Option (List MemCell) :=
  if j.isNbi then none
  else some [init.cell (byteAt j.seg (j.seg.val * 2)), init.cell (byteAt j.seg (j.seg.val * 2 + 1))]

private theorem k4Job_owner_inj {j1 j2 : K4Job} (h : j1.owner = j2.owner) : j1 = j2 := by
  cases j1 with
  | nbi r1 =>
    cases j2 with
    | nbi r2 =>
      simp [K4Job.owner, nbiCta, nbiCtaId] at h; exact congrArg K4Job.nbi (Fin.ext h.1)
    | direct r2 =>
      simp [K4Job.owner, nbiCta, nbiCtaId, directCta, directCtaId] at h
      have hr : r1 = r2 := Fin.ext h.1; subst hr
      exact (otherNode_ne_intraPeer r1 (Fin.ext h.2)).elim
    | relay r2 =>
      simp [K4Job.owner, nbiCta, nbiCtaId, relayCta, relayCtaId] at h
      have hr : r1 = r2 := Fin.ext h.1; subst hr
      exact (otherNode_ne_diagPeer r1 (Fin.ext h.2)).elim
  | direct r1 =>
    cases j2 with
    | nbi r2 =>
      simp [K4Job.owner, directCta, directCtaId, nbiCta, nbiCtaId] at h
      have hr : r1 = r2 := Fin.ext h.1; subst hr
      exact (otherNode_ne_intraPeer r1 (Fin.ext h.2.symm)).elim
    | direct r2 =>
      simp [K4Job.owner, directCta, directCtaId] at h; exact congrArg K4Job.direct (Fin.ext h.1)
    | relay r2 =>
      simp [K4Job.owner, directCta, directCtaId, relayCta, relayCtaId] at h
      have hr : r1 = r2 := Fin.ext h.1; subst hr
      exact (intraPeer_ne_diagPeer r1 (Fin.ext h.2)).elim
  | relay r1 =>
    cases j2 with
    | nbi r2 =>
      simp [K4Job.owner, relayCta, relayCtaId, nbiCta, nbiCtaId] at h
      have hr : r1 = r2 := Fin.ext h.1; subst hr
      exact (otherNode_ne_diagPeer r1 (Fin.ext h.2.symm)).elim
    | direct r2 =>
      simp [K4Job.owner, relayCta, relayCtaId, directCta, directCtaId] at h
      have hr : r1 = r2 := Fin.ext h.1; subst hr
      exact (intraPeer_ne_diagPeer r1 (Fin.ext h.2.symm)).elim
    | relay r2 =>
      simp [K4Job.owner, relayCta, relayCtaId] at h; exact congrArg K4Job.relay (Fin.ext h.1)

private theorem k4Job_owner_ne_waitCta (j : K4Job) (r : Fin 4) : j.owner ≠ waitCta r := by
  intro h
  cases j with
  | nbi r0 =>
    simp [K4Job.owner, nbiCta, nbiCtaId, waitCta, waitCtaId, Waiting.cta] at h
    exact otherNode_ne r0 (Fin.ext (h.2.trans h.1.symm))
  | direct r0 =>
    simp [K4Job.owner, directCta, directCtaId, waitCta, waitCtaId, Waiting.cta] at h
    exact intraPeer_ne r0 (Fin.ext (h.2.trans h.1.symm))
  | relay r0 =>
    simp [K4Job.owner, relayCta, relayCtaId, waitCta, waitCtaId, Waiting.cta] at h
    exact diagPeer_ne r0 (Fin.ext (h.2.trans h.1.symm))

private theorem k4Job_owner_ne_waitLane (j : K4Job) (r : Fin 4) (t : Nat) : j.owner ≠ waitLane r t := by
  cases j <;> simp [K4Job.owner, nbiCta, directCta, relayCta, waitLane, Waiting.laneActor]

private theorem waitCta_ne_waitLane (r1 r2 : Fin 4) (t : Nat) : waitCta r1 ≠ waitLane r2 t := by
  simp [waitCta, waitLane, Waiting.laneActor]

private theorem waitCta_inj {r1 r2 : Fin 4} (h : waitCta r1 = waitCta r2) : r1 = r2 := by
  simp [waitCta, waitCtaId, Waiting.cta] at h; exact Fin.ext h

private theorem waitLane_inj {r1 r2 : Fin 4} {t1 t2 : Nat}
    (h : waitLane r1 t1 = waitLane r2 t2) : r1 = r2 ∧ t1 = t2 := by
  simp [waitLane, Waiting.laneActor, Waiting.cta] at h; exact ⟨Fin.ext h.1, h.2⟩

private theorem k4Job_completion (j : K4Job) :
    j.transfer.completion = some ⟨.word (signalAt j.dst j.seg), .set, 11, .shmem .release⟩ := by
  cases j <;> rfl

private theorem k4Job_dst_addrs (j : K4Job) :
    j.transfer.dst = [byteAt j.dst (j.seg.val * 2), byteAt j.dst (j.seg.val * 2 + 1)] := by
  cases j <;> rfl

private theorem k4Job_src_addrs (j : K4Job) :
    j.transfer.src = [byteAt j.srcRank (j.seg.val * 2), byteAt j.srcRank (j.seg.val * 2 + 1)] := by
  cases j <;> rfl

private theorem k4Job_written_flag (j : K4Job) : WrittenByK4 (signalAt j.dst j.seg) :=
  Or.inr (Or.inl ⟨j.dst, j.seg, k4Job_seg_ne_dst j, rfl⟩)

private theorem k4Job_written_byte (j : K4Job) (b : Fin 2) :
    WrittenByK4 (byteAt j.dst (j.seg.val * 2 + b.val)) :=
  Or.inl ⟨j.dst, j.seg, b, k4Job_seg_ne_dst j, rfl⟩

private theorem k4Job_emissions_len {numThreads : Nat} (j : K4Job) {ems : List Emission}
    (h : k4Emissions numThreads j.owner = some ems) : ems.length = j.ownerLen := by
  cases j with
  | nbi r => simp only [K4Job.owner, k4Emissions_nbi] at h; cases h; rfl
  | direct r => simp only [K4Job.owner, k4Emissions_direct] at h; cases h; rfl
  | relay r => simp only [K4Job.owner, k4Emissions_relay] at h; cases h; rfl

private theorem k4JobDelivered_append {j : K4Job} {h ext : History}
    (hd : K4JobDelivered j h) : K4JobDelivered j (h ++ ext) := by
  obtain ⟨idx, st, hj⟩ := hd
  have hlt : idx < h.length := (List.getElem?_eq_some_iff.mp hj).1
  exact ⟨idx, st, by rw [List.getElem?_append_left hlt]; exact hj⟩

private theorem getElem?_append_single {α : Type _} {xs : List α} {a x : α} {j : Nat}
    (hj : (xs ++ [a])[j]? = some x) :
    (j < xs.length ∧ xs[j]? = some x) ∨ (j = xs.length ∧ x = a) := by
  by_cases hlt : j < xs.length
  · rw [List.getElem?_append_left hlt] at hj; exact Or.inl ⟨hlt, hj⟩
  · have hle : xs.length ≤ j := Nat.le_of_not_lt hlt
    rw [List.getElem?_append_right hle] at hj
    cases hdiff : j - xs.length with
    | zero =>
      rw [hdiff] at hj; simp at hj; exact Or.inr ⟨by omega, hj.symm⟩
    | succ k =>
      rw [hdiff] at hj; simp at hj

private theorem history_getElem?_append_old {h : History} {occ x : Occurrence} {j : Nat}
    (hj : h[j]? = some x) : (h ++ [occ])[j]? = some x := by
  have hlt : j < h.length := (List.getElem?_eq_some_iff.mp hj).1
  rw [List.getElem?_append_left hlt]; exact hj

private theorem not_k4Delivered_append_other {j : K4Job} {h : History} {occ : Occurrence}
    (hnd : ¬ K4JobDelivered j h)
    (hocc : ∀ st, occ ≠ .delivered j.owner j.transfer st) :
    ¬ K4JobDelivered j (h ++ [occ]) := by
  rintro ⟨idx, st, hj⟩
  rcases getElem?_append_single hj with ⟨_, hold⟩ | ⟨_, hnew⟩
  · exact hnd ⟨idx, st, hold⟩
  · exact hocc st hnew.symm

private theorem stepCount_update_ne {s : Config Nat} {a b : Agent} {c : Option (Cursor Nat)} {L : Nat}
    (hne : b ≠ a) :
    stepCount { s with pc := Function.update s.pc a c } b L = stepCount s b L := by
  simp [stepCount, Function.update_of_ne hne]

private theorem countP_range_congr (n : Nat) (p q : Nat → Bool)
    (h : ∀ i < n, p i = q i) :
    (List.range n).countP p = (List.range n).countP q := by
  apply List.countP_congr
  intro i hi
  rw [h i (List.mem_range.mp hi)]

private theorem countP_range_eq_of_all (n : Nat) (p : Nat → Bool)
    (h : ∀ i < n, p i = Bool.true) :
    (List.range n).countP p = n := by
  have : (List.range n).countP p = (List.range n).length :=
    List.countP_eq_length.mpr (fun i hi => h i (List.mem_range.mp hi))
  simpa using this

private theorem countP_range_all_true_of_eq (n : Nat) (p : Nat → Bool)
    (h : (List.range n).countP p = n) :
    ∀ i < n, p i = Bool.true := by
  have hlen : (List.range n).countP p = (List.range n).length := by simpa using h
  intro i hi
  exact List.countP_eq_length.mp hlen i (List.mem_range.mpr hi)

private theorem countP_range_inc_one (n t0 : Nat) (p q : Nat → Bool)
    (ht0 : t0 < n) (hp0 : p t0 = Bool.false) (hq0 : q t0 = Bool.true)
    (hoth : ∀ i < n, i ≠ t0 → q i = p i) :
    (List.range n).countP q = (List.range n).countP p + 1 := by
  have go : ∀ l : List Nat, l.Nodup → t0 ∈ l → (∀ i ∈ l, i ≠ t0 → q i = p i) →
      l.countP q = l.countP p + 1 := by
    intro l hnd hmem hagree
    induction l with
    | nil => cases hmem
    | cons x xs ih =>
      rcases List.nodup_cons.mp hnd with ⟨hxNotIn, hndXs⟩
      rcases List.mem_cons.mp hmem with rfl | hmemXs
      · have hxs : xs.countP q = xs.countP p :=
          List.countP_congr (fun y hy => by rw [hagree y (List.mem_cons_of_mem _ hy) (fun e => hxNotIn (e ▸ hy))])
        simp [hp0, hq0, hxs]
      · have hxne : x ≠ t0 := fun e => hxNotIn (e ▸ hmemXs)
        have hxq : q x = p x := hagree x (List.mem_cons_self ..) hxne
        have ih' := ih hndXs hmemXs (fun y hy => hagree y (List.mem_cons_of_mem _ hy))
        simp [List.countP_cons, hxq, ih']
        cases p x <;> omega
  exact go (List.range n) List.nodup_range (List.mem_range.mpr ht0)
    (fun i hi hne => hoth i (List.mem_range.mp hi) hne)

private theorem k4RelayEmissions_distinct {r : Fin 4} {i j : Nat} {em : Emission}
    (hi : (k4RelayEmissions r)[i]? = some em) (hj : (k4RelayEmissions r)[j]? = some em) : i = j := by
  have hli : i < 4 := by have := (List.getElem?_eq_some_iff.mp hi).1; simpa [k4RelayEmissions] using this
  have hlj : j < 4 := by have := (List.getElem?_eq_some_iff.mp hj).1; simpa [k4RelayEmissions] using this
  have : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 := by omega
  have : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 := by omega
  rcases ‹i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3› with rfl | rfl | rfl | rfl <;>
    rcases ‹j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3› with rfl | rfl | rfl | rfl <;>
    simp [k4RelayEmissions, k4Poll, relayArrEvent, relayBarEvent] at hi hj <;>
    first | rfl | (rw [← hi] at hj; cases hj)

/-- Full inductive invariant for all reachable configurations of `k4Launch`. -/
private structure K4Inv (numThreads : Nat) (reach : ShmemReach) (w : CellWrites)
    (init : DistState) (s : Config Nat) : Prop where
  pcShape : ∀ a,
    match k4Emissions numThreads a with
    | none => s.pc a = none
    | some ems =>
        match s.pc a with
        | none => True
        | some (.ready n) => n ≤ ems.length
        | some (.waiting e tail cont) =>
            tail = [] ∧ ∃ n < ems.length, ∃ em, ems[n]? = some em ∧ e = em ∧ cont = fun _ => n + 1
  frame : ∀ p, ¬ WrittenByK4 p → s.mem.cell p = init.cell p
  pendingInfo : ∀ o ∈ s.pending,
    ∃ j : K4Job,
      o.owner = j.owner ∧
      o.transfer = j.transfer ∧
      o.start < s.history.length ∧
      s.history[o.start]? = some (.issued j.owner ⟨j.owner, .initiate j.transfer, .noValue⟩) ∧
      o.values = j.expectedValues init
  pendingNodup : s.pending.Pairwise (fun u v => u.transfer ≠ v.transfer)
  jobState : ∀ j : K4Job,
    (¬ j.sent s →
      ¬ K4JobDelivered j s.history ∧
      (∀ o ∈ s.pending, o.transfer ≠ j.transfer) ∧
      s.mem.cell (signalAt j.dst j.seg) = init.cell (signalAt j.dst j.seg) ∧
      s.trace.countP (fun x => decide (x.2 = .initiate j.transfer)) = 0 ∧
      s.trace.countP (fun x => decide (x.2 = .complete j.transfer)) = 0) ∧
    (j.sent s → ¬ K4JobDelivered j s.history →
      (∃ o ∈ s.pending, o.transfer = j.transfer) ∧
      s.mem.cell (signalAt j.dst j.seg) = init.cell (signalAt j.dst j.seg) ∧
      s.trace.countP (fun x => decide (x.2 = .initiate j.transfer)) = 1 ∧
      s.trace.countP (fun x => decide (x.2 = .complete j.transfer)) = 0) ∧
    (K4JobDelivered j s.history →
      j.sent s ∧
      (∀ o ∈ s.pending, o.transfer ≠ j.transfer) ∧
      s.mem.cell (signalAt j.dst j.seg) = .of .nat 11 ∧
      (∀ b : Fin 2, s.mem.cell (byteAt j.dst (j.seg.val * 2 + b.val)) =
        init.cell (byteAt j.seg (j.seg.val * 2 + b.val))) ∧
      s.trace.countP (fun x => decide (x.2 = .initiate j.transfer)) = 1 ∧
      s.trace.countP (fun x => decide (x.2 = .complete j.transfer)) = 1)
  entryWord : ∀ r : Fin 4,
    (s.mem.cell (perCta.entry (waitCtaId r))).readAs .nat =
      some (if 1 ≤ stepCount s (waitCta r) 2 then 1 else 0)
  exitWord : ∀ r : Fin 4,
    (s.mem.cell (perCta.exit (waitCtaId r))).readAs .nat = some (exitCount numThreads s r)
  phaseCount : ∀ r : Fin 4,
    Counter.value (k4Launch numThreads reach w).initialCount s.trace (relayPhase r) =
      if 2 ≤ stepCount s (relayCta r) 4 then 1 else 0
  histShape : ∀ (j : Nat) occ, s.history[j]? = some occ →
    (∃ a, occ = .segment a ∅ ∅ ∧ (k4Emissions numThreads a).isSome) ∨
    (∃ a ems idx em, k4Emissions numThreads a = some ems ∧ idx < ems.length ∧
      ems[idx]? = some em ∧ idx + 1 ≤ stepCount s a ems.length ∧ occ = .issued a em) ∨
    (∃ job : K4Job, ∃ st : Nat, st < j ∧
      s.history[st]? = some (.issued job.owner ⟨job.owner, .initiate job.transfer, .noValue⟩) ∧
      occ = .delivered job.owner job.transfer st)
  delivUnique : ∀ (i j : Nat) (job : K4Job) (s1 s2 : Nat),
    s.history[i]? = some (.delivered job.owner job.transfer s1) →
    s.history[j]? = some (.delivered job.owner job.transfer s2) →
    i = j ∧ s1 = s2
  relayIdxUnique : ∀ (i j : Nat) (r : Fin 4) (idx : Nat) (em : Emission),
    (k4RelayEmissions r)[idx]? = some em →
    s.history[i]? = some (.issued (relayCta r) em) →
    s.history[j]? = some (.issued (relayCta r) em) →
    i = j
  relayWaitAfterNbi : ∀ (j : Nat) (r : Fin 4),
    s.history[j]? = some (.issued (relayCta r) ⟨relayThread0 r, k4Poll r (otherNode r), .noValue⟩) →
    ∃ (i : Nat) (st : Nat), i < j ∧
      s.history[i]? = some (.delivered (nbiCta (otherNode r)) (k4NbiPut (otherNode r)) st)
  relayWaitRecorded : ∀ (r : Fin 4),
    1 ≤ stepCount s (relayCta r) 4 →
    ∃ (j : Nat), s.history[j]? = some (.issued (relayCta r) ⟨relayThread0 r, k4Poll r (otherNode r), .noValue⟩)
  relayArrAfterWait : ∀ (j : Nat) (r : Fin 4),
    s.history[j]? = some (.issued (relayCta r) ⟨relayCta r, relayArrEvent r, .noValue⟩) →
    ∃ (i : Nat), i < j ∧
      s.history[i]? = some (.issued (relayCta r) ⟨relayThread0 r, k4Poll r (otherNode r), .noValue⟩)
  relayArrRecorded : ∀ (r : Fin 4),
    2 ≤ stepCount s (relayCta r) 4 →
    ∃ (j : Nat), s.history[j]? = some (.issued (relayCta r) ⟨relayCta r, relayArrEvent r, .noValue⟩)
  relayBarAfterArr : ∀ (j : Nat) (r : Fin 4),
    s.history[j]? = some (.issued (relayCta r) ⟨relayCta r, relayBarEvent r, .noValue⟩) →
    ∃ (i : Nat), i < j ∧
      s.history[i]? = some (.issued (relayCta r) ⟨relayCta r, relayArrEvent r, .noValue⟩)
  relayBarRecorded : ∀ (r : Fin 4),
    3 ≤ stepCount s (relayCta r) 4 →
    ∃ (j : Nat), s.history[j]? = some (.issued (relayCta r) ⟨relayCta r, relayBarEvent r, .noValue⟩)
  relayInitAfterBar : ∀ (j : Nat) (r : Fin 4),
    s.history[j]? = some (.issued (relayCta r) ⟨relayCta r, .initiate (k4RelayPut r), .noValue⟩) →
    ∃ (i : Nat), i < j ∧
      s.history[i]? = some (.issued (relayCta r) ⟨relayCta r, relayBarEvent r, .noValue⟩)
  pollAfterDeliv : ∀ (j : Nat) (dst src : Fin 4), src ≠ dst →
    s.history[j]? = some (.issued (waitLane dst src.val) ⟨waitLane dst src.val, k4Poll dst src, .noValue⟩) →
    ∃ (i : Nat) (st : Nat), i < j ∧
      s.history[i]? = some (.delivered (jobOfPair dst src).owner (jobOfPair dst src).transfer st)
  pollRecorded : ∀ (dst src : Fin 4), src ≠ dst →
    2 ≤ stepCount s (waitLane dst src.val) 3 →
    ∃ (j : Nat), s.history[j]? = some (.issued (waitLane dst src.val) ⟨waitLane dst src.val, k4Poll dst src, .noValue⟩)
  lexitAfterPoll : ∀ (k : Nat) (dst src : Fin 4), src ≠ dst →
    s.history[k]? = some (.issued (waitLane dst src.val) ⟨waitLane dst src.val, threadExit perCta (waitCtaId dst), .noValue⟩) →
    ∃ (j : Nat), j < k ∧
      s.history[j]? = some (.issued (waitLane dst src.val) ⟨waitLane dst src.val, k4Poll dst src, .noValue⟩)
  lexitRecorded : ∀ (r : Fin 4) (t : Nat), t < numThreads →
    k4LaneLen r t ≤ stepCount s (waitLane r t) (k4LaneLen r t) →
    ∃ (k : Nat), s.history[k]? = some (.issued (waitLane r t) ⟨waitLane r t, threadExit perCta (waitCtaId r), .noValue⟩)
  cexitAfterLexit : ∀ (m : Nat) (r : Fin 4),
    s.history[m]? = some (.issued (waitCta r) ⟨waitCta r, ctaExit perCta (waitCtaId r) 1 numThreads, .noValue⟩) →
    ∀ t < numThreads,
      ∃ (k : Nat), k < m ∧
        s.history[k]? = some (.issued (waitLane r t) ⟨waitLane r t, threadExit perCta (waitCtaId r), .noValue⟩)
  cexitRecorded : ∀ (r : Fin 4),
    2 ≤ stepCount s (waitCta r) 2 →
    ∃ (m : Nat), s.history[m]? = some (.issued (waitCta r) ⟨waitCta r, ctaExit perCta (waitCtaId r) 1 numThreads, .noValue⟩)

private theorem k4_init_inv {numThreads : Nat} (hT : 4 ≤ numThreads)
    {reach : ShmemReach} {w : CellWrites} {init : DistState} (hinit : InitK4 init) :
    K4Inv numThreads reach w init ((k4Launch numThreads reach w).initial init) := by
  have hscRelay : ∀ r : Fin 4,
      stepCount ((k4Launch numThreads reach w).initial init) (relayCta r) 4 = 0 := fun r => by
    simp [stepCount, Launch.initial, k4Launch, k4Emissions_relay]
  have hscWait : ∀ r : Fin 4,
      stepCount ((k4Launch numThreads reach w).initial init) (waitCta r) 2 = 0 := fun r => by
    simp [stepCount, Launch.initial, k4Launch, k4Emissions_waitCta]
  refine ⟨?_, fun _ _ => rfl, by simp [Launch.initial], by simp [Launch.initial],
    ?_, ?_, ?_, ?_, by simp [Launch.initial], by simp [Launch.initial], by simp [Launch.initial],
    by simp [Launch.initial], ?_, by simp [Launch.initial], ?_, by simp [Launch.initial], ?_,
    by simp [Launch.initial], by simp [Launch.initial], ?_, by simp [Launch.initial], ?_,
    by simp [Launch.initial], ?_⟩
  · intro a
    cases he : k4Emissions numThreads a <;> simp [Launch.initial, k4Launch, he]
  · intro j
    have hscJ : stepCount ((k4Launch numThreads reach w).initial init) j.owner j.ownerLen = 0 := by
      cases j <;> simp [K4Job.owner, stepCount, Launch.initial, k4Launch,
        k4Emissions_nbi, k4Emissions_direct, k4Emissions_relay]
    have hnotSent : ¬ j.sent ((k4Launch numThreads reach w).initial init) := by
      unfold K4Job.sent; rw [hscJ]; cases j <;> simp [K4Job.sendStep]
    refine ⟨fun _ => ⟨by rintro ⟨idx, st, hj⟩; simp [Launch.initial] at hj,
      by simp [Launch.initial], rfl, by simp [Launch.initial, Machine.trace],
      by simp [Launch.initial, Machine.trace]⟩,
      fun hs => (hnotSent hs).elim,
      fun ⟨idx, st, hj⟩ => by simp [Launch.initial] at hj⟩
  · intro r; rw [hscWait r]; simpa [Launch.initial] using hinit.entries r
  · intro r
    have hcnt : exitCount numThreads ((k4Launch numThreads reach w).initial init) r = 0 := by
      unfold exitCount
      rw [List.countP_eq_zero]
      intro t ht
      have hlt : t < numThreads := List.mem_range.mp ht
      have hsc : stepCount ((k4Launch numThreads reach w).initial init) (waitLane r t) (k4LaneLen r t) = 0 := by
        simp [stepCount, Launch.initial, k4Launch, k4Emissions_waitLane numThreads r hlt]
      have hpos : 0 < k4LaneLen r t := by unfold k4LaneLen; split_ifs <;> omega
      simp [hsc]; omega
    rw [hcnt]; simpa [Launch.initial] using hinit.exits r
  · intro r; rw [hscRelay r]
    simp [Counter.value, Launch.initial, Machine.trace, Launch.initialCount, k4Launch, relayPhase]
  · intro r hge; rw [hscRelay r] at hge; omega
  · intro r hge; rw [hscRelay r] at hge; omega
  · intro r hge; rw [hscRelay r] at hge; omega
  · intro dst src _ hge
    have ht : src.val < numThreads := lt_of_lt_of_le src.isLt hT
    have hsc : stepCount ((k4Launch numThreads reach w).initial init) (waitLane dst src.val) 3 = 0 := by
      simp [stepCount, Launch.initial, k4Launch, k4Emissions_waitLane numThreads dst ht]
    omega
  · intro r t ht hge
    have hsc : stepCount ((k4Launch numThreads reach w).initial init) (waitLane r t) (k4LaneLen r t) = 0 := by
      simp [stepCount, Launch.initial, k4Launch, k4Emissions_waitLane numThreads r ht]
    have hpos : 0 < k4LaneLen r t := by unfold k4LaneLen; split_ifs <;> omega
    omega
  · intro r hge; rw [hscWait r] at hge; omega

/-! ### Invariant preservation under `segment`, `deliver`, and `fire` -/

private theorem step_segment_inv {numThreads : Nat} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {s : Config Nat} (inv : K4Inv numThreads reach w init s)
    {a : Agent} {pc : Nat} (atPC : s.pc a = some (.ready pc)) :
    let nextCursor := (((k4Launch numThreads reach w).program a).next pc s.mem).cursor
    K4Inv numThreads reach w init
      { s with
        history := s.history ++ [.segment a ∅ ∅]
        pc := Function.update s.pc a nextCursor } := by
  intro nextCursor
  let s' : Config Nat :=
    { s with
      history := s.history ++ [.segment a ∅ ∅]
      pc := Function.update s.pc a nextCursor }
  have haSome : ∃ ems, k4Emissions numThreads a = some ems := by
    have hsh := inv.pcShape a
    cases he : k4Emissions numThreads a with
    | none => rw [he] at hsh; rw [hsh] at atPC; cases atPC
    | some ems => exact ⟨ems, rfl⟩
  obtain ⟨ems, haEms⟩ := haSome
  have hle : pc ≤ ems.length := by have hsh := inv.pcShape a; rw [haEms, atPC] at hsh; exact hsh
  have hscEq : ∀ b L, (∀ emsB, k4Emissions numThreads b = some emsB → L = emsB.length) →
      stepCount s' b L = stepCount s b L := by
    intro b L hL
    by_cases hba : b = a
    · subst b
      have hLa : L = ems.length := hL ems haEms
      simp only [stepCount, s', Function.update_self, nextCursor, k4Launch, haEms, Option.bind_some]
      cases hget : ems[pc]? with
      | some em => simp [Next.cursor, atPC]
      | none =>
        have hge : ems.length ≤ pc := List.getElem?_eq_none_iff.mp hget
        have heq : pc = ems.length := by omega
        simp [Next.cursor, atPC, hLa, heq]
    · exact stepCount_update_ne hba
  have htr : s'.trace = s.trace := by simp [s', Machine.trace, Occurrence.event?]
  have hscJob : ∀ j : K4Job, stepCount s' j.owner j.ownerLen = stepCount s j.owner j.ownerLen := fun j =>
    hscEq _ j.ownerLen (fun _ hB => (k4Job_emissions_len j hB).symm)
  have hscRelay : ∀ r : Fin 4, stepCount s' (relayCta r) 4 = stepCount s (relayCta r) 4 := fun r =>
    hscEq _ 4 (fun _ hB => by rw [k4Emissions_relay] at hB; cases hB; rfl)
  have hscWait : ∀ r : Fin 4, stepCount s' (waitCta r) 2 = stepCount s (waitCta r) 2 := fun r =>
    hscEq _ 2 (fun _ hB => by rw [k4Emissions_waitCta] at hB; cases hB; rfl)
  have hscLane : ∀ (r : Fin 4) (t : Nat), t < numThreads →
      stepCount s' (waitLane r t) (k4LaneLen r t) = stepCount s (waitLane r t) (k4LaneLen r t) :=
    fun r t ht => hscEq _ (k4LaneLen r t) (fun _ hB => by
      rw [k4Emissions_waitLane numThreads r ht] at hB; cases hB; exact (k4LaneEmissions_length r t).symm)
  have hscPeer : ∀ (dst src : Fin 4), src ≠ dst →
      stepCount s' (waitLane dst src.val) 3 = stepCount s (waitLane dst src.val) 3 := by
    intro dst src ne
    exact hscEq _ 3 (fun _ hB => by
      by_cases ht : src.val < numThreads
      · rw [k4Emissions_waitLane numThreads dst ht] at hB; cases hB
        have hne : src.val ≠ dst.val := fun e => ne (Fin.ext e)
        rw [k4LaneEmissions_length]; simp [k4LaneLen, src.isLt, hne]
      · simp [k4Emissions, waitLane, Waiting.laneActor, Waiting.cta, dst.isLt, ht] at hB)
  have hexit : ∀ r : Fin 4, exitCount numThreads s' r = exitCount numThreads s r := fun r =>
    countP_range_congr numThreads _ _ (fun t ht => by rw [hscLane r t ht])
  change K4Inv numThreads reach w init s'
  refine ⟨?_, inv.frame, ?_, inv.pendingNodup, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
    ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro b
    by_cases hba : b = a
    · subst b; rw [haEms]; simp only [s', Function.update_self]
      change match nextCursor with
        | none => True
        | some (.ready n) => n ≤ ems.length
        | some (.waiting e tail cont) =>
            tail = [] ∧ ∃ n < ems.length, ∃ em, ems[n]? = some em ∧ e = em ∧ cont = fun _ => n + 1
      simp only [nextCursor, k4Launch, haEms, Option.bind_some]
      cases hget : ems[pc]? with
      | none => simp [Next.cursor]
      | some em =>
        have hlt : pc < ems.length := (List.getElem?_eq_some_iff.mp hget).1
        dsimp only [Next.cursor]
        exact ⟨rfl, pc, hlt, em, hget, rfl, rfl⟩
    · simpa [s', Function.update_of_ne hba] using inv.pcShape b
  · intro o ho
    obtain ⟨j, h1, h2, h3, h4, h5⟩ := inv.pendingInfo o ho
    exact ⟨j, h1, h2, by simp [s']; omega, history_getElem?_append_old h4, h5⟩
  · intro j
    obtain ⟨h0, h1, h2⟩ := inv.jobState j
    have hsentIff : j.sent s' ↔ j.sent s := by simp [K4Job.sent, hscJob j]
    have hnd : ¬ K4JobDelivered j s.history → ¬ K4JobDelivered j s'.history :=
      fun h => not_k4Delivered_append_other h (fun _ hc => by cases hc)
    have hdIff : K4JobDelivered j s'.history ↔ K4JobDelivered j s.history :=
      ⟨fun h => by by_contra hno; exact hnd hno h, k4JobDelivered_append⟩
    rw [htr]
    exact ⟨fun hns => let ⟨a1, a2, a3, a4, a5⟩ := h0 (fun hs => hns (hsentIff.mpr hs))
        ⟨hnd a1, a2, a3, a4, a5⟩,
      fun hs hd => h1 (hsentIff.mp hs) (fun h => hd (hdIff.mpr h)),
      fun hd => let ⟨a1, a2, a3, a4, a5, a6⟩ := h2 (hdIff.mp hd)
        ⟨hsentIff.mpr a1, a2, a3, a4, a5, a6⟩⟩
  · intro r; rw [hscWait r]; exact inv.entryWord r
  · intro r; rw [hexit r]; exact inv.exitWord r
  · intro r; rw [htr, hscRelay r]; exact inv.phaseCount r
  · intro j occ hj
    rcases getElem?_append_single hj with ⟨_, hold⟩ | ⟨_, rfl⟩
    · rcases inv.histShape j occ hold with hseg | ⟨b, emsB, idx, em, hB, hlt, hget, hstep, rfl⟩ | ⟨job, st, hlt, hst, rfl⟩
      · exact Or.inl hseg
      · exact Or.inr (Or.inl ⟨b, emsB, idx, em, hB, hlt, hget,
          by rw [hscEq b emsB.length (fun ems' h' => by rw [hB] at h'; cases h'; rfl)]; exact hstep, rfl⟩)
      · exact Or.inr (Or.inr ⟨job, st, hlt, history_getElem?_append_old hst, rfl⟩)
    · exact Or.inl ⟨a, rfl, by simp [haEms]⟩
  · intro i j job s1 s2 hi hj
    rcases getElem?_append_single hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
    · rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
      · exact inv.delivUnique i j job s1 s2 hi' hj'
      · cases hbad
    · cases hbad
  · intro i j r idx em hget hi hj
    rcases getElem?_append_single hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
    · rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
      · exact inv.relayIdxUnique i j r idx em hget hi' hj'
      · cases hbad
    · cases hbad
  · intro j r hj
    rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
    · obtain ⟨i, st, hlt, hi⟩ := inv.relayWaitAfterNbi j r hj'
      exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
    · cases hbad
  · intro r hge; rw [hscRelay r] at hge
    obtain ⟨j, hj⟩ := inv.relayWaitRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
  · intro j r hj
    rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
    · obtain ⟨i, hlt, hi⟩ := inv.relayArrAfterWait j r hj'
      exact ⟨i, hlt, history_getElem?_append_old hi⟩
    · cases hbad
  · intro r hge; rw [hscRelay r] at hge
    obtain ⟨j, hj⟩ := inv.relayArrRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
  · intro j r hj
    rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
    · obtain ⟨i, hlt, hi⟩ := inv.relayBarAfterArr j r hj'
      exact ⟨i, hlt, history_getElem?_append_old hi⟩
    · cases hbad
  · intro r hge; rw [hscRelay r] at hge
    obtain ⟨j, hj⟩ := inv.relayBarRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
  · intro j r hj
    rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
    · obtain ⟨i, hlt, hi⟩ := inv.relayInitAfterBar j r hj'
      exact ⟨i, hlt, history_getElem?_append_old hi⟩
    · cases hbad
  · intro j dst src ne hj
    rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
    · obtain ⟨i, st, hlt, hi⟩ := inv.pollAfterDeliv j dst src ne hj'
      exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
    · cases hbad
  · intro dst src ne hge; rw [hscPeer dst src ne] at hge
    obtain ⟨j, hj⟩ := inv.pollRecorded dst src ne hge; exact ⟨j, history_getElem?_append_old hj⟩
  · intro k dst src ne hk
    rcases getElem?_append_single hk with ⟨_, hk'⟩ | ⟨_, hbad⟩
    · obtain ⟨j, hlt, hj⟩ := inv.lexitAfterPoll k dst src ne hk'
      exact ⟨j, hlt, history_getElem?_append_old hj⟩
    · cases hbad
  · intro r t ht hge; rw [hscLane r t ht] at hge
    obtain ⟨k, hk⟩ := inv.lexitRecorded r t ht hge; exact ⟨k, history_getElem?_append_old hk⟩
  · intro m r hm
    rcases getElem?_append_single hm with ⟨_, hm'⟩ | ⟨_, hbad⟩
    · intro t ht
      obtain ⟨k, hlt, hk⟩ := inv.cexitAfterLexit m r hm' t ht
      exact ⟨k, hlt, history_getElem?_append_old hk⟩
    · cases hbad
  · intro r hge; rw [hscWait r] at hge
    obtain ⟨m, hm⟩ := inv.cexitRecorded r hge; exact ⟨m, history_getElem?_append_old hm⟩

private theorem step_deliver_inv {numThreads : Nat} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {s : Config Nat} (inv : K4Inv numThreads reach w init s)
    {pre post : List Outstanding} {o : Outstanding} {b : Bump} {old : Nat}
    (queue : s.pending = pre ++ o :: post)
    (bound : o.transfer.completion = some b) :
    K4Inv numThreads reach w init
      { s with
        mem := deliverMemory w s.toMachine o b old
        pending := pre ++ post
        history := s.history ++ [.delivered o.owner o.transfer o.start] } := by
  have hoMem : o ∈ s.pending := by rw [queue]; simp
  obtain ⟨j0, hown, htr, hstLt, hstAt, hvals⟩ := inv.pendingInfo o hoMem
  have hb : b = ⟨.word (signalAt j0.dst j0.seg), .set, 11, .shmem .release⟩ := by
    rw [htr, k4Job_completion] at bound; exact (Option.some.inj bound).symm
  subst hb
  let s' : Config Nat :=
    { s with
      mem := deliverMemory w s.toMachine o ⟨.word (signalAt j0.dst j0.seg), .set, 11, .shmem .release⟩ old
      pending := pre ++ post
      history := s.history ++ [.delivered o.owner o.transfer o.start] }
  have hcell : ∀ p, s'.mem.cell p =
      if p = signalAt j0.dst j0.seg then .of .nat 11
      else if p = byteAt j0.dst (j0.seg.val * 2 + 1) then init.cell (byteAt j0.seg (j0.seg.val * 2 + 1))
      else if p = byteAt j0.dst (j0.seg.val * 2) then init.cell (byteAt j0.seg (j0.seg.val * 2))
      else s.mem.cell p := by
    intro p
    have hmem : s'.mem =
        w.put (w.put (w.put s.mem (byteAt j0.dst (j0.seg.val * 2)) (init.cell (byteAt j0.seg (j0.seg.val * 2))))
          (byteAt j0.dst (j0.seg.val * 2 + 1)) (init.cell (byteAt j0.seg (j0.seg.val * 2 + 1))))
          (signalAt j0.dst j0.seg) (.of .nat 11) := by
      cases j0 with
      | nbi r =>
        have hf0 : s.mem.cell (byteAt r (r.val * 2)) = init.cell (byteAt r (r.val * 2)) :=
          inv.frame _ (by simpa using own_byte_not_written r 0)
        have hf1 : s.mem.cell (byteAt r (r.val * 2 + 1)) = init.cell (byteAt r (r.val * 2 + 1)) :=
          inv.frame _ (own_byte_not_written r 1)
        simp [s', deliverMemory, htr, hvals, K4Job.expectedValues, K4Job.isNbi,
          K4Job.transfer, K4Job.dst, K4Job.seg, k4NbiPut, bumpMem, SignalOp.apply, hf0, hf1]
      | direct r =>
        simp [s', deliverMemory, htr, hvals, K4Job.expectedValues, K4Job.isNbi,
          K4Job.transfer, K4Job.dst, K4Job.seg, k4DirectPut, bumpMem, SignalOp.apply]
      | relay r =>
        simp [s', deliverMemory, htr, hvals, K4Job.expectedValues, K4Job.isNbi,
          K4Job.transfer, K4Job.dst, K4Job.seg, k4RelayPut, bumpMem, SignalOp.apply]
    rw [hmem]
    split_ifs with h1 h2 h3
    · subst p; exact w.read_same _ _ _
    · subst p; rw [w.read_other _ _ _ _ h1, w.read_same]
    · subst p; rw [w.read_other _ _ _ _ h1, w.read_other _ _ _ _ h2, w.read_same]
    · rw [w.read_other _ _ _ _ h1, w.read_other _ _ _ _ h2, w.read_other _ _ _ _ h3]
  have hkept : ∀ u ∈ pre ++ post, u ∈ s.pending := fun u hu => by rw [queue]; simp at hu ⊢; tauto
  have hnodup' : (pre ++ post).Pairwise (fun u v => u.transfer ≠ v.transfer) ∧
      ∀ u ∈ pre ++ post, u.transfer ≠ o.transfer := by
    have hp := inv.pendingNodup
    rw [queue, List.pairwise_append] at hp
    rcases hp with ⟨hpre, hcons, hcross⟩
    rcases List.pairwise_cons.mp hcons with ⟨hoPost, hpost⟩
    refine ⟨List.pairwise_append.mpr ⟨hpre, hpost, fun u hu v hv => hcross u hu v (List.mem_cons_of_mem _ hv)⟩, ?_⟩
    intro u hu
    rcases List.mem_append.mp hu with h1 | h2
    · exact hcross u h1 o (List.mem_cons_self ..)
    · exact Ne.symm (hoPost u h2)
  have hnotDelBefore : ¬ K4JobDelivered j0 s.history := fun hd =>
    (inv.jobState j0).2.2 hd |>.2.1 o hoMem htr
  have hsentBefore : j0.sent s := by
    by_contra hns; exact (inv.jobState j0).1 hns |>.2.1 o hoMem htr
  have htrace : s'.trace = s.trace ++ [(j0.owner, .complete j0.transfer)] := by
    simp [s', Machine.trace, hown, htr, Occurrence.event?]
  change K4Inv numThreads reach w init s'
  refine ⟨inv.pcShape, ?_, ?_, hnodup'.1, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
    ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro p hnw
    rw [hcell p]
    have h1 : p ≠ signalAt j0.dst j0.seg := fun e => hnw (e ▸ k4Job_written_flag j0)
    have h2 : p ≠ byteAt j0.dst (j0.seg.val * 2 + 1) := fun e => hnw (e ▸ k4Job_written_byte j0 1)
    have h3 : p ≠ byteAt j0.dst (j0.seg.val * 2) := fun e => hnw (e ▸ k4Job_written_byte j0 0)
    simp only [h1, h2, h3, ↓reduceIte]
    exact inv.frame p hnw
  · intro u hu
    obtain ⟨j, a1, a2, a3, a4, a5⟩ := inv.pendingInfo u (hkept u hu)
    exact ⟨j, a1, a2, by simp [s']; omega, history_getElem?_append_old a4, a5⟩
  · intro j
    obtain ⟨h0, h1, h2⟩ := inv.jobState j
    by_cases hsame : j = j0
    · subst j
      have hdelNow : K4JobDelivered j0 s'.history :=
        ⟨s.history.length, o.start, by simp [s', hown, htr]⟩
      obtain ⟨_, _, hinitCnt, hcompCnt⟩ := h1 hsentBefore hnotDelBefore
      refine ⟨fun hns => (hns hsentBefore).elim, fun _ hnd => (hnd hdelNow).elim, fun _ => ?_⟩
      refine ⟨hsentBefore, fun u hu => htr ▸ hnodup'.2 u hu, ?_, ?_, ?_, ?_⟩
      · rw [hcell]; simp
      · intro b
        fin_cases b
        · rw [hcell]
          simp [byte_ne_flag, show byteAt j0.dst (j0.seg.val * 2) ≠ byteAt j0.dst (j0.seg.val * 2 + 1) by simp [byteAt]]
        · rw [hcell]; simp [byte_ne_flag]
      · rw [htrace, List.countP_append]; simpa using hinitCnt
      · rw [htrace, List.countP_append]; simpa using hcompCnt
    · have hneTr : j0.transfer ≠ j.transfer := fun e => hsame (k4Job_transfer_inj e).symm
      have hneFlag : signalAt j.dst j.seg ≠ signalAt j0.dst j0.seg := fun e => by
        obtain ⟨hd, hs⟩ := flag_pair_ne _ _ _ _ e
        exact hsame (k4Job_dst_seg_inj hd hs)
      have hflagSame : s'.mem.cell (signalAt j.dst j.seg) = s.mem.cell (signalAt j.dst j.seg) := by
        rw [hcell]; simp [hneFlag, (byte_ne_flag _ _ _ _).symm]
      have hbyteSame : ∀ b : Fin 2, s'.mem.cell (byteAt j.dst (j.seg.val * 2 + b.val)) =
          s.mem.cell (byteAt j.dst (j.seg.val * 2 + b.val)) := by
        intro b; rw [hcell]
        have hf : byteAt j.dst (j.seg.val * 2 + b.val) ≠ signalAt j0.dst j0.seg := byte_ne_flag _ _ _ _
        have hb1 : byteAt j.dst (j.seg.val * 2 + b.val) ≠ byteAt j0.dst (j0.seg.val * 2 + 1) := fun e => by
          obtain ⟨hd, hs, _⟩ := byte_pair_ne j.seg j.dst j0.seg j0.dst b 1 e
          exact hsame (k4Job_dst_seg_inj hd hs)
        have hb0 : byteAt j.dst (j.seg.val * 2 + b.val) ≠ byteAt j0.dst (j0.seg.val * 2) := fun e => by
          obtain ⟨hd, hs, _⟩ := byte_pair_ne j.seg j.dst j0.seg j0.dst b 0 (by simpa using e)
          exact hsame (k4Job_dst_seg_inj hd hs)
        simp [hf, hb1, hb0]
      have hdelIff : K4JobDelivered j s'.history ↔ K4JobDelivered j s.history := by
        constructor
        · rintro ⟨idx, st, hj⟩
          rcases getElem?_append_single hj with ⟨_, hold⟩ | ⟨_, heq⟩
          · exact ⟨idx, st, hold⟩
          · rw [htr] at heq; injection heq with _ htrEq; exact (hneTr htrEq.symm).elim
        · exact k4JobDelivered_append
      have hinitEq : s'.trace.countP (fun x => decide (x.2 = .initiate j.transfer)) =
          s.trace.countP (fun x => decide (x.2 = .initiate j.transfer)) := by
        rw [htrace, List.countP_append]; simp
      have hcompEq : s'.trace.countP (fun x => decide (x.2 = .complete j.transfer)) =
          s.trace.countP (fun x => decide (x.2 = .complete j.transfer)) := by
        rw [htrace, List.countP_append]; simp [hneTr]
      refine ⟨?_, ?_, ?_⟩
      · intro hns
        obtain ⟨a1, a2, a3, a4, a5⟩ := h0 hns
        exact ⟨fun h => a1 (hdelIff.mp h), fun u hu => a2 u (hkept u hu),
          hflagSame.trans a3, hinitEq.trans a4, hcompEq.trans a5⟩
      · intro hs hnd
        obtain ⟨⟨u, hu, huTr⟩, a2, a3, a4⟩ := h1 hs (fun h => hnd (hdelIff.mpr h))
        have hu' : u ∈ pre ++ post := by
          rw [queue] at hu; simp only [List.mem_append, List.mem_cons] at hu ⊢
          rcases hu with h1 | rfl | h2
          · exact Or.inl h1
          · exact (hneTr (htr.symm.trans huTr)).elim
          · exact Or.inr h2
        exact ⟨⟨u, hu', huTr⟩, hflagSame.trans a2, hinitEq.trans a3, hcompEq.trans a4⟩
      · intro hd
        obtain ⟨a1, a2, a3, a4, a5, a6⟩ := h2 (hdelIff.mp hd)
        exact ⟨a1, fun u hu => a2 u (hkept u hu), hflagSame.trans a3,
          fun b => (hbyteSame b).trans (a4 b), hinitEq.trans a5, hcompEq.trans a6⟩
  · intro r
    rw [hcell]; simp [flag_ne_entry _ _ _ |>.symm, byte_ne_entry _ _ _ |>.symm]
    exact inv.entryWord r
  · intro r
    rw [hcell]; simp [flag_ne_exit _ _ _ |>.symm, byte_ne_exit _ _ _ |>.symm]
    exact inv.exitWord r
  · intro r
    rw [htrace, Counter.value, List.foldl_append]
    change (match (Event.complete j0.transfer).bump? with
      | some bp => if bp.counter = relayPhase r then bp.op.apply (Counter.value _ s.trace _) bp.amount
                   else Counter.value _ s.trace _
      | none => Counter.value _ s.trace _) = _
    simp [Event.bump?, k4Job_completion, relayPhase]
    exact inv.phaseCount r
  · intro idx occ hj
    rcases getElem?_append_single hj with ⟨_, hold⟩ | ⟨rfl, rfl⟩
    · rcases inv.histShape idx occ hold with hseg | his | ⟨job, st, hlt, hst, rfl⟩
      · exact Or.inl hseg
      · exact Or.inr (Or.inl his)
      · exact Or.inr (Or.inr ⟨job, st, hlt, history_getElem?_append_old hst, rfl⟩)
    · exact Or.inr (Or.inr ⟨j0, o.start, hstLt, history_getElem?_append_old hstAt, by rw [hown, htr]⟩)
  · intro i j job s1 s2 hi hj
    rcases getElem?_append_single hi with ⟨hlti, hi'⟩ | ⟨rfl, hnewi⟩
    · rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨rfl, hnewj⟩
      · exact inv.delivUnique i j job s1 s2 hi' hj'
      · rw [htr] at hnewj; injection hnewj with _ htrEq _
        have heq := k4Job_transfer_inj htrEq; subst heq
        exact (hnotDelBefore ⟨i, s1, hi'⟩).elim
    · rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨rfl, hnewj⟩
      · rw [htr] at hnewi; injection hnewi with _ htrEq _
        have heq := k4Job_transfer_inj htrEq; subst heq
        exact (hnotDelBefore ⟨j, s2, hj'⟩).elim
      · injection hnewi with _ _ hs1; injection hnewj with _ _ hs2
        exact ⟨rfl, hs1.trans hs2.symm⟩
  · intro i j r idx em hget hi hj
    rcases getElem?_append_single hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
    · rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
      · exact inv.relayIdxUnique i j r idx em hget hi' hj'
      · cases hbad
    · cases hbad
  · intro j r hj
    rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
    · obtain ⟨i, st, hlt, hi⟩ := inv.relayWaitAfterNbi j r hj'
      exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
    · cases hbad
  · intro r hge; obtain ⟨j, hj⟩ := inv.relayWaitRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
  · intro j r hj
    rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
    · obtain ⟨i, hlt, hi⟩ := inv.relayArrAfterWait j r hj'
      exact ⟨i, hlt, history_getElem?_append_old hi⟩
    · cases hbad
  · intro r hge; obtain ⟨j, hj⟩ := inv.relayArrRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
  · intro j r hj
    rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
    · obtain ⟨i, hlt, hi⟩ := inv.relayBarAfterArr j r hj'
      exact ⟨i, hlt, history_getElem?_append_old hi⟩
    · cases hbad
  · intro r hge; obtain ⟨j, hj⟩ := inv.relayBarRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
  · intro j r hj
    rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
    · obtain ⟨i, hlt, hi⟩ := inv.relayInitAfterBar j r hj'
      exact ⟨i, hlt, history_getElem?_append_old hi⟩
    · cases hbad
  · intro j dst src ne hj
    rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
    · obtain ⟨i, st, hlt, hi⟩ := inv.pollAfterDeliv j dst src ne hj'
      exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
    · cases hbad
  · intro dst src ne hge; obtain ⟨j, hj⟩ := inv.pollRecorded dst src ne hge; exact ⟨j, history_getElem?_append_old hj⟩
  · intro k dst src ne hk
    rcases getElem?_append_single hk with ⟨_, hk'⟩ | ⟨_, hbad⟩
    · obtain ⟨j, hlt, hj⟩ := inv.lexitAfterPoll k dst src ne hk'
      exact ⟨j, hlt, history_getElem?_append_old hj⟩
    · cases hbad
  · intro r t ht hge; obtain ⟨k, hk⟩ := inv.lexitRecorded r t ht hge; exact ⟨k, history_getElem?_append_old hk⟩
  · intro m r hm
    rcases getElem?_append_single hm with ⟨_, hm'⟩ | ⟨_, hbad⟩
    · intro t ht
      obtain ⟨k, hlt, hk⟩ := inv.cexitAfterLexit m r hm' t ht
      exact ⟨k, hlt, history_getElem?_append_old hk⟩
    · cases hbad
  · intro r hge; obtain ⟨m, hm⟩ := inv.cexitRecorded r hge; exact ⟨m, history_getElem?_append_old hm⟩

/-- Reusable helper for `jobState` preservation when firing any non-transfer emission. -/
private theorem k4_jobState_noTransfer {numThreads : Nat} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {s u' : Config Nat} (inv : K4Inv numThreads reach w init s)
    (hp : u'.pending = s.pending)
    (hh : ∃ a em, u'.history = s.history ++ [.issued a em] ∧
      (∀ tr, em.event ≠ .initiate tr) ∧ (∀ tr, em.event ≠ .complete tr))
    (hfl : ∀ j : K4Job, u'.mem.cell (signalAt j.dst j.seg) = s.mem.cell (signalAt j.dst j.seg))
    (hby : ∀ (j : K4Job) (b : Fin 2), u'.mem.cell (byteAt j.dst (j.seg.val * 2 + b.val)) =
      s.mem.cell (byteAt j.dst (j.seg.val * 2 + b.val)))
    (hsent : ∀ j : K4Job, j.sent u' ↔ j.sent s) :
    ∀ j : K4Job,
      (¬ j.sent u' →
        ¬ K4JobDelivered j u'.history ∧
        (∀ o ∈ u'.pending, o.transfer ≠ j.transfer) ∧
        u'.mem.cell (signalAt j.dst j.seg) = init.cell (signalAt j.dst j.seg) ∧
        u'.trace.countP (fun x => decide (x.2 = .initiate j.transfer)) = 0 ∧
        u'.trace.countP (fun x => decide (x.2 = .complete j.transfer)) = 0) ∧
      (j.sent u' → ¬ K4JobDelivered j u'.history →
        (∃ o ∈ u'.pending, o.transfer = j.transfer) ∧
        u'.mem.cell (signalAt j.dst j.seg) = init.cell (signalAt j.dst j.seg) ∧
        u'.trace.countP (fun x => decide (x.2 = .initiate j.transfer)) = 1 ∧
        u'.trace.countP (fun x => decide (x.2 = .complete j.transfer)) = 0) ∧
      (K4JobDelivered j u'.history →
        j.sent u' ∧
        (∀ o ∈ u'.pending, o.transfer ≠ j.transfer) ∧
        u'.mem.cell (signalAt j.dst j.seg) = .of .nat 11 ∧
        (∀ b : Fin 2, u'.mem.cell (byteAt j.dst (j.seg.val * 2 + b.val)) =
          init.cell (byteAt j.seg (j.seg.val * 2 + b.val))) ∧
        u'.trace.countP (fun x => decide (x.2 = .initiate j.transfer)) = 1 ∧
        u'.trace.countP (fun x => decide (x.2 = .complete j.transfer)) = 1) := by
  obtain ⟨a, em, hhist, hni, hnc⟩ := hh
  have htr : u'.trace = s.trace ++ [(em.actor, em.event)] := by
    simp [Machine.trace, hhist, Occurrence.event?]
  intro j
  obtain ⟨h0, h1, h2⟩ := inv.jobState j
  have hnd : ¬ K4JobDelivered j s.history → ¬ K4JobDelivered j u'.history := fun h => by
    rw [hhist]; exact not_k4Delivered_append_other h (fun _ hc => by cases hc)
  have hdIff : K4JobDelivered j u'.history ↔ K4JobDelivered j s.history :=
    ⟨fun h => by by_contra hno; exact hnd hno h, fun h => by rw [hhist]; exact k4JobDelivered_append h⟩
  have hiEq : u'.trace.countP (fun x => decide (x.2 = .initiate j.transfer)) =
      s.trace.countP (fun x => decide (x.2 = .initiate j.transfer)) := by
    rw [htr, List.countP_append]; simp [hni j.transfer]
  have hcEq : u'.trace.countP (fun x => decide (x.2 = .complete j.transfer)) =
      s.trace.countP (fun x => decide (x.2 = .complete j.transfer)) := by
    rw [htr, List.countP_append]; simp [hnc j.transfer]
  refine ⟨?_, ?_, ?_⟩
  · intro hns
    obtain ⟨a1, a2, a3, a4, a5⟩ := h0 (fun hs => hns ((hsent j).mpr hs))
    exact ⟨hnd a1, by rw [hp]; exact a2, (hfl j).trans a3, hiEq.trans a4, hcEq.trans a5⟩
  · intro hs hnd'
    obtain ⟨a1, a2, a3, a4⟩ := h1 ((hsent j).mp hs) (fun hd => hnd' (hdIff.mpr hd))
    exact ⟨by rw [hp]; exact a1, (hfl j).trans a2, hiEq.trans a3, hcEq.trans a4⟩
  · intro hd
    obtain ⟨a1, a2, a3, a4, a5, a6⟩ := h2 (hdIff.mp hd)
    exact ⟨(hsent j).mpr a1, by rw [hp]; exact a2, (hfl j).trans a3,
      fun b => (hby j b).trans (a4 b), hiEq.trans a5, hcEq.trans a6⟩

/-- Reusable helper for `jobState` preservation when initiating transfer `j0`. -/
private theorem k4_jobState_initiate {numThreads : Nat} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {s u' : Config Nat} (inv : K4Inv numThreads reach w init s)
    (j0 : K4Job) (oNew : Outstanding)
    (hoNewTr : oNew.transfer = j0.transfer)
    (hmem : u'.mem = s.mem)
    (hp : u'.pending = oNew :: s.pending)
    (hh : u'.history = s.history ++ [.issued j0.owner ⟨j0.owner, .initiate j0.transfer, .noValue⟩])
    (hnotSent0 : ¬ j0.sent s)
    (hsent0 : j0.sent u')
    (hsentOth : ∀ j : K4Job, j ≠ j0 → (j.sent u' ↔ j.sent s)) :
    ∀ j : K4Job,
      (¬ j.sent u' →
        ¬ K4JobDelivered j u'.history ∧
        (∀ o ∈ u'.pending, o.transfer ≠ j.transfer) ∧
        u'.mem.cell (signalAt j.dst j.seg) = init.cell (signalAt j.dst j.seg) ∧
        u'.trace.countP (fun x => decide (x.2 = .initiate j.transfer)) = 0 ∧
        u'.trace.countP (fun x => decide (x.2 = .complete j.transfer)) = 0) ∧
      (j.sent u' → ¬ K4JobDelivered j u'.history →
        (∃ o ∈ u'.pending, o.transfer = j.transfer) ∧
        u'.mem.cell (signalAt j.dst j.seg) = init.cell (signalAt j.dst j.seg) ∧
        u'.trace.countP (fun x => decide (x.2 = .initiate j.transfer)) = 1 ∧
        u'.trace.countP (fun x => decide (x.2 = .complete j.transfer)) = 0) ∧
      (K4JobDelivered j u'.history →
        j.sent u' ∧
        (∀ o ∈ u'.pending, o.transfer ≠ j.transfer) ∧
        u'.mem.cell (signalAt j.dst j.seg) = .of .nat 11 ∧
        (∀ b : Fin 2, u'.mem.cell (byteAt j.dst (j.seg.val * 2 + b.val)) =
          init.cell (byteAt j.seg (j.seg.val * 2 + b.val))) ∧
        u'.trace.countP (fun x => decide (x.2 = .initiate j.transfer)) = 1 ∧
        u'.trace.countP (fun x => decide (x.2 = .complete j.transfer)) = 1) := by
  have htr : u'.trace = s.trace ++ [(j0.owner, .initiate j0.transfer)] := by
    simp [Machine.trace, hh, Occurrence.event?]
  intro j
  obtain ⟨h0, h1, h2⟩ := inv.jobState j
  have hnd : ¬ K4JobDelivered j s.history → ¬ K4JobDelivered j u'.history := fun h => by
    rw [hh]; exact not_k4Delivered_append_other h (fun _ hc => by cases hc)
  have hdIff : K4JobDelivered j u'.history ↔ K4JobDelivered j s.history :=
    ⟨fun h => by by_contra hno; exact hnd hno h, fun h => by rw [hh]; exact k4JobDelivered_append h⟩
  by_cases hsame : j = j0
  · subst j
    obtain ⟨hnd0, _, hfl0, hi0, hc0⟩ := h0 hnotSent0
    have hnd0' : ¬ K4JobDelivered j0 u'.history := hnd hnd0
    refine ⟨fun hns => (hns hsent0).elim, fun _ _ => ?_, fun hd => (hnd0' hd).elim⟩
    refine ⟨⟨oNew, by rw [hp]; simp, hoNewTr⟩, by rw [hmem]; exact hfl0, ?_, ?_⟩
    · rw [htr, List.countP_append]; simpa using hi0
    · rw [htr, List.countP_append]; simpa using hc0
  · have hneTr : j0.transfer ≠ j.transfer := fun e => hsame (k4Job_transfer_inj e).symm
    have hiEq : u'.trace.countP (fun x => decide (x.2 = .initiate j.transfer)) =
        s.trace.countP (fun x => decide (x.2 = .initiate j.transfer)) := by
      rw [htr, List.countP_append]; simp [hneTr]
    have hcEq : u'.trace.countP (fun x => decide (x.2 = .complete j.transfer)) =
        s.trace.countP (fun x => decide (x.2 = .complete j.transfer)) := by
      rw [htr, List.countP_append]; simp
    have hneNew : oNew.transfer ≠ j.transfer := hoNewTr.symm ▸ hneTr
    refine ⟨?_, ?_, ?_⟩
    · intro hns
      obtain ⟨a1, a2, a3, a4, a5⟩ := h0 (fun hs => hns ((hsentOth j hsame).mpr hs))
      refine ⟨hnd a1, fun o ho => ?_, by rw [hmem]; exact a3, hiEq.trans a4, hcEq.trans a5⟩
      rw [hp] at ho; rcases List.mem_cons.mp ho with rfl | old
      · exact hneNew
      · exact a2 o old
    · intro hs hnd'
      obtain ⟨⟨o, ho, hoTr⟩, a2, a3, a4⟩ := h1 ((hsentOth j hsame).mp hs) (fun hd => hnd' (hdIff.mpr hd))
      exact ⟨⟨o, by rw [hp]; exact List.mem_cons_of_mem _ ho, hoTr⟩,
        by rw [hmem]; exact a2, hiEq.trans a3, hcEq.trans a4⟩
    · intro hd
      obtain ⟨a1, a2, a3, a4, a5, a6⟩ := h2 (hdIff.mp hd)
      refine ⟨(hsentOth j hsame).mpr a1, fun o ho => ?_, by rw [hmem]; exact a3,
        fun b => by rw [hmem]; exact a4 b, hiEq.trans a5, hcEq.trans a6⟩
      rw [hp] at ho; rcases List.mem_cons.mp ho with rfl | old
      · exact hneNew
      · exact a2 o old

private theorem step_fire_inv {numThreads : Nat} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} (hinit : InitK4 init) {s : Config Nat} (inv : K4Inv numThreads reach w init s)
    {a : Agent} {h : Emission} {t : List Emission} {k : List (Option MemCell) → Nat}
    {final : Machine} {vs : List (Option MemCell)}
    (atPC : s.pc a = some (.waiting h t k))
    (fires : FireGroup (k4Launch numThreads reach w) a s.toMachine (h :: t) final vs) :
    K4Inv numThreads reach w init
      { mem := final.mem
        history := final.history
        pending := final.pending
        pc := Function.update s.pc a (some (.ready (k vs))) } := by
  have haSome : ∃ ems, k4Emissions numThreads a = some ems := by
    have hsh := inv.pcShape a
    cases he : k4Emissions numThreads a with
    | none => rw [he] at hsh; rw [hsh] at atPC; cases atPC
    | some ems => exact ⟨ems, rfl⟩
  obtain ⟨ems, hA⟩ := haSome
  have hshA := inv.pcShape a; rw [hA, atPC] at hshA
  obtain ⟨rfl, n, hnLt, em, hget, hEq, rfl⟩ := hshA
  subst h
  cases fires with
  | @cons _ _ m' p' v' _ _ _ _ _ _ fire tailFires =>
    cases tailFires
    let u' : Config Nat :=
      { mem := m', history := s.history ++ [.issued a em], pending := p',
        pc := Function.update s.pc a (some (.ready (n + 1))) }
    change K4Inv numThreads reach w init u'
    have hpc' : ∀ b,
        match k4Emissions numThreads b with
        | none => u'.pc b = none
        | some emsB =>
            match u'.pc b with
            | none => True
            | some (.ready m) => m ≤ emsB.length
            | some (.waiting e tail' cont) =>
                tail' = [] ∧ ∃ m < emsB.length, ∃ em', emsB[m]? = some em' ∧ e = em' ∧ cont = fun _ => m + 1 := by
      intro b
      by_cases hba : b = a
      · subst b; rw [hA]; simp only [u', Function.update_self]; omega
      · simpa [u', Function.update_of_ne hba] using inv.pcShape b
    have hscA : stepCount s a ems.length = n := by simp [stepCount, atPC]
    have hscA' : stepCount u' a ems.length = n + 1 := by simp [u', stepCount]
    have hscOth : ∀ b L, b ≠ a → stepCount u' b L = stepCount s b L := fun b L hne => by
      simp [u', stepCount, Function.update_of_ne hne]
    have hhistShape' : ∀ (j : Nat) occ, u'.history[j]? = some occ →
        (∃ b, occ = .segment b ∅ ∅ ∧ (k4Emissions numThreads b).isSome) ∨
        (∃ b emsB idx em', k4Emissions numThreads b = some emsB ∧ idx < emsB.length ∧
          emsB[idx]? = some em' ∧ idx + 1 ≤ stepCount u' b emsB.length ∧ occ = .issued b em') ∨
        (∃ job : K4Job, ∃ st : Nat, st < j ∧
          u'.history[st]? = some (.issued job.owner ⟨job.owner, .initiate job.transfer, .noValue⟩) ∧
          occ = .delivered job.owner job.transfer st) := by
      intro j occ hj
      rcases getElem?_append_single hj with ⟨_, hold⟩ | ⟨_, rfl⟩
      · rcases inv.histShape j occ hold with hseg | ⟨b, emsB, idx, em', hB, hlt, hgb, hstep, rfl⟩ | ⟨job, st, hlt, hst, rfl⟩
        · exact Or.inl hseg
        · refine Or.inr (Or.inl ⟨b, emsB, idx, em', hB, hlt, hgb, ?_, rfl⟩)
          by_cases hba : b = a
          · subst b; rw [hA] at hB; cases hB; rw [hscA] at hstep; rw [hscA']; omega
          · rw [hscOth b emsB.length hba]; exact hstep
        · exact Or.inr (Or.inr ⟨job, st, hlt, history_getElem?_append_old hst, rfl⟩)
      · exact Or.inr (Or.inl ⟨a, ems, n, em, hA, hnLt, hget, by rw [hscA'], rfl⟩)
    have hdelivUniq' : ∀ (i j : Nat) (job : K4Job) (s1 s2 : Nat),
        u'.history[i]? = some (.delivered job.owner job.transfer s1) →
        u'.history[j]? = some (.delivered job.owner job.transfer s2) → i = j ∧ s1 = s2 := by
      intro i j job s1 s2 hi hj
      rcases getElem?_append_single hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
      · rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
        · exact inv.delivUnique i j job s1 s2 hi' hj'
        · cases hbad
      · cases hbad
    have hrelayUniq' : ∀ (i j : Nat) (r : Fin 4) (idx : Nat) (em' : Emission),
        (k4RelayEmissions r)[idx]? = some em' →
        u'.history[i]? = some (.issued (relayCta r) em') →
        u'.history[j]? = some (.issued (relayCta r) em') → i = j := by
      intro i j r idx em' hgi hi hj
      have noOldSame : ∀ (k : Nat), s.history[k]? = some (.issued (relayCta r) em') →
          a = relayCta r → em = em' → False := by
        intro k hk haEq hemEq
        subst haEq; subst hemEq
        rw [k4Emissions_relay] at hA; cases hA
        rcases inv.histShape k _ hk with ⟨_, hc, _⟩ | ⟨b, emsB, idx', em'', hB, _, hgb, hstep, heq⟩ | ⟨_, _, _, _, hc⟩
        · cases hc
        · injection heq with hb hemm; subst hb; subst hemm
          rw [k4Emissions_relay] at hB; cases hB
          have hidx : idx' = n := k4RelayEmissions_distinct hgb hget
          rw [hidx, hscA] at hstep; omega
        · cases hc
      rcases getElem?_append_single hi with ⟨_, hi'⟩ | ⟨rfl, hnewi⟩
      · rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨rfl, hnewj⟩
        · exact inv.relayIdxUnique i j r idx em' hgi hi' hj'
        · injection hnewj with haEq hemEq
          exact (noOldSame i hi' haEq.symm hemEq.symm).elim
      · rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
        · injection hnewi with haEq hemEq
          exact (noOldSame j hj' haEq.symm hemEq.symm).elim
        · rfl
    have hphaseNoArr : (∀ r : Fin 4, em.event.bump?.map Bump.counter ≠ some (relayPhase r)) →
        (∀ r : Fin 4, (2 ≤ stepCount u' (relayCta r) 4) ↔ (2 ≤ stepCount s (relayCta r) 4)) →
        ∀ r : Fin 4, Counter.value (k4Launch numThreads reach w).initialCount u'.trace (relayPhase r) =
          if 2 ≤ stepCount u' (relayCta r) 4 then 1 else 0 := by
      intro hnoB hstepIff r
      have htr' : u'.trace = s.trace ++ [(em.actor, em.event)] := by
        simp [u', Machine.trace, Occurrence.event?]
      rw [htr', Counter.value, List.foldl_append]
      change (match em.event.bump? with
        | some bp => if bp.counter = relayPhase r then bp.op.apply (Counter.value _ s.trace _) bp.amount
                     else Counter.value _ s.trace _
        | none => Counter.value _ s.trace _) = _
      have hne : ∀ bp, em.event.bump? = some bp → bp.counter ≠ relayPhase r := fun bp hbp hc =>
        hnoB r (by simp [hbp, hc])
      cases hbp : em.event.bump? with
      | none => rw [inv.phaseCount r]; by_cases h2 : 2 ≤ stepCount s (relayCta r) 4 <;> simp [hstepIff r, h2]
      | some bp =>
        simp [hne bp hbp, inv.phaseCount r]
        by_cases h2 : 2 ≤ stepCount s (relayCta r) 4 <;> simp [hstepIff r, h2]
    -- Dispatch by role of active actor `a`
    cases k4Role_of_some hA with
    | nbi r0 =>
      have hn0 : n = 0 := by simp at hnLt; omega
      subst hn0; simp at hget; subst hget
      cases fire
      have hsc1 : stepCount s (nbiCta r0) 1 = 0 := by simpa using hscA
      have hsc1' : stepCount u' (nbiCta r0) 1 = 1 := by simpa using hscA'
      have hnotSent0 : ¬ (K4Job.nbi r0).sent s := by
        simp [K4Job.sent, K4Job.owner, K4Job.ownerLen, K4Job.sendStep, hsc1]
      have hsent0 : (K4Job.nbi r0).sent u' := by
        simp [K4Job.sent, K4Job.owner, K4Job.ownerLen, K4Job.sendStep, hsc1']
      have hneJob : ∀ j : K4Job, j ≠ .nbi r0 → j.owner ≠ nbiCta r0 := fun j hne e =>
        hne (k4Job_owner_inj e)
      have hneRel : ∀ r : Fin 4, relayCta r ≠ nbiCta r0 := fun r e =>
        (hneJob (.relay r) (by intro hc; cases hc) e)
      have hneWait : ∀ r : Fin 4, waitCta r ≠ nbiCta r0 := fun r e =>
        (k4Job_owner_ne_waitCta (.nbi r0) r e.symm)
      have hneLane : ∀ r t, waitLane r t ≠ nbiCta r0 := fun r t e =>
        (k4Job_owner_ne_waitLane (.nbi r0) r t e.symm)
      have hexit : ∀ r : Fin 4, exitCount numThreads u' r = exitCount numThreads s r := fun r =>
        countP_range_congr _ _ _ (fun t _ => by rw [hscOth _ _ (hneLane r t)])
      refine ⟨hpc', inv.frame, ?_, ?_,
        k4_jobState_initiate inv (.nbi r0) _ rfl rfl rfl rfl hnotSent0 hsent0
          (fun j hne => by simp [K4Job.sent, hscOth _ _ (hneJob j hne)]),
        fun r => by rw [hscOth _ _ (hneWait r)]; exact inv.entryWord r,
        fun r => by rw [hexit r]; exact inv.exitWord r,
        hphaseNoArr (fun r => by simp [Event.bump?]) (fun r => by rw [hscOth _ _ (hneRel r)]),
        hhistShape', hdelivUniq', hrelayUniq',
        ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · intro o ho
        rcases List.mem_cons.mp ho with rfl | old
        · exact ⟨.nbi r0, rfl, rfl, by simp [u'], by simp [u', K4Job.owner, K4Job.transfer],
            by simp [K4Job.expectedValues, K4Job.isNbi, k4NbiPut]⟩
        · obtain ⟨j, a1, a2, a3, a4, a5⟩ := inv.pendingInfo o old
          exact ⟨j, a1, a2, by simp [u']; omega, history_getElem?_append_old a4, a5⟩
      · exact List.pairwise_cons.mpr
          ⟨fun o ho => Ne.symm ((inv.jobState (.nbi r0)).1 hnotSent0 |>.2.1 o ho), inv.pendingNodup⟩
      · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
        · obtain ⟨i, st, hlt, hi⟩ := inv.relayWaitAfterNbi j r hj'
          exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
        · injection hbad with h1; exact (hneRel r h1).elim
      · intro r hge; rw [hscOth _ _ (hneRel r)] at hge
        obtain ⟨j, hj⟩ := inv.relayWaitRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
      · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
        · obtain ⟨i, hlt, hi⟩ := inv.relayArrAfterWait j r hj'
          exact ⟨i, hlt, history_getElem?_append_old hi⟩
        · injection hbad with h1; exact (hneRel r h1).elim
      · intro r hge; rw [hscOth _ _ (hneRel r)] at hge
        obtain ⟨j, hj⟩ := inv.relayArrRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
      · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
        · obtain ⟨i, hlt, hi⟩ := inv.relayBarAfterArr j r hj'
          exact ⟨i, hlt, history_getElem?_append_old hi⟩
        · injection hbad with h1; exact (hneRel r h1).elim
      · intro r hge; rw [hscOth _ _ (hneRel r)] at hge
        obtain ⟨j, hj⟩ := inv.relayBarRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
      · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
        · obtain ⟨i, hlt, hi⟩ := inv.relayInitAfterBar j r hj'
          exact ⟨i, hlt, history_getElem?_append_old hi⟩
        · injection hbad with h1; exact (hneRel r h1).elim
      · intro j dst src ne hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
        · obtain ⟨i, st, hlt, hi⟩ := inv.pollAfterDeliv j dst src ne hj'
          exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
        · injection hbad with h1; exact (hneLane dst src.val h1).elim
      · intro dst src ne hge; rw [hscOth _ _ (hneLane dst src.val)] at hge
        obtain ⟨j, hj⟩ := inv.pollRecorded dst src ne hge; exact ⟨j, history_getElem?_append_old hj⟩
      · intro k dst src ne hk; rcases getElem?_append_single hk with ⟨_, hk'⟩ | ⟨_, hbad⟩
        · obtain ⟨j, hlt, hj⟩ := inv.lexitAfterPoll k dst src ne hk'
          exact ⟨j, hlt, history_getElem?_append_old hj⟩
        · injection hbad with h1; exact (hneLane dst src.val h1).elim
      · intro r t ht hge; rw [hscOth _ _ (hneLane r t)] at hge
        obtain ⟨k, hk⟩ := inv.lexitRecorded r t ht hge; exact ⟨k, history_getElem?_append_old hk⟩
      · intro m r hm; rcases getElem?_append_single hm with ⟨_, hm'⟩ | ⟨_, hbad⟩
        · intro t ht; obtain ⟨k, hlt, hk⟩ := inv.cexitAfterLexit m r hm' t ht
          exact ⟨k, hlt, history_getElem?_append_old hk⟩
        · injection hbad with h1; exact (hneWait r h1).elim
      · intro r hge; rw [hscOth _ _ (hneWait r)] at hge
        obtain ⟨m, hm⟩ := inv.cexitRecorded r hge; exact ⟨m, history_getElem?_append_old hm⟩
    | direct r0 =>
      have hn0 : n = 0 := by simp at hnLt; omega
      subst hn0; simp at hget; subst hget
      cases fire
      have hsc1 : stepCount s (directCta r0) 1 = 0 := by simpa using hscA
      have hsc1' : stepCount u' (directCta r0) 1 = 1 := by simpa using hscA'
      have hnotSent0 : ¬ (K4Job.direct r0).sent s := by
        simp [K4Job.sent, K4Job.owner, K4Job.ownerLen, K4Job.sendStep, hsc1]
      have hsent0 : (K4Job.direct r0).sent u' := by
        simp [K4Job.sent, K4Job.owner, K4Job.ownerLen, K4Job.sendStep, hsc1']
      have hneJob : ∀ j : K4Job, j ≠ .direct r0 → j.owner ≠ directCta r0 := fun j hne e =>
        hne (k4Job_owner_inj e)
      have hneRel : ∀ r : Fin 4, relayCta r ≠ directCta r0 := fun r e =>
        (hneJob (.relay r) (by intro hc; cases hc) e)
      have hneWait : ∀ r : Fin 4, waitCta r ≠ directCta r0 := fun r e =>
        (k4Job_owner_ne_waitCta (.direct r0) r e.symm)
      have hneLane : ∀ r t, waitLane r t ≠ directCta r0 := fun r t e =>
        (k4Job_owner_ne_waitLane (.direct r0) r t e.symm)
      have hexit : ∀ r : Fin 4, exitCount numThreads u' r = exitCount numThreads s r := fun r =>
        countP_range_congr _ _ _ (fun t _ => by rw [hscOth _ _ (hneLane r t)])
      have hsnap : (k4DirectPut r0).src.map s.mem.cell =
          [init.cell (byteAt r0 (r0.val * 2)), init.cell (byteAt r0 (r0.val * 2 + 1))] := by
        have hf0 := inv.frame _ (by simpa using own_byte_not_written r0 0)
        have hf1 := inv.frame _ (by simpa using own_byte_not_written r0 1)
        simp [k4DirectPut, hf0, hf1]
      refine ⟨hpc', inv.frame, ?_, ?_,
        k4_jobState_initiate inv (.direct r0) _ rfl rfl rfl rfl hnotSent0 hsent0
          (fun j hne => by simp [K4Job.sent, hscOth _ _ (hneJob j hne)]),
        fun r => by rw [hscOth _ _ (hneWait r)]; exact inv.entryWord r,
        fun r => by rw [hexit r]; exact inv.exitWord r,
        hphaseNoArr (fun r => by simp [Event.bump?]) (fun r => by rw [hscOth _ _ (hneRel r)]),
        hhistShape', hdelivUniq', hrelayUniq',
        ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · intro o ho
        rcases List.mem_cons.mp ho with rfl | old
        · exact ⟨.direct r0, rfl, rfl, by simp [u'], by simp [u', K4Job.owner, K4Job.transfer],
            by
              change (if (k4DirectPut r0).nbi then none else some ((k4DirectPut r0).src.map s.mem.cell)) = _
              rw [hsnap]; rfl⟩
        · obtain ⟨j, a1, a2, a3, a4, a5⟩ := inv.pendingInfo o old
          exact ⟨j, a1, a2, by simp [u']; omega, history_getElem?_append_old a4, a5⟩
      · exact List.pairwise_cons.mpr
          ⟨fun o ho => Ne.symm ((inv.jobState (.direct r0)).1 hnotSent0 |>.2.1 o ho), inv.pendingNodup⟩
      · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
        · obtain ⟨i, st, hlt, hi⟩ := inv.relayWaitAfterNbi j r hj'
          exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
        · injection hbad with h1; exact (hneRel r h1).elim
      · intro r hge; rw [hscOth _ _ (hneRel r)] at hge
        obtain ⟨j, hj⟩ := inv.relayWaitRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
      · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
        · obtain ⟨i, hlt, hi⟩ := inv.relayArrAfterWait j r hj'
          exact ⟨i, hlt, history_getElem?_append_old hi⟩
        · injection hbad with h1; exact (hneRel r h1).elim
      · intro r hge; rw [hscOth _ _ (hneRel r)] at hge
        obtain ⟨j, hj⟩ := inv.relayArrRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
      · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
        · obtain ⟨i, hlt, hi⟩ := inv.relayBarAfterArr j r hj'
          exact ⟨i, hlt, history_getElem?_append_old hi⟩
        · injection hbad with h1; exact (hneRel r h1).elim
      · intro r hge; rw [hscOth _ _ (hneRel r)] at hge
        obtain ⟨j, hj⟩ := inv.relayBarRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
      · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
        · obtain ⟨i, hlt, hi⟩ := inv.relayInitAfterBar j r hj'
          exact ⟨i, hlt, history_getElem?_append_old hi⟩
        · injection hbad with h1; exact (hneRel r h1).elim
      · intro j dst src ne hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
        · obtain ⟨i, st, hlt, hi⟩ := inv.pollAfterDeliv j dst src ne hj'
          exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
        · injection hbad with h1; exact (hneLane dst src.val h1).elim
      · intro dst src ne hge; rw [hscOth _ _ (hneLane dst src.val)] at hge
        obtain ⟨j, hj⟩ := inv.pollRecorded dst src ne hge; exact ⟨j, history_getElem?_append_old hj⟩
      · intro k dst src ne hk; rcases getElem?_append_single hk with ⟨_, hk'⟩ | ⟨_, hbad⟩
        · obtain ⟨j, hlt, hj⟩ := inv.lexitAfterPoll k dst src ne hk'
          exact ⟨j, hlt, history_getElem?_append_old hj⟩
        · injection hbad with h1; exact (hneLane dst src.val h1).elim
      · intro r t ht hge; rw [hscOth _ _ (hneLane r t)] at hge
        obtain ⟨k, hk⟩ := inv.lexitRecorded r t ht hge; exact ⟨k, history_getElem?_append_old hk⟩
      · intro m r hm; rcases getElem?_append_single hm with ⟨_, hm'⟩ | ⟨_, hbad⟩
        · intro t ht; obtain ⟨k, hlt, hk⟩ := inv.cexitAfterLexit m r hm' t ht
          exact ⟨k, hlt, history_getElem?_append_old hk⟩
        · injection hbad with h1; exact (hneWait r h1).elim
      · intro r hge; rw [hscOth _ _ (hneWait r)] at hge
        obtain ⟨m, hm⟩ := inv.cexitRecorded r hge; exact ⟨m, history_getElem?_append_old hm⟩
    | relay r0 =>
      have hneWait : ∀ r : Fin 4, waitCta r ≠ relayCta r0 := fun r e =>
        k4Job_owner_ne_waitCta (.relay r0) r e.symm
      have hneLane : ∀ r t, waitLane r t ≠ relayCta r0 := fun r t e =>
        k4Job_owner_ne_waitLane (.relay r0) r t e.symm
      have hexit : ∀ r : Fin 4, exitCount numThreads u' r = exitCount numThreads s r := fun r =>
        countP_range_congr _ _ _ (fun t _ => by rw [hscOth _ _ (hneLane r t)])
      have hsc4 : stepCount s (relayCta r0) 4 = n := by simpa [k4RelayEmissions] using hscA
      have hsc4' : stepCount u' (relayCta r0) 4 = n + 1 := by simpa [k4RelayEmissions] using hscA'
      have hn4 : n = 0 ∨ n = 1 ∨ n = 2 ∨ n = 3 := by simp [k4RelayEmissions] at hnLt; omega
      rcases hn4 with rfl | rfl | rfl | rfl
      · -- n = 0: thread-0 EQ 11 wait on signalAt r0 (otherNode r0)
        simp [k4RelayEmissions] at hget; subst hget
        cases fire with
        | wait _ _ _ _ _ old hread hcmp =>
          change old = 11 at hcmp; subst hcmp
          simp [Machine.count?] at hread
          have hdelNbi : K4JobDelivered (.nbi (otherNode r0)) s.history := by
            by_contra hnd
            have hflEq : s.mem.cell (signalAt r0 (otherNode r0)) = init.cell (signalAt r0 (otherNode r0)) := by
              have hjs := inv.jobState (.nbi (otherNode r0))
              have hdst : (K4Job.nbi (otherNode r0)).dst = r0 := otherNode_invol r0
              by_cases hs : (K4Job.nbi (otherNode r0)).sent s
              · simpa [hdst, K4Job.seg] using (hjs.2.1 hs hnd).2.1
              · simpa [hdst, K4Job.seg] using (hjs.1 hs).2.2.1
            rw [hflEq] at hread
            obtain ⟨nv, hnv, hne11⟩ := hinit.flags r0 (otherNode r0) (otherNode_ne r0)
            rw [hnv] at hread; exact hne11 (Option.some.inj hread)
          obtain ⟨iNbi, stNbi, hiNbi⟩ := hdelNbi
          have hiNbiLt : iNbi < s.history.length := (List.getElem?_eq_some_iff.mp hiNbi).1
          have hsentIff : ∀ j : K4Job, j.sent u' ↔ j.sent s := fun j => by
            by_cases hj : j = .relay r0
            · subst j; simp [K4Job.sent, K4Job.owner, K4Job.ownerLen, K4Job.sendStep, hsc4, hsc4']
            · have hne : j.owner ≠ relayCta r0 := fun e => hj (k4Job_owner_inj e)
              simp [K4Job.sent, hscOth _ _ hne]
          refine ⟨hpc', inv.frame,
            fun o ho => let ⟨j, a1, a2, a3, a4, a5⟩ := inv.pendingInfo o ho
              ⟨j, a1, a2, by simp [u']; omega, history_getElem?_append_old a4, a5⟩,
            inv.pendingNodup,
            k4_jobState_noTransfer inv rfl ⟨_, _, rfl, fun _ h => by simp [k4Poll] at h, fun _ h => by simp [k4Poll] at h⟩
              (fun _ => rfl) (fun _ _ => rfl) hsentIff,
            fun r => by rw [hscOth _ _ (hneWait r)]; exact inv.entryWord r,
            fun r => by rw [hexit r]; exact inv.exitWord r,
            hphaseNoArr (fun r => by simp [k4Poll, Event.bump?]) (fun r => by
              by_cases hr : r = r0
              · subst r; simp [hsc4, hsc4']
              · rw [hscOth _ _ (fun e => hr (relayCta_inj e))]),
            hhistShape', hdelivUniq', hrelayUniq',
            ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
          · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨rfl, hnew⟩
            · obtain ⟨i, st, hlt, hi⟩ := inv.relayWaitAfterNbi j r hj'
              exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
            · injection hnew with hc _; have hr := relayCta_inj hc; subst hr
              exact ⟨iNbi, stNbi, hiNbiLt, history_getElem?_append_old hiNbi⟩
          · intro r hge
            by_cases hr : r = r0
            · subst r; exact ⟨s.history.length, by simp [u']⟩
            · rw [hscOth _ _ (fun e => hr (relayCta_inj e))] at hge
              obtain ⟨j, hj⟩ := inv.relayWaitRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
          · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
            · obtain ⟨i, hlt, hi⟩ := inv.relayArrAfterWait j r hj'
              exact ⟨i, hlt, history_getElem?_append_old hi⟩
            · injection hbad with _ h2; simp [k4Poll, relayArrEvent] at h2
          · intro r hge
            have hge' : 2 ≤ stepCount s (relayCta r) 4 := by
              by_cases hr : r = r0
              · subst r; rw [hsc4'] at hge; omega
              · rwa [hscOth _ _ (fun e => hr (relayCta_inj e))] at hge
            obtain ⟨j, hj⟩ := inv.relayArrRecorded r hge'; exact ⟨j, history_getElem?_append_old hj⟩
          · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
            · obtain ⟨i, hlt, hi⟩ := inv.relayBarAfterArr j r hj'
              exact ⟨i, hlt, history_getElem?_append_old hi⟩
            · injection hbad with _ h2; simp [k4Poll, relayBarEvent] at h2
          · intro r hge
            have hge' : 3 ≤ stepCount s (relayCta r) 4 := by
              by_cases hr : r = r0
              · subst r; rw [hsc4'] at hge; omega
              · rwa [hscOth _ _ (fun e => hr (relayCta_inj e))] at hge
            obtain ⟨j, hj⟩ := inv.relayBarRecorded r hge'; exact ⟨j, history_getElem?_append_old hj⟩
          · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
            · obtain ⟨i, hlt, hi⟩ := inv.relayInitAfterBar j r hj'
              exact ⟨i, hlt, history_getElem?_append_old hi⟩
            · injection hbad with _ h2; simp [k4Poll] at h2
          · intro j dst src ne hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
            · obtain ⟨i, st, hlt, hi⟩ := inv.pollAfterDeliv j dst src ne hj'
              exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
            · injection hbad with h1; exact (hneLane dst src.val h1).elim
          · intro dst src ne hge; rw [hscOth _ _ (hneLane dst src.val)] at hge
            obtain ⟨j, hj⟩ := inv.pollRecorded dst src ne hge; exact ⟨j, history_getElem?_append_old hj⟩
          · intro k dst src ne hk; rcases getElem?_append_single hk with ⟨_, hk'⟩ | ⟨_, hbad⟩
            · obtain ⟨j, hlt, hj⟩ := inv.lexitAfterPoll k dst src ne hk'
              exact ⟨j, hlt, history_getElem?_append_old hj⟩
            · injection hbad with h1; exact (hneLane dst src.val h1).elim
          · intro r t ht hge; rw [hscOth _ _ (hneLane r t)] at hge
            obtain ⟨k, hk⟩ := inv.lexitRecorded r t ht hge; exact ⟨k, history_getElem?_append_old hk⟩
          · intro m r hm; rcases getElem?_append_single hm with ⟨_, hm'⟩ | ⟨_, hbad⟩
            · intro t ht; obtain ⟨k, hlt, hk⟩ := inv.cexitAfterLexit m r hm' t ht
              exact ⟨k, hlt, history_getElem?_append_old hk⟩
            · injection hbad with h1; exact (hneWait r h1).elim
          · intro r hge; rw [hscOth _ _ (hneWait r)] at hge
            obtain ⟨m, hm⟩ := inv.cexitRecorded r hge; exact ⟨m, history_getElem?_append_old hm⟩
      · -- n = 1: relay CTA phase arrival (`relayArrEvent r0`)
        simp [k4RelayEmissions] at hget; subst hget
        cases fire with
        | bump _ _ _ _ =>
          have hmemEq : u'.mem = s.mem := by simp [u', bumpMem, relayPhase]
          have hsentIff : ∀ j : K4Job, j.sent u' ↔ j.sent s := fun j => by
            by_cases hj : j = .relay r0
            · subst j; simp [K4Job.sent, K4Job.owner, K4Job.ownerLen, K4Job.sendStep, hsc4, hsc4']
            · have hne : j.owner ≠ relayCta r0 := fun e => hj (k4Job_owner_inj e)
              simp [K4Job.sent, hscOth _ _ hne]
          obtain ⟨iWait, hiWait⟩ := inv.relayWaitRecorded r0 (by simp [hsc4])
          have hiWaitLt : iWait < s.history.length := (List.getElem?_eq_some_iff.mp hiWait).1
          refine ⟨hpc', fun p hnw => by rw [hmemEq]; exact inv.frame p hnw,
            fun o ho => let ⟨j, a1, a2, a3, a4, a5⟩ := inv.pendingInfo o ho
              ⟨j, a1, a2, by simp [u']; omega, history_getElem?_append_old a4, a5⟩,
            inv.pendingNodup,
            k4_jobState_noTransfer inv rfl
              ⟨_, _, rfl, fun _ h => by simp [relayArrEvent] at h, fun _ h => by simp [relayArrEvent] at h⟩
              (fun _ => by rw [hmemEq]) (fun _ _ => by rw [hmemEq]) hsentIff,
            fun r => by rw [hmemEq, hscOth _ _ (hneWait r)]; exact inv.entryWord r,
            fun r => by rw [hmemEq, hexit r]; exact inv.exitWord r,
            ?_, hhistShape', hdelivUniq', hrelayUniq',
            ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
          · intro r
            have htr' : u'.trace = s.trace ++ [(relayCta r0, relayArrEvent r0)] := by
              simp [u', Machine.trace, Occurrence.event?]
            rw [htr', Counter.value, List.foldl_append]
            change (match (relayArrEvent r0).bump? with
              | some bp => if bp.counter = relayPhase r then bp.op.apply (Counter.value (k4Launch numThreads reach w).initialCount s.trace (relayPhase r)) bp.amount
                           else Counter.value (k4Launch numThreads reach w).initialCount s.trace (relayPhase r)
              | none => Counter.value (k4Launch numThreads reach w).initialCount s.trace (relayPhase r)) = _
            by_cases hr : r = r0
            · subst r
              have hp0 := inv.phaseCount r0; rw [hsc4] at hp0
              simp [relayArrEvent, Event.bump?, SignalOp.apply, hp0, hsc4']
            · have hneP : relayPhase r0 ≠ relayPhase r := fun e => hr (relayPhase_inj e).symm
              simp [relayArrEvent, Event.bump?, hneP, inv.phaseCount r,
                hscOth _ _ (fun e => hr (relayCta_inj e))]
          · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
            · obtain ⟨i, st, hlt, hi⟩ := inv.relayWaitAfterNbi j r hj'
              exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
            · injection hbad with _ h2; simp [k4Poll, relayArrEvent] at h2
          · intro r hge
            by_cases hr : r = r0
            · subst r; exact ⟨iWait, history_getElem?_append_old hiWait⟩
            · rw [hscOth _ _ (fun e => hr (relayCta_inj e))] at hge
              obtain ⟨j, hj⟩ := inv.relayWaitRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
          · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨rfl, hnew⟩
            · obtain ⟨i, hlt, hi⟩ := inv.relayArrAfterWait j r hj'
              exact ⟨i, hlt, history_getElem?_append_old hi⟩
            · injection hnew with hc _; have hr := relayCta_inj hc; subst hr
              exact ⟨iWait, hiWaitLt, history_getElem?_append_old hiWait⟩
          · intro r hge
            by_cases hr : r = r0
            · subst r; exact ⟨s.history.length, by simp [u']⟩
            · rw [hscOth _ _ (fun e => hr (relayCta_inj e))] at hge
              obtain ⟨j, hj⟩ := inv.relayArrRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
          · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
            · obtain ⟨i, hlt, hi⟩ := inv.relayBarAfterArr j r hj'
              exact ⟨i, hlt, history_getElem?_append_old hi⟩
            · injection hbad with _ h2; simp [relayArrEvent, relayBarEvent] at h2
          · intro r hge
            have hge' : 3 ≤ stepCount s (relayCta r) 4 := by
              by_cases hr : r = r0
              · subst r; rw [hsc4'] at hge; omega
              · rwa [hscOth _ _ (fun e => hr (relayCta_inj e))] at hge
            obtain ⟨j, hj⟩ := inv.relayBarRecorded r hge'; exact ⟨j, history_getElem?_append_old hj⟩
          · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
            · obtain ⟨i, hlt, hi⟩ := inv.relayInitAfterBar j r hj'
              exact ⟨i, hlt, history_getElem?_append_old hi⟩
            · injection hbad with _ h2; simp [relayArrEvent] at h2
          · intro j dst src ne hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
            · obtain ⟨i, st, hlt, hi⟩ := inv.pollAfterDeliv j dst src ne hj'
              exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
            · injection hbad with h1; exact (hneLane dst src.val h1).elim
          · intro dst src ne hge; rw [hscOth _ _ (hneLane dst src.val)] at hge
            obtain ⟨j, hj⟩ := inv.pollRecorded dst src ne hge; exact ⟨j, history_getElem?_append_old hj⟩
          · intro k dst src ne hk; rcases getElem?_append_single hk with ⟨_, hk'⟩ | ⟨_, hbad⟩
            · obtain ⟨j, hlt, hj⟩ := inv.lexitAfterPoll k dst src ne hk'
              exact ⟨j, hlt, history_getElem?_append_old hj⟩
            · injection hbad with h1; exact (hneLane dst src.val h1).elim
          · intro r t ht hge; rw [hscOth _ _ (hneLane r t)] at hge
            obtain ⟨k, hk⟩ := inv.lexitRecorded r t ht hge; exact ⟨k, history_getElem?_append_old hk⟩
          · intro m r hm; rcases getElem?_append_single hm with ⟨_, hm'⟩ | ⟨_, hbad⟩
            · intro t ht; obtain ⟨k, hlt, hk⟩ := inv.cexitAfterLexit m r hm' t ht
              exact ⟨k, hlt, history_getElem?_append_old hk⟩
            · injection hbad with h1; exact (hneWait r h1).elim
          · intro r hge; rw [hscOth _ _ (hneWait r)] at hge
            obtain ⟨m, hm⟩ := inv.cexitRecorded r hge; exact ⟨m, history_getElem?_append_old hm⟩
      · -- n = 2: relay CTA phase wait (`relayBarEvent r0`)
        simp [k4RelayEmissions] at hget; subst hget
        cases fire with
        | wait _ _ _ _ _ _ _ _ =>
          have hsentIff : ∀ j : K4Job, j.sent u' ↔ j.sent s := fun j => by
            by_cases hj : j = .relay r0
            · subst j; simp [K4Job.sent, K4Job.owner, K4Job.ownerLen, K4Job.sendStep, hsc4, hsc4']
            · have hne : j.owner ≠ relayCta r0 := fun e => hj (k4Job_owner_inj e)
              simp [K4Job.sent, hscOth _ _ hne]
          obtain ⟨iArr, hiArr⟩ := inv.relayArrRecorded r0 (by simp [hsc4])
          have hiArrLt : iArr < s.history.length := (List.getElem?_eq_some_iff.mp hiArr).1
          refine ⟨hpc', inv.frame,
            fun o ho => let ⟨j, a1, a2, a3, a4, a5⟩ := inv.pendingInfo o ho
              ⟨j, a1, a2, by simp [u']; omega, history_getElem?_append_old a4, a5⟩,
            inv.pendingNodup,
            k4_jobState_noTransfer inv rfl
              ⟨_, _, rfl, fun _ h => by simp [relayBarEvent] at h, fun _ h => by simp [relayBarEvent] at h⟩
              (fun _ => rfl) (fun _ _ => rfl) hsentIff,
            fun r => by rw [hscOth _ _ (hneWait r)]; exact inv.entryWord r,
            fun r => by rw [hexit r]; exact inv.exitWord r,
            hphaseNoArr (fun r => by simp [relayBarEvent, Event.bump?]) (fun r => by
              by_cases hr : r = r0
              · subst r; simp [hsc4, hsc4']
              · rw [hscOth _ _ (fun e => hr (relayCta_inj e))]),
            hhistShape', hdelivUniq', hrelayUniq',
            ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
          · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
            · obtain ⟨i, st, hlt, hi⟩ := inv.relayWaitAfterNbi j r hj'
              exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
            · injection hbad with _ h2; simp [k4Poll, relayBarEvent] at h2
          · intro r hge
            have hge' : 1 ≤ stepCount s (relayCta r) 4 := by
              by_cases hr : r = r0
              · subst r; rw [hsc4]; omega
              · rwa [hscOth _ _ (fun e => hr (relayCta_inj e))] at hge
            obtain ⟨j, hj⟩ := inv.relayWaitRecorded r hge'; exact ⟨j, history_getElem?_append_old hj⟩
          · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
            · obtain ⟨i, hlt, hi⟩ := inv.relayArrAfterWait j r hj'
              exact ⟨i, hlt, history_getElem?_append_old hi⟩
            · injection hbad with _ h2; simp [relayArrEvent, relayBarEvent] at h2
          · intro r hge
            by_cases hr : r = r0
            · subst r; exact ⟨iArr, history_getElem?_append_old hiArr⟩
            · rw [hscOth _ _ (fun e => hr (relayCta_inj e))] at hge
              obtain ⟨j, hj⟩ := inv.relayArrRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
          · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨rfl, hnew⟩
            · obtain ⟨i, hlt, hi⟩ := inv.relayBarAfterArr j r hj'
              exact ⟨i, hlt, history_getElem?_append_old hi⟩
            · injection hnew with hc _; have hr := relayCta_inj hc; subst hr
              exact ⟨iArr, hiArrLt, history_getElem?_append_old hiArr⟩
          · intro r hge
            by_cases hr : r = r0
            · subst r; exact ⟨s.history.length, by simp [u']⟩
            · rw [hscOth _ _ (fun e => hr (relayCta_inj e))] at hge
              obtain ⟨j, hj⟩ := inv.relayBarRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
          · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
            · obtain ⟨i, hlt, hi⟩ := inv.relayInitAfterBar j r hj'
              exact ⟨i, hlt, history_getElem?_append_old hi⟩
            · injection hbad with _ h2; simp [relayBarEvent] at h2
          · intro j dst src ne hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
            · obtain ⟨i, st, hlt, hi⟩ := inv.pollAfterDeliv j dst src ne hj'
              exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
            · injection hbad with h1; exact (hneLane dst src.val h1).elim
          · intro dst src ne hge; rw [hscOth _ _ (hneLane dst src.val)] at hge
            obtain ⟨j, hj⟩ := inv.pollRecorded dst src ne hge; exact ⟨j, history_getElem?_append_old hj⟩
          · intro k dst src ne hk; rcases getElem?_append_single hk with ⟨_, hk'⟩ | ⟨_, hbad⟩
            · obtain ⟨j, hlt, hj⟩ := inv.lexitAfterPoll k dst src ne hk'
              exact ⟨j, hlt, history_getElem?_append_old hj⟩
            · injection hbad with h1; exact (hneLane dst src.val h1).elim
          · intro r t ht hge; rw [hscOth _ _ (hneLane r t)] at hge
            obtain ⟨k, hk⟩ := inv.lexitRecorded r t ht hge; exact ⟨k, history_getElem?_append_old hk⟩
          · intro m r hm; rcases getElem?_append_single hm with ⟨_, hm'⟩ | ⟨_, hbad⟩
            · intro t ht; obtain ⟨k, hlt, hk⟩ := inv.cexitAfterLexit m r hm' t ht
              exact ⟨k, hlt, history_getElem?_append_old hk⟩
            · injection hbad with h1; exact (hneWait r h1).elim
          · intro r hge; rw [hscOth _ _ (hneWait r)] at hge
            obtain ⟨m, hm⟩ := inv.cexitRecorded r hge; exact ⟨m, history_getElem?_append_old hm⟩
      · -- n = 3: relay CTA blocking put (`k4RelayPut r0`)
        simp [k4RelayEmissions] at hget; subst hget
        cases fire
        have hnotSent0 : ¬ (K4Job.relay r0).sent s := by
          simp [K4Job.sent, K4Job.owner, K4Job.ownerLen, K4Job.sendStep, hsc4]
        have hsent0 : (K4Job.relay r0).sent u' := by
          simp [K4Job.sent, K4Job.owner, K4Job.ownerLen, K4Job.sendStep, hsc4']
        have hneJob : ∀ j : K4Job, j ≠ .relay r0 → j.owner ≠ relayCta r0 := fun j hne e =>
          hne (k4Job_owner_inj e)
        obtain ⟨iBar, hiBar⟩ := inv.relayBarRecorded r0 (by simp [hsc4])
        have hiBarLt : iBar < s.history.length := (List.getElem?_eq_some_iff.mp hiBar).1
        obtain ⟨iW, hiW⟩ := inv.relayWaitRecorded r0 (by rw [hsc4]; omega)
        obtain ⟨iNbi, stNbi, _, hiNbi⟩ := inv.relayWaitAfterNbi iW r0 hiW
        have hNbiDel : K4JobDelivered (.nbi (otherNode r0)) s.history := ⟨iNbi, stNbi, hiNbi⟩
        have hNbiBytes := (inv.jobState (.nbi (otherNode r0))).2.2 hNbiDel |>.2.2.2.1
        have hsnap : (k4RelayPut r0).src.map s.mem.cell =
            [init.cell (byteAt (otherNode r0) ((otherNode r0).val * 2)),
             init.cell (byteAt (otherNode r0) ((otherNode r0).val * 2 + 1))] := by
          have hb0 := hNbiBytes 0
          have hb1 := hNbiBytes 1
          simp only [K4Job.dst, K4Job.seg, otherNode_invol, Fin.val_zero, Fin.val_one, Nat.add_zero] at hb0 hb1
          simp [k4RelayPut, hb0, hb1]
        refine ⟨hpc', inv.frame, ?_, ?_,
          k4_jobState_initiate inv (.relay r0) _ rfl rfl rfl rfl hnotSent0 hsent0
            (fun j hne => by simp [K4Job.sent, hscOth _ _ (hneJob j hne)]),
          fun r => by rw [hscOth _ _ (hneWait r)]; exact inv.entryWord r,
          fun r => by rw [hexit r]; exact inv.exitWord r,
          hphaseNoArr (fun r => by simp [Event.bump?]) (fun r => by
            by_cases hr : r = r0
            · subst r; simp [hsc4, hsc4']
            · rw [hscOth _ _ (fun e => hr (relayCta_inj e))]),
          hhistShape', hdelivUniq', hrelayUniq',
          ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
        · intro o ho
          rcases List.mem_cons.mp ho with rfl | old
          · exact ⟨.relay r0, rfl, rfl, by simp [u'], by simp [u', K4Job.owner, K4Job.transfer],
              by
                change (if (k4RelayPut r0).nbi then none else some ((k4RelayPut r0).src.map s.mem.cell)) = _
                rw [hsnap]; rfl⟩
          · obtain ⟨j, a1, a2, a3, a4, a5⟩ := inv.pendingInfo o old
            exact ⟨j, a1, a2, by simp [u']; omega, history_getElem?_append_old a4, a5⟩
        · exact List.pairwise_cons.mpr
            ⟨fun o ho => Ne.symm ((inv.jobState (.relay r0)).1 hnotSent0 |>.2.1 o ho), inv.pendingNodup⟩
        · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
          · obtain ⟨i, st, hlt, hi⟩ := inv.relayWaitAfterNbi j r hj'
            exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
          · injection hbad with _ h2; simp [k4Poll] at h2
        · intro r hge
          have hge' : 1 ≤ stepCount s (relayCta r) 4 := by
            by_cases hr : r = r0
            · subst r; rw [hsc4]; omega
            · rwa [hscOth _ _ (fun e => hr (relayCta_inj e))] at hge
          obtain ⟨j, hj⟩ := inv.relayWaitRecorded r hge'; exact ⟨j, history_getElem?_append_old hj⟩
        · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
          · obtain ⟨i, hlt, hi⟩ := inv.relayArrAfterWait j r hj'
            exact ⟨i, hlt, history_getElem?_append_old hi⟩
          · injection hbad with _ h2; simp [relayArrEvent] at h2
        · intro r hge
          have hge' : 2 ≤ stepCount s (relayCta r) 4 := by
            by_cases hr : r = r0
            · subst r; rw [hsc4]; omega
            · rwa [hscOth _ _ (fun e => hr (relayCta_inj e))] at hge
          obtain ⟨j, hj⟩ := inv.relayArrRecorded r hge'; exact ⟨j, history_getElem?_append_old hj⟩
        · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
          · obtain ⟨i, hlt, hi⟩ := inv.relayBarAfterArr j r hj'
            exact ⟨i, hlt, history_getElem?_append_old hi⟩
          · injection hbad with _ h2; simp [relayBarEvent] at h2
        · intro r hge
          by_cases hr : r = r0
          · subst r; exact ⟨iBar, history_getElem?_append_old hiBar⟩
          · rw [hscOth _ _ (fun e => hr (relayCta_inj e))] at hge
            obtain ⟨j, hj⟩ := inv.relayBarRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
        · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨rfl, hnew⟩
          · obtain ⟨i, hlt, hi⟩ := inv.relayInitAfterBar j r hj'
            exact ⟨i, hlt, history_getElem?_append_old hi⟩
          · injection hnew with hc _; have hr := relayCta_inj hc; subst hr
            exact ⟨iBar, hiBarLt, history_getElem?_append_old hiBar⟩
        · intro j dst src ne hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
          · obtain ⟨i, st, hlt, hi⟩ := inv.pollAfterDeliv j dst src ne hj'
            exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
          · injection hbad with h1; exact (hneLane dst src.val h1).elim
        · intro dst src ne hge; rw [hscOth _ _ (hneLane dst src.val)] at hge
          obtain ⟨j, hj⟩ := inv.pollRecorded dst src ne hge; exact ⟨j, history_getElem?_append_old hj⟩
        · intro k dst src ne hk; rcases getElem?_append_single hk with ⟨_, hk'⟩ | ⟨_, hbad⟩
          · obtain ⟨j, hlt, hj⟩ := inv.lexitAfterPoll k dst src ne hk'
            exact ⟨j, hlt, history_getElem?_append_old hj⟩
          · injection hbad with h1; exact (hneLane dst src.val h1).elim
        · intro r t ht hge; rw [hscOth _ _ (hneLane r t)] at hge
          obtain ⟨k, hk⟩ := inv.lexitRecorded r t ht hge; exact ⟨k, history_getElem?_append_old hk⟩
        · intro m r hm; rcases getElem?_append_single hm with ⟨_, hm'⟩ | ⟨_, hbad⟩
          · intro t ht; obtain ⟨k, hlt, hk⟩ := inv.cexitAfterLexit m r hm' t ht
            exact ⟨k, hlt, history_getElem?_append_old hk⟩
          · injection hbad with h1; exact (hneWait r h1).elim
        · intro r hge; rw [hscOth _ _ (hneWait r)] at hge
          obtain ⟨m, hm⟩ := inv.cexitRecorded r hge; exact ⟨m, history_getElem?_append_old hm⟩
    | parent r0 =>
      have hneJob : ∀ j : K4Job, j.owner ≠ waitCta r0 := fun j => k4Job_owner_ne_waitCta j r0
      have hneRel : ∀ r : Fin 4, relayCta r ≠ waitCta r0 := fun r => hneJob (.relay r)
      have hneLane : ∀ r t, waitLane r t ≠ waitCta r0 := fun r t e => waitCta_ne_waitLane r0 r t e.symm
      have hexit : ∀ r : Fin 4, exitCount numThreads u' r = exitCount numThreads s r := fun r =>
        countP_range_congr _ _ _ (fun t _ => by rw [hscOth _ _ (hneLane r t)])
      have hsc2 : stepCount s (waitCta r0) 2 = n := by simpa [k4ParentEmissions] using hscA
      have hsc2' : stepCount u' (waitCta r0) 2 = n + 1 := by simpa [k4ParentEmissions] using hscA'
      have hn2 : n = 0 ∨ n = 1 := by simp [k4ParentEmissions] at hnLt; omega
      rcases hn2 with rfl | rfl
      · -- n = 0: ctaEntry bump
        simp [k4ParentEmissions] at hget; subst hget
        cases fire with
        | bump _ _ old hcnt =>
          have hold0 : old = 0 := by
            have h1 := inv.entryWord r0; rw [hsc2] at h1
            have h2 := hcnt rfl; simp [Machine.count?] at h2
            rw [h1] at h2; exact (Option.some.inj h2).symm
          subst hold0
          have hcell : ∀ p, u'.mem.cell p =
              if p = perCta.entry (waitCtaId r0) then .of .nat 1 else s.mem.cell p := by
            intro p; simp only [u', bumpMem, k4Launch, SignalOp.apply]
            split_ifs with he
            · subst p; exact w.read_same _ _ _
            · exact w.read_other _ _ _ _ he
          refine ⟨hpc',
            fun p hnw => by
              rw [hcell p]
              have hne : p ≠ perCta.entry (waitCtaId r0) := fun e => hnw (Or.inr (Or.inr ⟨r0, Or.inl e⟩))
              simp [hne, inv.frame p hnw],
            fun o ho => let ⟨j, a1, a2, a3, a4, a5⟩ := inv.pendingInfo o ho
              ⟨j, a1, a2, by simp [u']; omega, history_getElem?_append_old a4, a5⟩,
            inv.pendingNodup,
            k4_jobState_noTransfer inv rfl
              ⟨_, _, rfl, fun _ h => by simp [ctaEntry] at h, fun _ h => by simp [ctaEntry] at h⟩
              (fun j => by rw [hcell]; simp [flag_ne_entry])
              (fun j b => by rw [hcell]; simp [byte_ne_entry])
              (fun j => by simp [K4Job.sent, hscOth _ _ (hneJob j)]),
            ?_, ?_,
            hphaseNoArr (fun r => by simp [ctaEntry, Event.bump?, relayPhase])
              (fun r => by rw [hscOth _ _ (hneRel r)]),
            hhistShape', hdelivUniq', hrelayUniq',
            ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
          · intro r
            rw [hcell]
            by_cases hr : r = r0
            · subst r; simp [hsc2']
            · have hneE : perCta.entry (waitCtaId r) ≠ perCta.entry (waitCtaId r0) := fun e =>
                hr (entry_inj e)
              simp [hneE, hscOth _ _ (fun e => hr (waitCta_inj e)), inv.entryWord r]
          · intro r; rw [hcell, hexit r]; simp [(entry_ne_exit r0 r).symm]; exact inv.exitWord r
          · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
            · obtain ⟨i, st, hlt, hi⟩ := inv.relayWaitAfterNbi j r hj'
              exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
            · injection hbad with h1; exact (hneRel r h1).elim
          · intro r hge; rw [hscOth _ _ (hneRel r)] at hge
            obtain ⟨j, hj⟩ := inv.relayWaitRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
          · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
            · obtain ⟨i, hlt, hi⟩ := inv.relayArrAfterWait j r hj'
              exact ⟨i, hlt, history_getElem?_append_old hi⟩
            · injection hbad with h1; exact (hneRel r h1).elim
          · intro r hge; rw [hscOth _ _ (hneRel r)] at hge
            obtain ⟨j, hj⟩ := inv.relayArrRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
          · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
            · obtain ⟨i, hlt, hi⟩ := inv.relayBarAfterArr j r hj'
              exact ⟨i, hlt, history_getElem?_append_old hi⟩
            · injection hbad with h1; exact (hneRel r h1).elim
          · intro r hge; rw [hscOth _ _ (hneRel r)] at hge
            obtain ⟨j, hj⟩ := inv.relayBarRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
          · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
            · obtain ⟨i, hlt, hi⟩ := inv.relayInitAfterBar j r hj'
              exact ⟨i, hlt, history_getElem?_append_old hi⟩
            · injection hbad with h1; exact (hneRel r h1).elim
          · intro j dst src ne hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
            · obtain ⟨i, st, hlt, hi⟩ := inv.pollAfterDeliv j dst src ne hj'
              exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
            · injection hbad with h1; exact (hneLane dst src.val h1).elim
          · intro dst src ne hge; rw [hscOth _ _ (hneLane dst src.val)] at hge
            obtain ⟨j, hj⟩ := inv.pollRecorded dst src ne hge; exact ⟨j, history_getElem?_append_old hj⟩
          · intro k dst src ne hk; rcases getElem?_append_single hk with ⟨_, hk'⟩ | ⟨_, hbad⟩
            · obtain ⟨j, hlt, hj⟩ := inv.lexitAfterPoll k dst src ne hk'
              exact ⟨j, hlt, history_getElem?_append_old hj⟩
            · injection hbad with h1; exact (hneLane dst src.val h1).elim
          · intro r t ht hge; rw [hscOth _ _ (hneLane r t)] at hge
            obtain ⟨k, hk⟩ := inv.lexitRecorded r t ht hge; exact ⟨k, history_getElem?_append_old hk⟩
          · intro m r hm; rcases getElem?_append_single hm with ⟨_, hm'⟩ | ⟨_, hbad⟩
            · intro t ht; obtain ⟨k, hlt, hk⟩ := inv.cexitAfterLexit m r hm' t ht
              exact ⟨k, hlt, history_getElem?_append_old hk⟩
            · injection hbad with _ h2; simp [ctaEntry, ctaExit] at h2
          · intro r hge
            have hge' : 2 ≤ stepCount s (waitCta r) 2 := by
              by_cases hr : r = r0
              · subst r; rw [hsc2'] at hge; omega
              · rwa [hscOth _ _ (fun e => hr (waitCta_inj e))] at hge
            obtain ⟨m, hm⟩ := inv.cexitRecorded r hge'; exact ⟨m, history_getElem?_append_old hm⟩
      · -- n = 1: ctaExit wait
        simp [k4ParentEmissions] at hget; subst hget
        cases fire with
        | wait _ _ _ _ _ old hread hcmp =>
          have hgeN : numThreads ≤ old := by change 1 * numThreads ≤ old at hcmp; omega
          have hexEq : old = exitCount numThreads s r0 := by
            have h1 := inv.exitWord r0
            simp [Machine.count?] at hread
            rw [h1] at hread; exact (Option.some.inj hread).symm
          have hleN : exitCount numThreads s r0 ≤ numThreads := by
            unfold exitCount
            exact Nat.le_trans (List.countP_le_length) (by simp)
          have hallExit : exitCount numThreads s r0 = numThreads := by omega
          have hlaneDone : ∀ t < numThreads, k4LaneLen r0 t ≤ stepCount s (waitLane r0 t) (k4LaneLen r0 t) := by
            intro t ht
            exact of_decide_eq_true (countP_range_all_true_of_eq numThreads _ hallExit t ht)
          refine ⟨hpc', inv.frame,
            fun o ho => let ⟨j, a1, a2, a3, a4, a5⟩ := inv.pendingInfo o ho
              ⟨j, a1, a2, by simp [u']; omega, history_getElem?_append_old a4, a5⟩,
            inv.pendingNodup,
            k4_jobState_noTransfer inv rfl
              ⟨_, _, rfl, fun _ h => by simp [ctaExit] at h, fun _ h => by simp [ctaExit] at h⟩
              (fun _ => rfl) (fun _ _ => rfl)
              (fun j => by simp [K4Job.sent, hscOth _ _ (hneJob j)]),
            fun r => by
              by_cases hr : r = r0
              · subst r; have := inv.entryWord r0; simpa [hsc2, hsc2'] using this
              · rw [hscOth _ _ (fun e => hr (waitCta_inj e))]; exact inv.entryWord r,
            fun r => by rw [hexit r]; exact inv.exitWord r,
            hphaseNoArr (fun r => by simp [ctaExit, Event.bump?]) (fun r => by rw [hscOth _ _ (hneRel r)]),
            hhistShape', hdelivUniq', hrelayUniq',
            ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
          · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
            · obtain ⟨i, st, hlt, hi⟩ := inv.relayWaitAfterNbi j r hj'
              exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
            · injection hbad with h1; exact (hneRel r h1).elim
          · intro r hge; rw [hscOth _ _ (hneRel r)] at hge
            obtain ⟨j, hj⟩ := inv.relayWaitRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
          · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
            · obtain ⟨i, hlt, hi⟩ := inv.relayArrAfterWait j r hj'
              exact ⟨i, hlt, history_getElem?_append_old hi⟩
            · injection hbad with h1; exact (hneRel r h1).elim
          · intro r hge; rw [hscOth _ _ (hneRel r)] at hge
            obtain ⟨j, hj⟩ := inv.relayArrRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
          · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
            · obtain ⟨i, hlt, hi⟩ := inv.relayBarAfterArr j r hj'
              exact ⟨i, hlt, history_getElem?_append_old hi⟩
            · injection hbad with h1; exact (hneRel r h1).elim
          · intro r hge; rw [hscOth _ _ (hneRel r)] at hge
            obtain ⟨j, hj⟩ := inv.relayBarRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
          · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
            · obtain ⟨i, hlt, hi⟩ := inv.relayInitAfterBar j r hj'
              exact ⟨i, hlt, history_getElem?_append_old hi⟩
            · injection hbad with h1; exact (hneRel r h1).elim
          · intro j dst src ne hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
            · obtain ⟨i, st, hlt, hi⟩ := inv.pollAfterDeliv j dst src ne hj'
              exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
            · injection hbad with h1; exact (hneLane dst src.val h1).elim
          · intro dst src ne hge; rw [hscOth _ _ (hneLane dst src.val)] at hge
            obtain ⟨j, hj⟩ := inv.pollRecorded dst src ne hge; exact ⟨j, history_getElem?_append_old hj⟩
          · intro k dst src ne hk; rcases getElem?_append_single hk with ⟨_, hk'⟩ | ⟨_, hbad⟩
            · obtain ⟨j, hlt, hj⟩ := inv.lexitAfterPoll k dst src ne hk'
              exact ⟨j, hlt, history_getElem?_append_old hj⟩
            · injection hbad with h1; exact (hneLane dst src.val h1).elim
          · intro r t ht hge; rw [hscOth _ _ (hneLane r t)] at hge
            obtain ⟨k, hk⟩ := inv.lexitRecorded r t ht hge; exact ⟨k, history_getElem?_append_old hk⟩
          · intro m r hm; rcases getElem?_append_single hm with ⟨_, hm'⟩ | ⟨rfl, hnew⟩
            · intro t ht; obtain ⟨k, hlt, hk⟩ := inv.cexitAfterLexit m r hm' t ht
              exact ⟨k, hlt, history_getElem?_append_old hk⟩
            · injection hnew with hc _; have hr := waitCta_inj hc; subst hr
              intro t ht
              obtain ⟨k, hk⟩ := inv.lexitRecorded r t ht (hlaneDone t ht)
              exact ⟨k, (List.getElem?_eq_some_iff.mp hk).1, history_getElem?_append_old hk⟩
          · intro r hge
            by_cases hr : r = r0
            · subst r; exact ⟨s.history.length, by simp [u']⟩
            · rw [hscOth _ _ (fun e => hr (waitCta_inj e))] at hge
              obtain ⟨m, hm⟩ := inv.cexitRecorded r hge; exact ⟨m, history_getElem?_append_old hm⟩
    | lane r0 t0 ht0 =>
      have hneJob : ∀ j : K4Job, j.owner ≠ waitLane r0 t0 := fun j => k4Job_owner_ne_waitLane j r0 t0
      have hneRel : ∀ r : Fin 4, relayCta r ≠ waitLane r0 t0 := fun r => hneJob (.relay r)
      have hneWait : ∀ r : Fin 4, waitCta r ≠ waitLane r0 t0 := fun r => waitCta_ne_waitLane r r0 t0
      have hscLen : (k4LaneEmissions r0 t0).length = k4LaneLen r0 t0 := k4LaneEmissions_length r0 t0
      have hscLaneSelf : stepCount s (waitLane r0 t0) (k4LaneLen r0 t0) = n := by
        simpa [hscLen] using hscA
      have hscLaneSelf' : stepCount u' (waitLane r0 t0) (k4LaneLen r0 t0) = n + 1 := by
        simpa [hscLen] using hscA'
      by_cases hpeer : t0 < 4 ∧ t0 ≠ r0.val
      · -- Peer lane (`k4LaneLen r0 t0 = 3`): [threadEntry, k4Poll r0 src0, threadExit]
        let src0 : Fin 4 := ⟨t0, hpeer.1⟩
        have hne0 : src0 ≠ r0 := fun e => hpeer.2 (congrArg Fin.val e)
        have hlen3 : k4LaneLen r0 t0 = 3 := by simp [k4LaneLen, hpeer]
        have h3 : n = 0 ∨ n = 1 ∨ n = 2 := by rw [hscLen, hlen3] at hnLt; omega
        have hsc3 : stepCount s (waitLane r0 t0) 3 = n := by simpa [hlen3] using hscLaneSelf
        have hsc3' : stepCount u' (waitLane r0 t0) 3 = n + 1 := by simpa [hlen3] using hscLaneSelf'
        rcases h3 with rfl | rfl | rfl
        · -- n = 0: threadEntry wait
          have hem0 : em = ⟨waitLane r0 t0, threadEntry perCta (waitCtaId r0) 1, .noValue⟩ := by
            simp [k4LaneEmissions, k4LaneEvents, hpeer] at hget; exact hget.symm
          subst hem0
          cases fire with
          | wait _ _ _ _ _ _ _ _ =>
            have hexit : ∀ r : Fin 4, exitCount numThreads u' r = exitCount numThreads s r := fun r =>
              countP_range_congr _ _ _ (fun t _ => by
                by_cases hsame : waitLane r t = waitLane r0 t0
                · obtain ⟨rfl, rfl⟩ := waitLane_inj hsame
                  rw [hscLaneSelf, hscLaneSelf', hlen3]; simp
                · rw [hscOth _ _ hsame])
            refine ⟨hpc', inv.frame,
              fun o ho => let ⟨j, a1, a2, a3, a4, a5⟩ := inv.pendingInfo o ho
                ⟨j, a1, a2, by simp [u']; omega, history_getElem?_append_old a4, a5⟩,
              inv.pendingNodup,
              k4_jobState_noTransfer inv rfl
                ⟨_, _, rfl, fun _ h => by simp [threadEntry] at h, fun _ h => by simp [threadEntry] at h⟩
                (fun _ => rfl) (fun _ _ => rfl)
                (fun j => by simp [K4Job.sent, hscOth _ _ (hneJob j)]),
              fun r => by rw [hscOth _ _ (hneWait r)]; exact inv.entryWord r,
              fun r => by rw [hexit r]; exact inv.exitWord r,
              hphaseNoArr (fun r => by simp [threadEntry, Event.bump?]) (fun r => by rw [hscOth _ _ (hneRel r)]),
              hhistShape', hdelivUniq', hrelayUniq',
              ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · obtain ⟨i, st, hlt, hi⟩ := inv.relayWaitAfterNbi j r hj'
                exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
              · injection hbad with h1; exact (hneRel r h1).elim
            · intro r hge; rw [hscOth _ _ (hneRel r)] at hge
              obtain ⟨j, hj⟩ := inv.relayWaitRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
            · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · obtain ⟨i, hlt, hi⟩ := inv.relayArrAfterWait j r hj'
                exact ⟨i, hlt, history_getElem?_append_old hi⟩
              · injection hbad with h1; exact (hneRel r h1).elim
            · intro r hge; rw [hscOth _ _ (hneRel r)] at hge
              obtain ⟨j, hj⟩ := inv.relayArrRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
            · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · obtain ⟨i, hlt, hi⟩ := inv.relayBarAfterArr j r hj'
                exact ⟨i, hlt, history_getElem?_append_old hi⟩
              · injection hbad with h1; exact (hneRel r h1).elim
            · intro r hge; rw [hscOth _ _ (hneRel r)] at hge
              obtain ⟨j, hj⟩ := inv.relayBarRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
            · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · obtain ⟨i, hlt, hi⟩ := inv.relayInitAfterBar j r hj'
                exact ⟨i, hlt, history_getElem?_append_old hi⟩
              · injection hbad with h1; exact (hneRel r h1).elim
            · intro j dst src ne hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · obtain ⟨i, st, hlt, hi⟩ := inv.pollAfterDeliv j dst src ne hj'
                exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
              · injection hbad with _ h2; simp [threadEntry, k4Poll] at h2
            · intro dst src ne hge
              have hge' : 2 ≤ stepCount s (waitLane dst src.val) 3 := by
                by_cases hsame : waitLane dst src.val = waitLane r0 t0
                · rw [hsame, hsc3'] at hge; omega
                · rwa [hscOth _ _ hsame] at hge
              obtain ⟨j, hj⟩ := inv.pollRecorded dst src ne hge'; exact ⟨j, history_getElem?_append_old hj⟩
            · intro k dst src ne hk; rcases getElem?_append_single hk with ⟨_, hk'⟩ | ⟨_, hbad⟩
              · obtain ⟨j, hlt, hj⟩ := inv.lexitAfterPoll k dst src ne hk'
                exact ⟨j, hlt, history_getElem?_append_old hj⟩
              · injection hbad with _ h2; simp [threadEntry, threadExit] at h2
            · intro r t ht hge
              have hge' : k4LaneLen r t ≤ stepCount s (waitLane r t) (k4LaneLen r t) := by
                by_cases hsame : waitLane r t = waitLane r0 t0
                · obtain ⟨rfl, rfl⟩ := waitLane_inj hsame; rw [hscLaneSelf', hlen3] at hge; omega
                · rwa [hscOth _ _ hsame] at hge
              obtain ⟨k, hk⟩ := inv.lexitRecorded r t ht hge'; exact ⟨k, history_getElem?_append_old hk⟩
            · intro m r hm; rcases getElem?_append_single hm with ⟨_, hm'⟩ | ⟨_, hbad⟩
              · intro t ht; obtain ⟨k, hlt, hk⟩ := inv.cexitAfterLexit m r hm' t ht
                exact ⟨k, hlt, history_getElem?_append_old hk⟩
              · injection hbad with h1; exact (hneWait r h1).elim
            · intro r hge; rw [hscOth _ _ (hneWait r)] at hge
              obtain ⟨m, hm⟩ := inv.cexitRecorded r hge; exact ⟨m, history_getElem?_append_old hm⟩
        · -- n = 1: peer lane `k4Poll r0 src0` (EQ 11 wait on signalAt r0 src0)
          have hem1 : em = ⟨waitLane r0 t0, k4Poll r0 src0, .noValue⟩ := by
            simp [k4LaneEmissions, k4LaneEvents, hpeer] at hget; exact hget.symm
          subst hem1
          cases fire with
          | wait _ _ _ _ _ old hread hcmp =>
            change old = 11 at hcmp; subst hcmp
            simp [Machine.count?] at hread
            let jPeer := jobOfPair r0 src0
            obtain ⟨hJdst, hJseg⟩ := jobOfPair_dst_seg r0 src0 hne0
            have hdelPeer : K4JobDelivered jPeer s.history := by
              by_contra hnd
              have hflEq : s.mem.cell (signalAt r0 src0) = init.cell (signalAt r0 src0) := by
                have hjs := inv.jobState jPeer
                by_cases hs : jPeer.sent s
                · have h := (hjs.2.1 hs hnd).2.1; rwa [hJdst, hJseg] at h
                · have h := (hjs.1 hs).2.2.1; rwa [hJdst, hJseg] at h
              rw [hflEq] at hread
              obtain ⟨nv, hnv, hne11⟩ := hinit.flags r0 src0 hne0
              rw [hnv] at hread; exact hne11 (Option.some.inj hread)
            obtain ⟨iDel, stDel, hiDel⟩ := hdelPeer
            have hiDelLt : iDel < s.history.length := (List.getElem?_eq_some_iff.mp hiDel).1
            have hexit : ∀ r : Fin 4, exitCount numThreads u' r = exitCount numThreads s r := fun r =>
              countP_range_congr _ _ _ (fun t _ => by
                by_cases hsame : waitLane r t = waitLane r0 t0
                · obtain ⟨rfl, rfl⟩ := waitLane_inj hsame
                  rw [hscLaneSelf, hscLaneSelf', hlen3]; simp
                · rw [hscOth _ _ hsame])
            refine ⟨hpc', inv.frame,
              fun o ho => let ⟨j, a1, a2, a3, a4, a5⟩ := inv.pendingInfo o ho
                ⟨j, a1, a2, by simp [u']; omega, history_getElem?_append_old a4, a5⟩,
              inv.pendingNodup,
              k4_jobState_noTransfer inv rfl
                ⟨_, _, rfl, fun _ h => by simp [k4Poll] at h, fun _ h => by simp [k4Poll] at h⟩
                (fun _ => rfl) (fun _ _ => rfl)
                (fun j => by simp [K4Job.sent, hscOth _ _ (hneJob j)]),
              fun r => by rw [hscOth _ _ (hneWait r)]; exact inv.entryWord r,
              fun r => by rw [hexit r]; exact inv.exitWord r,
              hphaseNoArr (fun r => by simp [k4Poll, Event.bump?]) (fun r => by rw [hscOth _ _ (hneRel r)]),
              hhistShape', hdelivUniq', hrelayUniq',
              ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · obtain ⟨i, st, hlt, hi⟩ := inv.relayWaitAfterNbi j r hj'
                exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
              · injection hbad with h1; exact (hneRel r h1).elim
            · intro r hge; rw [hscOth _ _ (hneRel r)] at hge
              obtain ⟨j, hj⟩ := inv.relayWaitRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
            · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · obtain ⟨i, hlt, hi⟩ := inv.relayArrAfterWait j r hj'
                exact ⟨i, hlt, history_getElem?_append_old hi⟩
              · injection hbad with h1; exact (hneRel r h1).elim
            · intro r hge; rw [hscOth _ _ (hneRel r)] at hge
              obtain ⟨j, hj⟩ := inv.relayArrRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
            · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · obtain ⟨i, hlt, hi⟩ := inv.relayBarAfterArr j r hj'
                exact ⟨i, hlt, history_getElem?_append_old hi⟩
              · injection hbad with h1; exact (hneRel r h1).elim
            · intro r hge; rw [hscOth _ _ (hneRel r)] at hge
              obtain ⟨j, hj⟩ := inv.relayBarRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
            · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · obtain ⟨i, hlt, hi⟩ := inv.relayInitAfterBar j r hj'
                exact ⟨i, hlt, history_getElem?_append_old hi⟩
              · injection hbad with h1; exact (hneRel r h1).elim
            · intro j dst src ne hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨rfl, hnew⟩
              · obtain ⟨i, st, hlt, hi⟩ := inv.pollAfterDeliv j dst src ne hj'
                exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
              · injection hnew with h1 _
                obtain ⟨rfl, hval⟩ := waitLane_inj h1
                have hsrc : src = src0 := Fin.ext hval
                subst hsrc
                exact ⟨iDel, stDel, hiDelLt, history_getElem?_append_old hiDel⟩
            · intro dst src ne hge
              by_cases hsame : waitLane dst src.val = waitLane r0 t0
              · obtain ⟨rfl, hval⟩ := waitLane_inj hsame
                have hsrc : src = src0 := Fin.ext hval
                subst hsrc
                exact ⟨s.history.length, by simp [u', src0]⟩
              · rw [hscOth _ _ hsame] at hge
                obtain ⟨j, hj⟩ := inv.pollRecorded dst src ne hge; exact ⟨j, history_getElem?_append_old hj⟩
            · intro k dst src ne hk; rcases getElem?_append_single hk with ⟨_, hk'⟩ | ⟨_, hbad⟩
              · obtain ⟨j, hlt, hj⟩ := inv.lexitAfterPoll k dst src ne hk'
                exact ⟨j, hlt, history_getElem?_append_old hj⟩
              · injection hbad with _ h2; simp [k4Poll, threadExit] at h2
            · intro r t ht hge
              have hge' : k4LaneLen r t ≤ stepCount s (waitLane r t) (k4LaneLen r t) := by
                by_cases hsame : waitLane r t = waitLane r0 t0
                · obtain ⟨rfl, rfl⟩ := waitLane_inj hsame; rw [hscLaneSelf', hlen3] at hge; omega
                · rwa [hscOth _ _ hsame] at hge
              obtain ⟨k, hk⟩ := inv.lexitRecorded r t ht hge'; exact ⟨k, history_getElem?_append_old hk⟩
            · intro m r hm; rcases getElem?_append_single hm with ⟨_, hm'⟩ | ⟨_, hbad⟩
              · intro t ht; obtain ⟨k, hlt, hk⟩ := inv.cexitAfterLexit m r hm' t ht
                exact ⟨k, hlt, history_getElem?_append_old hk⟩
              · injection hbad with h1; exact (hneWait r h1).elim
            · intro r hge; rw [hscOth _ _ (hneWait r)] at hge
              obtain ⟨m, hm⟩ := inv.cexitRecorded r hge; exact ⟨m, history_getElem?_append_old hm⟩
        · -- n = 2: peer lane `threadExit` bump
          have hem2 : em = ⟨waitLane r0 t0, threadExit perCta (waitCtaId r0), .noValue⟩ := by
            simp [k4LaneEmissions, k4LaneEvents, hpeer] at hget; exact hget.symm
          subst hem2
          cases fire with
          | bump _ _ old hcnt =>
            have holdEq : old = exitCount numThreads s r0 := by
              have h1 := inv.exitWord r0
              have h2 := hcnt rfl; simp [Machine.count?] at h2
              rw [h1] at h2; exact (Option.some.inj h2).symm
            subst holdEq
            have hcell : ∀ p, u'.mem.cell p =
                if p = perCta.exit (waitCtaId r0) then .of .nat (exitCount numThreads s r0 + 1)
                else s.mem.cell p := by
              intro p; simp only [u', bumpMem, k4Launch, SignalOp.apply]
              split_ifs with he
              · subst p; exact w.read_same _ _ _
              · exact w.read_other _ _ _ _ he
            have hexitSelf : exitCount numThreads u' r0 = exitCount numThreads s r0 + 1 := by
              unfold exitCount
              exact countP_range_inc_one numThreads t0 _ _ ht0
                (by rw [hscLaneSelf, hlen3]; simp) (by rw [hscLaneSelf', hlen3]; simp)
                (fun t _ hne => by
                  rw [hscOth _ _ (fun e => hne (waitLane_inj e).2)])
            have hexitOth : ∀ r : Fin 4, r ≠ r0 → exitCount numThreads u' r = exitCount numThreads s r :=
              fun r hne => countP_range_congr _ _ _ (fun t _ => by
                rw [hscOth _ _ (fun e => hne (waitLane_inj e).1)])
            obtain ⟨iPoll, hiPoll⟩ := inv.pollRecorded r0 src0 hne0 (by change 2 ≤ stepCount s (waitLane r0 t0) 3; simp [hsc3])
            have hiPollLt : iPoll < s.history.length := (List.getElem?_eq_some_iff.mp hiPoll).1
            refine ⟨hpc',
              fun p hnw => by
                rw [hcell p]
                have hne : p ≠ perCta.exit (waitCtaId r0) := fun e => hnw (Or.inr (Or.inr ⟨r0, Or.inr e⟩))
                simp [hne, inv.frame p hnw],
              fun o ho => let ⟨j, a1, a2, a3, a4, a5⟩ := inv.pendingInfo o ho
                ⟨j, a1, a2, by simp [u']; omega, history_getElem?_append_old a4, a5⟩,
              inv.pendingNodup,
              k4_jobState_noTransfer inv rfl
                ⟨_, _, rfl, fun _ h => by simp [threadExit] at h, fun _ h => by simp [threadExit] at h⟩
                (fun j => by rw [hcell]; simp [flag_ne_exit])
                (fun j b => by rw [hcell]; simp [byte_ne_exit])
                (fun j => by simp [K4Job.sent, hscOth _ _ (hneJob j)]),
              fun r => by rw [hcell, hscOth _ _ (hneWait r)]; simp [entry_ne_exit]; exact inv.entryWord r,
              fun r => by
                rw [hcell]
                by_cases hr : r = r0
                · subst r; simp [hexitSelf]
                · have hneX : perCta.exit (waitCtaId r) ≠ perCta.exit (waitCtaId r0) := fun e =>
                    hr (exit_inj e)
                  simp [hneX, hexitOth r hr, inv.exitWord r],
              hphaseNoArr (fun r => by simp [threadExit, Event.bump?, relayPhase])
                (fun r => by rw [hscOth _ _ (hneRel r)]),
              hhistShape', hdelivUniq', hrelayUniq',
              ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · obtain ⟨i, st, hlt, hi⟩ := inv.relayWaitAfterNbi j r hj'
                exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
              · injection hbad with h1; exact (hneRel r h1).elim
            · intro r hge; rw [hscOth _ _ (hneRel r)] at hge
              obtain ⟨j, hj⟩ := inv.relayWaitRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
            · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · obtain ⟨i, hlt, hi⟩ := inv.relayArrAfterWait j r hj'
                exact ⟨i, hlt, history_getElem?_append_old hi⟩
              · injection hbad with h1; exact (hneRel r h1).elim
            · intro r hge; rw [hscOth _ _ (hneRel r)] at hge
              obtain ⟨j, hj⟩ := inv.relayArrRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
            · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · obtain ⟨i, hlt, hi⟩ := inv.relayBarAfterArr j r hj'
                exact ⟨i, hlt, history_getElem?_append_old hi⟩
              · injection hbad with h1; exact (hneRel r h1).elim
            · intro r hge; rw [hscOth _ _ (hneRel r)] at hge
              obtain ⟨j, hj⟩ := inv.relayBarRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
            · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · obtain ⟨i, hlt, hi⟩ := inv.relayInitAfterBar j r hj'
                exact ⟨i, hlt, history_getElem?_append_old hi⟩
              · injection hbad with h1; exact (hneRel r h1).elim
            · intro j dst src ne hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · obtain ⟨i, st, hlt, hi⟩ := inv.pollAfterDeliv j dst src ne hj'
                exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
              · injection hbad with _ h2; simp [k4Poll, threadExit] at h2
            · intro dst src ne hge
              by_cases hsame : waitLane dst src.val = waitLane r0 t0
              · obtain ⟨rfl, hval⟩ := waitLane_inj hsame
                have hsrc : src = src0 := Fin.ext hval; subst hsrc
                exact ⟨iPoll, history_getElem?_append_old hiPoll⟩
              · rw [hscOth _ _ hsame] at hge
                obtain ⟨j, hj⟩ := inv.pollRecorded dst src ne hge; exact ⟨j, history_getElem?_append_old hj⟩
            · intro k dst src ne hk; rcases getElem?_append_single hk with ⟨_, hk'⟩ | ⟨rfl, hnew⟩
              · obtain ⟨j, hlt, hj⟩ := inv.lexitAfterPoll k dst src ne hk'
                exact ⟨j, hlt, history_getElem?_append_old hj⟩
              · injection hnew with h1 _
                obtain ⟨rfl, hval⟩ := waitLane_inj h1
                have hsrc : src = src0 := Fin.ext hval; subst hsrc
                exact ⟨iPoll, hiPollLt, history_getElem?_append_old hiPoll⟩
            · intro r t ht hge
              by_cases hsame : waitLane r t = waitLane r0 t0
              · obtain ⟨rfl, rfl⟩ := waitLane_inj hsame
                exact ⟨s.history.length, by simp [u']⟩
              · rw [hscOth _ _ hsame] at hge
                obtain ⟨k, hk⟩ := inv.lexitRecorded r t ht hge; exact ⟨k, history_getElem?_append_old hk⟩
            · intro m r hm; rcases getElem?_append_single hm with ⟨_, hm'⟩ | ⟨_, hbad⟩
              · intro t ht; obtain ⟨k, hlt, hk⟩ := inv.cexitAfterLexit m r hm' t ht
                exact ⟨k, hlt, history_getElem?_append_old hk⟩
              · injection hbad with h1; exact (hneWait r h1).elim
            · intro r hge; rw [hscOth _ _ (hneWait r)] at hge
              obtain ⟨m, hm⟩ := inv.cexitRecorded r hge; exact ⟨m, history_getElem?_append_old hm⟩
      · -- Non-peer lane (`k4LaneLen r0 t0 = 2`): [threadEntry, threadExit]
        have hlen2 : k4LaneLen r0 t0 = 2 := by simp [k4LaneLen, hpeer]
        have h2 : n = 0 ∨ n = 1 := by rw [hscLen, hlen2] at hnLt; omega
        have hnotPeerLane : ∀ (dst src : Fin 4), src ≠ dst → waitLane dst src.val ≠ waitLane r0 t0 :=
          fun dst src ne e => by
            obtain ⟨rfl, hval⟩ := waitLane_inj e
            exact hpeer ⟨hval ▸ src.isLt, fun eq => ne (Fin.ext (hval.trans eq))⟩
        rcases h2 with rfl | rfl
        · -- n = 0: threadEntry wait
          have hem0 : em = ⟨waitLane r0 t0, threadEntry perCta (waitCtaId r0) 1, .noValue⟩ := by
            simp [k4LaneEmissions, k4LaneEvents, hpeer] at hget; exact hget.symm
          subst hem0
          cases fire with
          | wait _ _ _ _ _ _ _ _ =>
            have hexit : ∀ r : Fin 4, exitCount numThreads u' r = exitCount numThreads s r := fun r =>
              countP_range_congr _ _ _ (fun t _ => by
                by_cases hsame : waitLane r t = waitLane r0 t0
                · obtain ⟨rfl, rfl⟩ := waitLane_inj hsame
                  rw [hscLaneSelf, hscLaneSelf', hlen2]; simp
                · rw [hscOth _ _ hsame])
            refine ⟨hpc', inv.frame,
              fun o ho => let ⟨j, a1, a2, a3, a4, a5⟩ := inv.pendingInfo o ho
                ⟨j, a1, a2, by simp [u']; omega, history_getElem?_append_old a4, a5⟩,
              inv.pendingNodup,
              k4_jobState_noTransfer inv rfl
                ⟨_, _, rfl, fun _ h => by simp [threadEntry] at h, fun _ h => by simp [threadEntry] at h⟩
                (fun _ => rfl) (fun _ _ => rfl)
                (fun j => by simp [K4Job.sent, hscOth _ _ (hneJob j)]),
              fun r => by rw [hscOth _ _ (hneWait r)]; exact inv.entryWord r,
              fun r => by rw [hexit r]; exact inv.exitWord r,
              hphaseNoArr (fun r => by simp [threadEntry, Event.bump?]) (fun r => by rw [hscOth _ _ (hneRel r)]),
              hhistShape', hdelivUniq', hrelayUniq',
              ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · obtain ⟨i, st, hlt, hi⟩ := inv.relayWaitAfterNbi j r hj'
                exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
              · injection hbad with h1; exact (hneRel r h1).elim
            · intro r hge; rw [hscOth _ _ (hneRel r)] at hge
              obtain ⟨j, hj⟩ := inv.relayWaitRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
            · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · obtain ⟨i, hlt, hi⟩ := inv.relayArrAfterWait j r hj'
                exact ⟨i, hlt, history_getElem?_append_old hi⟩
              · injection hbad with h1; exact (hneRel r h1).elim
            · intro r hge; rw [hscOth _ _ (hneRel r)] at hge
              obtain ⟨j, hj⟩ := inv.relayArrRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
            · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · obtain ⟨i, hlt, hi⟩ := inv.relayBarAfterArr j r hj'
                exact ⟨i, hlt, history_getElem?_append_old hi⟩
              · injection hbad with h1; exact (hneRel r h1).elim
            · intro r hge; rw [hscOth _ _ (hneRel r)] at hge
              obtain ⟨j, hj⟩ := inv.relayBarRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
            · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · obtain ⟨i, hlt, hi⟩ := inv.relayInitAfterBar j r hj'
                exact ⟨i, hlt, history_getElem?_append_old hi⟩
              · injection hbad with h1; exact (hneRel r h1).elim
            · intro j dst src ne hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · obtain ⟨i, st, hlt, hi⟩ := inv.pollAfterDeliv j dst src ne hj'
                exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
              · injection hbad with h1; exact (hnotPeerLane dst src ne h1).elim
            · intro dst src ne hge; rw [hscOth _ _ (hnotPeerLane dst src ne)] at hge
              obtain ⟨j, hj⟩ := inv.pollRecorded dst src ne hge; exact ⟨j, history_getElem?_append_old hj⟩
            · intro k dst src ne hk; rcases getElem?_append_single hk with ⟨_, hk'⟩ | ⟨_, hbad⟩
              · obtain ⟨j, hlt, hj⟩ := inv.lexitAfterPoll k dst src ne hk'
                exact ⟨j, hlt, history_getElem?_append_old hj⟩
              · injection hbad with h1; exact (hnotPeerLane dst src ne h1).elim
            · intro r t ht hge
              have hge' : k4LaneLen r t ≤ stepCount s (waitLane r t) (k4LaneLen r t) := by
                by_cases hsame : waitLane r t = waitLane r0 t0
                · obtain ⟨rfl, rfl⟩ := waitLane_inj hsame; rw [hscLaneSelf', hlen2] at hge; omega
                · rwa [hscOth _ _ hsame] at hge
              obtain ⟨k, hk⟩ := inv.lexitRecorded r t ht hge'; exact ⟨k, history_getElem?_append_old hk⟩
            · intro m r hm; rcases getElem?_append_single hm with ⟨_, hm'⟩ | ⟨_, hbad⟩
              · intro t ht; obtain ⟨k, hlt, hk⟩ := inv.cexitAfterLexit m r hm' t ht
                exact ⟨k, hlt, history_getElem?_append_old hk⟩
              · injection hbad with h1; exact (hneWait r h1).elim
            · intro r hge; rw [hscOth _ _ (hneWait r)] at hge
              obtain ⟨m, hm⟩ := inv.cexitRecorded r hge; exact ⟨m, history_getElem?_append_old hm⟩
        · -- n = 1: non-peer lane `threadExit` bump
          have hem1 : em = ⟨waitLane r0 t0, threadExit perCta (waitCtaId r0), .noValue⟩ := by
            simp [k4LaneEmissions, k4LaneEvents, hpeer] at hget; exact hget.symm
          subst hem1
          cases fire with
          | bump _ _ old hcnt =>
            have holdEq : old = exitCount numThreads s r0 := by
              have h1 := inv.exitWord r0
              have h2 := hcnt rfl; simp [Machine.count?] at h2
              rw [h1] at h2; exact (Option.some.inj h2).symm
            subst holdEq
            have hcell : ∀ p, u'.mem.cell p =
                if p = perCta.exit (waitCtaId r0) then .of .nat (exitCount numThreads s r0 + 1)
                else s.mem.cell p := by
              intro p; simp only [u', bumpMem, k4Launch, SignalOp.apply]
              split_ifs with he
              · subst p; exact w.read_same _ _ _
              · exact w.read_other _ _ _ _ he
            have hexitSelf : exitCount numThreads u' r0 = exitCount numThreads s r0 + 1 := by
              unfold exitCount
              exact countP_range_inc_one numThreads t0 _ _ ht0
                (by rw [hscLaneSelf, hlen2]; simp) (by rw [hscLaneSelf', hlen2]; simp)
                (fun t _ hne => by
                  rw [hscOth _ _ (fun e => hne (waitLane_inj e).2)])
            have hexitOth : ∀ r : Fin 4, r ≠ r0 → exitCount numThreads u' r = exitCount numThreads s r :=
              fun r hne => countP_range_congr _ _ _ (fun t _ => by
                rw [hscOth _ _ (fun e => hne (waitLane_inj e).1)])
            refine ⟨hpc',
              fun p hnw => by
                rw [hcell p]
                have hne : p ≠ perCta.exit (waitCtaId r0) := fun e => hnw (Or.inr (Or.inr ⟨r0, Or.inr e⟩))
                simp [hne, inv.frame p hnw],
              fun o ho => let ⟨j, a1, a2, a3, a4, a5⟩ := inv.pendingInfo o ho
                ⟨j, a1, a2, by simp [u']; omega, history_getElem?_append_old a4, a5⟩,
              inv.pendingNodup,
              k4_jobState_noTransfer inv rfl
                ⟨_, _, rfl, fun _ h => by simp [threadExit] at h, fun _ h => by simp [threadExit] at h⟩
                (fun j => by rw [hcell]; simp [flag_ne_exit])
                (fun j b => by rw [hcell]; simp [byte_ne_exit])
                (fun j => by simp [K4Job.sent, hscOth _ _ (hneJob j)]),
              fun r => by rw [hcell, hscOth _ _ (hneWait r)]; simp [entry_ne_exit]; exact inv.entryWord r,
              fun r => by
                rw [hcell]
                by_cases hr : r = r0
                · subst r; simp [hexitSelf]
                · have hneX : perCta.exit (waitCtaId r) ≠ perCta.exit (waitCtaId r0) := fun e =>
                    hr (exit_inj e)
                  simp [hneX, hexitOth r hr, inv.exitWord r],
              hphaseNoArr (fun r => by simp [threadExit, Event.bump?, relayPhase])
                (fun r => by rw [hscOth _ _ (hneRel r)]),
              hhistShape', hdelivUniq', hrelayUniq',
              ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · obtain ⟨i, st, hlt, hi⟩ := inv.relayWaitAfterNbi j r hj'
                exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
              · injection hbad with h1; exact (hneRel r h1).elim
            · intro r hge; rw [hscOth _ _ (hneRel r)] at hge
              obtain ⟨j, hj⟩ := inv.relayWaitRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
            · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · obtain ⟨i, hlt, hi⟩ := inv.relayArrAfterWait j r hj'
                exact ⟨i, hlt, history_getElem?_append_old hi⟩
              · injection hbad with h1; exact (hneRel r h1).elim
            · intro r hge; rw [hscOth _ _ (hneRel r)] at hge
              obtain ⟨j, hj⟩ := inv.relayArrRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
            · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · obtain ⟨i, hlt, hi⟩ := inv.relayBarAfterArr j r hj'
                exact ⟨i, hlt, history_getElem?_append_old hi⟩
              · injection hbad with h1; exact (hneRel r h1).elim
            · intro r hge; rw [hscOth _ _ (hneRel r)] at hge
              obtain ⟨j, hj⟩ := inv.relayBarRecorded r hge; exact ⟨j, history_getElem?_append_old hj⟩
            · intro j r hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · obtain ⟨i, hlt, hi⟩ := inv.relayInitAfterBar j r hj'
                exact ⟨i, hlt, history_getElem?_append_old hi⟩
              · injection hbad with h1; exact (hneRel r h1).elim
            · intro j dst src ne hj; rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · obtain ⟨i, st, hlt, hi⟩ := inv.pollAfterDeliv j dst src ne hj'
                exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
              · injection hbad with h1; exact (hnotPeerLane dst src ne h1).elim
            · intro dst src ne hge; rw [hscOth _ _ (hnotPeerLane dst src ne)] at hge
              obtain ⟨j, hj⟩ := inv.pollRecorded dst src ne hge; exact ⟨j, history_getElem?_append_old hj⟩
            · intro k dst src ne hk; rcases getElem?_append_single hk with ⟨_, hk'⟩ | ⟨_, hbad⟩
              · obtain ⟨j, hlt, hj⟩ := inv.lexitAfterPoll k dst src ne hk'
                exact ⟨j, hlt, history_getElem?_append_old hj⟩
              · injection hbad with h1; exact (hnotPeerLane dst src ne h1).elim
            · intro r t ht hge
              by_cases hsame : waitLane r t = waitLane r0 t0
              · obtain ⟨rfl, rfl⟩ := waitLane_inj hsame
                exact ⟨s.history.length, by simp [u']⟩
              · rw [hscOth _ _ hsame] at hge
                obtain ⟨k, hk⟩ := inv.lexitRecorded r t ht hge; exact ⟨k, history_getElem?_append_old hk⟩
            · intro m r hm; rcases getElem?_append_single hm with ⟨_, hm'⟩ | ⟨_, hbad⟩
              · intro t ht; obtain ⟨k, hlt, hk⟩ := inv.cexitAfterLexit m r hm' t ht
                exact ⟨k, hlt, history_getElem?_append_old hk⟩
              · injection hbad with h1; exact (hneWait r h1).elim
            · intro r hge; rw [hscOth _ _ (hneWait r)] at hge
              obtain ⟨m, hm⟩ := inv.cexitRecorded r hge; exact ⟨m, history_getElem?_append_old hm⟩

private theorem k4_step_inv {numThreads : Nat} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} (hinit : InitK4 init) {s u : Config Nat} {c : Choice}
    (inv : K4Inv numThreads reach w init s)
    (st : step (k4Launch numThreads reach w) s c u) :
    K4Inv numThreads reach w init u := by
  cases st with
  | @segment a pc seg mem atPC _ _ _ success =>
    subst seg; change some s.mem = some mem at success; cases success
    exact step_segment_inv inv atPC
  | @fire a h t k final vs atPC _ fires =>
    exact step_fire_inv hinit inv atPC fires
  | @deliver pre post o bp old queue bound _ _ _ _ _ =>
    exact step_deliver_inv inv queue bound

private theorem k4_run_inv {numThreads : Nat} (hT : 4 ≤ numThreads)
    {reach : ShmemReach} {w : CellWrites} {init : DistState} (hinit : InitK4 init)
    {sched : Schedule} {f : Config Nat}
    (run : Run (k4Launch numThreads reach w) ((k4Launch numThreads reach w).initial init) sched f) :
    K4Inv numThreads reach w init f := by
  have go : ∀ {s u : Config Nat} {cs : Schedule},
      K4Inv numThreads reach w init s →
      Run (k4Launch numThreads reach w) s cs u →
      K4Inv numThreads reach w init u := by
    intro s u cs h r
    induction r with
    | nil => exact h
    | cons st _ ih => exact ih (k4_step_inv hinit h st)
  exact go (k4_init_inv hT hinit) run

/-! ## Accessibility, non-in-flight availability, `DRF`, and `NoFault` -/

private theorem k4_event_accessible {numThreads : Nat} {reach : ShmemReach} {w : CellWrites}
    {a : Agent} {ems : List Emission} (hA : k4Emissions numThreads a = some ems)
    {em : Emission} (hem : em ∈ ems) :
    em.event.AccessibleBy (k4Launch numThreads reach w).symm em.actor := by
  intro k p m hp
  cases k4Role_of_some hA with
  | nbi r =>
    simp at hem; subst hem
    simp [k4NbiPut, Event.accesses] at hp
  | direct r =>
    simp at hem; subst hem
    simp [k4DirectPut, Event.accesses] at hp
    rcases hp with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ <;>
      simp [AccessibleAt, Accessible, k4Launch, byteAt]
  | relay r =>
    simp [k4RelayEmissions] at hem
    rcases hem with rfl | rfl | rfl | rfl
    · simp [k4Poll, Event.accesses] at hp
      rcases hp with ⟨rfl, rfl, rfl⟩; simp [AccessibleAt, Accessible, k4Launch, signalAt]
    · simp [relayArrEvent, Event.accesses, Bump.accesses, relayPhase] at hp
    · simp [relayBarEvent, Event.accesses, relayPhase] at hp
    · simp [k4RelayPut, Event.accesses] at hp
      rcases hp with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ <;>
        simp [AccessibleAt, Accessible, k4Launch, byteAt]
  | parent r =>
    simp [k4ParentEmissions] at hem
    rcases hem with rfl | rfl
    · simp [ctaEntry, Event.accesses, Bump.accesses] at hp
      rcases hp with ⟨rfl, rfl, rfl⟩
      exact ⟨rfl, trivial⟩
    · simp [ctaExit, Event.accesses] at hp
      rcases hp with ⟨rfl, rfl, rfl⟩
      exact ⟨rfl, trivial⟩
  | lane r t _ =>
    obtain ⟨ev, hev, rfl⟩ := List.mem_map.mp hem
    unfold k4LaneEvents at hev; simp only [List.mem_append, List.mem_singleton] at hev
    rcases hev with (rfl | hmid) | rfl
    · simp [threadEntry, Event.accesses] at hp
      rcases hp with ⟨rfl, rfl, rfl⟩
      exact ⟨rfl, trivial⟩
    · split at hmid
      · simp at hmid; subst hmid
        simp [k4Poll, Event.accesses] at hp
        rcases hp with ⟨rfl, rfl, rfl⟩; simp [AccessibleAt, Accessible, k4Launch, signalAt]
      · simp at hmid
    · simp [threadExit, Event.accesses, Bump.accesses] at hp
      rcases hp with ⟨rfl, rfl, rfl⟩
      exact ⟨rfl, trivial⟩

private theorem k4_trace_initiate_is_job {numThreads : Nat} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {s : Config Nat} (inv : K4Inv numThreads reach w init s)
    {a : Agent} {tr : Transfer} (hmem : (a, Event.initiate tr) ∈ s.trace) :
    ∃ j : K4Job, tr = j.transfer := by
  simp only [Machine.trace, List.mem_filterMap] at hmem
  obtain ⟨occ, hocc, hev⟩ := hmem
  obtain ⟨idx, hidx⟩ := List.getElem?_of_mem hocc
  rcases inv.histShape idx occ hidx with ⟨_, rfl, _⟩ | ⟨b, emsB, k, em, hB, _, hgb, _, rfl⟩ | ⟨_, _, _, _, rfl⟩
  · simp [Occurrence.event?] at hev
  · simp [Occurrence.event?] at hev
    obtain ⟨_, htrEq⟩ := hev
    have hemM := List.mem_of_getElem? hgb
    cases k4Role_of_some hB with
    | nbi r => simp at hemM; rw [hemM] at htrEq; cases htrEq; exact ⟨.nbi r, rfl⟩
    | direct r => simp at hemM; rw [hemM] at htrEq; cases htrEq; exact ⟨.direct r, rfl⟩
    | relay r =>
      simp [k4RelayEmissions] at hemM
      rcases hemM with rfl | rfl | rfl | rfl
      · simp [k4Poll] at htrEq
      · simp [relayArrEvent] at htrEq
      · simp [relayBarEvent] at htrEq
      · cases htrEq; exact ⟨.relay r, rfl⟩
    | parent r =>
      simp [k4ParentEmissions] at hemM
      rcases hemM with rfl | rfl <;> simp [ctaEntry, ctaExit] at htrEq
    | lane r t _ =>
      obtain ⟨ev, hevL, rfl⟩ := List.mem_map.mp hemM
      simp at htrEq; subst htrEq
      unfold k4LaneEvents at hevL; simp only [List.mem_append, List.mem_singleton] at hevL
      rcases hevL with (h1 | hmid) | h2
      · simp [threadEntry] at h1
      · split at hmid <;> simp [k4Poll] at hmid
      · simp [threadExit] at h2
  · simp [Occurrence.event?] at hev

private theorem k4_not_inFlight_of_not_dst {numThreads : Nat} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {s : Config Nat} (inv : K4Inv numThreads reach w init s)
    {p : Addr} (hnd : ∀ j : K4Job, p ∉ j.transfer.dst) :
    ¬ InFlight s.trace p := by
  rintro ⟨tr, hlt, hp⟩
  simp only [Transfer.pending] at hlt
  have hpos : 0 < s.trace.countP (fun x => decide (x.2 = .initiate tr)) := by omega
  obtain ⟨ae, hae, hdec⟩ := List.countP_pos_iff.mp hpos
  have heq : ae.2 = .initiate tr := of_decide_eq_true hdec
  obtain ⟨j, rfl⟩ := k4_trace_initiate_is_job inv (by rw [← heq]; exact hae)
  exact hnd j hp

private theorem k4_event_free {numThreads : Nat} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {s : Config Nat} (inv : K4Inv numThreads reach w init s)
    {a : Agent} {ems : List Emission} {n : Nat} {em : Emission}
    (hA : k4Emissions numThreads a = some ems)
    (hget : ems[n]? = some em)
    (hstep : n ≤ stepCount s a ems.length) :
    ∀ k p m, (k, p, m) ∈ em.event.accesses → ¬ InFlight s.trace p := by
  intro k p m hp
  cases k4Role_of_some hA with
  | nbi r =>
    have hn0 : n = 0 := by have := (List.getElem?_eq_some_iff.mp hget).1; simp at this; omega
    subst hn0; simp at hget; subst hget
    simp [k4NbiPut, Event.accesses] at hp
  | direct r =>
    have hn0 : n = 0 := by have := (List.getElem?_eq_some_iff.mp hget).1; simp at this; omega
    subst hn0; simp at hget; subst hget
    apply k4_not_inFlight_of_not_dst inv
    intro j hdst
    simp [k4DirectPut, Event.accesses] at hp
    rw [k4Job_dst_addrs] at hdst
    rcases hp with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩
    · rcases List.mem_cons.mp hdst with h | h
      · exact own_byte_not_written r 0 (by simpa [h] using k4Job_written_byte j 0)
      · simp at h; exact own_byte_not_written r 0 (by simpa [h] using k4Job_written_byte j 1)
    · rcases List.mem_cons.mp hdst with h | h
      · exact own_byte_not_written r 1 (by simpa [h] using k4Job_written_byte j 0)
      · simp at h; exact own_byte_not_written r 1 (by simpa [h] using k4Job_written_byte j 1)
  | relay r =>
    have hn4 : n = 0 ∨ n = 1 ∨ n = 2 ∨ n = 3 := by
      have := (List.getElem?_eq_some_iff.mp hget).1; simp [k4RelayEmissions] at this; omega
    rcases hn4 with rfl | rfl | rfl | rfl
    · simp [k4RelayEmissions] at hget; subst hget
      apply k4_not_inFlight_of_not_dst inv
      intro j hdst; simp [k4Poll, Event.accesses] at hp; rcases hp with ⟨_, rfl, _⟩
      rw [k4Job_dst_addrs] at hdst
      simp at hdst; rcases hdst with h | h <;> exact byte_ne_flag _ _ _ _ h.symm
    · simp [k4RelayEmissions] at hget; subst hget
      simp [relayArrEvent, Event.accesses, Bump.accesses, relayPhase] at hp
    · simp [k4RelayEmissions] at hget; subst hget
      simp [relayBarEvent, Event.accesses, relayPhase] at hp
    · simp [k4RelayEmissions] at hget; subst hget
      -- Relay put reads `byteAt r ((otherNode r)*2+b)`: only written by `k4NbiPut (otherNode r)`,
      -- which is already delivered because `stepCount s (relayCta r) 4 ≥ 3 ≥ 1`!
      obtain ⟨iW, hiW⟩ := inv.relayWaitRecorded r (by simp [k4RelayEmissions] at hstep; omega)
      obtain ⟨iNbi, stNbi, _, hiNbi⟩ := inv.relayWaitAfterNbi iW r hiW
      have hNbiDel : K4JobDelivered (.nbi (otherNode r)) s.history := ⟨iNbi, stNbi, hiNbi⟩
      obtain ⟨_, _, _, _, hiCnt, hcCnt⟩ := (inv.jobState (.nbi (otherNode r))).2.2 hNbiDel
      rintro ⟨tr, hlt, hdst⟩
      simp only [Transfer.pending] at hlt
      have hpos : 0 < s.trace.countP (fun x => decide (x.2 = .initiate tr)) := by omega
      obtain ⟨ae, hae, hdec⟩ := List.countP_pos_iff.mp hpos
      have heq : ae.2 = .initiate tr := of_decide_eq_true hdec
      obtain ⟨j, rfl⟩ := k4_trace_initiate_is_job inv (by rw [← heq]; exact hae)
      have hjEq : j = .nbi (otherNode r) := by
        simp [k4RelayPut, Event.accesses] at hp
        rw [k4Job_dst_addrs] at hdst
        simp at hdst
        rcases hp with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;> rcases hdst with h | h
        · obtain ⟨hd, hs, _⟩ := byte_pair_ne (otherNode r) r j.seg j.dst 0 0 (by simpa using h)
          exact k4Job_dst_seg_inj (hd.symm.trans (otherNode_invol r).symm) hs.symm
        · obtain ⟨hd, hs, _⟩ := byte_pair_ne (otherNode r) r j.seg j.dst 0 1 (by simpa using h)
          exact k4Job_dst_seg_inj (hd.symm.trans (otherNode_invol r).symm) hs.symm
        · obtain ⟨hd, hs, _⟩ := byte_pair_ne (otherNode r) r j.seg j.dst 1 0 (by simpa using h)
          exact k4Job_dst_seg_inj (hd.symm.trans (otherNode_invol r).symm) hs.symm
        · obtain ⟨hd, hs, _⟩ := byte_pair_ne (otherNode r) r j.seg j.dst 1 1 (by simpa using h)
          exact k4Job_dst_seg_inj (hd.symm.trans (otherNode_invol r).symm) hs.symm
      subst hjEq
      omega
  | parent r =>
    apply k4_not_inFlight_of_not_dst inv
    intro j hdst
    have hemM := List.mem_of_getElem? hget
    simp [k4ParentEmissions] at hemM
    rw [k4Job_dst_addrs] at hdst; simp at hdst
    rcases hemM with rfl | rfl
    · simp [ctaEntry, Event.accesses, Bump.accesses] at hp; rcases hp with ⟨_, rfl, _⟩
      rcases hdst with h | h <;> exact byte_ne_entry _ _ _ h.symm
    · simp [ctaExit, Event.accesses] at hp; rcases hp with ⟨_, rfl, _⟩
      rcases hdst with h | h <;> exact byte_ne_exit _ _ _ h.symm
  | lane r t _ =>
    apply k4_not_inFlight_of_not_dst inv
    intro j hdst
    obtain ⟨ev, hev, rfl⟩ := List.mem_map.mp (List.mem_of_getElem? hget)
    rw [k4Job_dst_addrs] at hdst; simp at hdst
    unfold k4LaneEvents at hev; simp only [List.mem_append, List.mem_singleton] at hev
    rcases hev with (rfl | hmid) | rfl
    · simp [threadEntry, Event.accesses] at hp; rcases hp with ⟨_, rfl, _⟩
      rcases hdst with h | h <;> exact byte_ne_entry _ _ _ h.symm
    · split at hmid
      · simp at hmid; subst hmid
        simp [k4Poll, Event.accesses] at hp; rcases hp with ⟨_, rfl, _⟩
        rcases hdst with h | h <;> exact byte_ne_flag _ _ _ _ h.symm
      · simp at hmid
    · simp [threadExit, Event.accesses, Bump.accesses] at hp; rcases hp with ⟨_, rfl, _⟩
      rcases hdst with h | h <;> exact byte_ne_exit _ _ _ h.symm

private theorem k4_no_pendingFence {numThreads : Nat} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {s : Config Nat} {a : Agent} {ems : List Emission}
    (inv : K4Inv numThreads reach w init s) (hA : k4Emissions numThreads a = some ems)
    {em : Emission} (hem : em ∈ ems) :
    ¬ PendingFence s.toMachine em := by
  rintro (⟨_, _, i, mode, _, _, _, _, _, _, atFence, _⟩ | ⟨⟨_, _, harr⟩, _⟩)
  · obtain ⟨occ, hocc, hev⟩ := Option.bind_eq_some_iff.mp atFence
    rcases inv.histShape i occ hocc with ⟨_, rfl, _⟩ | ⟨b, emsB, k, em', hB, _, hgb, _, rfl⟩ | ⟨_, _, _, _, rfl⟩
    · simp [Occurrence.event?] at hev
    · simp [Occurrence.event?] at hev
      obtain ⟨_, hfe⟩ := hev
      have hemM := List.mem_of_getElem? hgb
      cases k4Role_of_some hB with
      | nbi r => simp at hemM; rw [hemM] at hfe; cases hfe
      | direct r => simp at hemM; rw [hemM] at hfe; cases hfe
      | relay r =>
        simp [k4RelayEmissions] at hemM
        rcases hemM with rfl | rfl | rfl | rfl <;> simp [k4Poll, relayArrEvent, relayBarEvent] at hfe
      | parent r =>
        simp [k4ParentEmissions] at hemM
        rcases hemM with rfl | rfl <;> simp [ctaEntry, ctaExit] at hfe
      | lane r t _ =>
        obtain ⟨ev, hevL, rfl⟩ := List.mem_map.mp hemM
        simp at hfe; subst hfe
        unfold k4LaneEvents at hevL; simp only [List.mem_append, List.mem_singleton] at hevL
        rcases hevL with (h1 | hmid) | h2
        · simp [threadEntry] at h1
        · split at hmid <;> simp [k4Poll] at hmid
        · simp [threadExit] at h2
    · simp [Occurrence.event?] at hev
  · -- M6 (#1228): no K4 emission is a PE-barrier rendezvous arrival.
    cases k4Role_of_some hA with
    | nbi r => simp at hem; rw [hem] at harr; cases harr
    | direct r => simp at hem; rw [hem] at harr; cases harr
    | relay r =>
      simp [k4RelayEmissions] at hem
      rcases hem with rfl | rfl | rfl | rfl <;> simp [k4Poll, relayArrEvent, relayBarEvent, relayPhase] at harr
    | parent r =>
      simp [k4ParentEmissions] at hem
      rcases hem with rfl | rfl <;> simp [ctaEntry, ctaExit] at harr
    | lane r t _ =>
      obtain ⟨ev, hevL, rfl⟩ := List.mem_map.mp hem
      simp at harr; subst harr
      unfold k4LaneEvents at hevL; simp only [List.mem_append, List.mem_singleton] at hevL
      rcases hevL with (h1 | hmid) | h2
      · simp [threadEntry] at h1
      · split at hmid <;> simp [k4Poll] at hmid
      · simp [threadExit] at h2

/-- Helper: `ReadsFrom` on `signalAt j.dst j.seg` from the unique delivery of `j` to any later index `i2`. -/
private theorem k4_readsFrom_flag {numThreads : Nat} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {s : Config Nat} (inv : K4Inv numThreads reach w init s)
    {j : K4Job} {iDeliv st iWait : Nat} (hlt : iDeliv < iWait)
    (hDeliv : s.history[iDeliv]? = some (.delivered j.owner j.transfer st)) :
    ReadsFrom s.history iDeliv iWait (.word (signalAt j.dst j.seg)) := by
  refine ⟨hlt, ?_, by simp [Counter.IsBarrier]⟩
  intro k occ hlt1 _ hk kAcc mAcc hacc hwr
  rcases inv.histShape k occ hk with ⟨_, rfl, _⟩ | ⟨b, emsB, idx, em', hB, _, hgb, _, rfl⟩ | ⟨j', st', _, _, rfl⟩
  · cases kAcc <;> cases mAcc <;> simp [Occurrence.access] at hacc
  · simp only [Occurrence.access] at hacc
    have hemM := List.mem_of_getElem? hgb
    cases k4Role_of_some hB with
    | nbi r =>
      simp at hemM; subst hemM; simp [k4NbiPut, Event.accesses] at hacc
    | direct r =>
      simp at hemM; subst hemM; simp [k4DirectPut, Event.accesses] at hacc
      rcases hacc with ⟨_, he, _⟩ | ⟨_, he, _⟩ <;> exact (byte_ne_flag _ _ _ _ he.symm).elim
    | relay r =>
      simp [k4RelayEmissions] at hemM
      rcases hemM with rfl | rfl | rfl | rfl
      · simp [k4Poll, Event.accesses] at hacc; rw [hacc.1] at hwr; simp [AccessKind.writes] at hwr
      · simp [relayArrEvent, Event.accesses, Bump.accesses, relayPhase] at hacc
      · simp [relayBarEvent, Event.accesses, relayPhase] at hacc
      · simp [k4RelayPut, Event.accesses] at hacc
        rcases hacc with ⟨_, he, _⟩ | ⟨_, he, _⟩ <;> exact (byte_ne_flag _ _ _ _ he.symm).elim
    | parent r =>
      simp [k4ParentEmissions] at hemM
      rcases hemM with rfl | rfl
      · simp [ctaEntry, Event.accesses, Bump.accesses] at hacc
        exact (flag_ne_entry _ _ _ hacc.2.1).elim
      · simp [ctaExit, Event.accesses] at hacc
        exact (flag_ne_exit _ _ _ hacc.2.1).elim
    | lane r t _ =>
      obtain ⟨ev, hevL, rfl⟩ := List.mem_map.mp hemM
      unfold k4LaneEvents at hevL; simp only [List.mem_append, List.mem_singleton] at hevL
      rcases hevL with (rfl | hmid) | rfl
      · simp [threadEntry, Event.accesses] at hacc
        exact (flag_ne_entry _ _ _ hacc.2.1).elim
      · split at hmid
        · simp at hmid; subst hmid
          simp [k4Poll, Event.accesses] at hacc; rw [hacc.1] at hwr; simp [AccessKind.writes] at hwr
        · simp at hmid
      · simp [threadExit, Event.accesses, Bump.accesses] at hacc
        exact (flag_ne_exit _ _ _ hacc.2.1).elim
  · cases j' with
    | nbi r' =>
      simp [Occurrence.access, Event.accesses, Bump.accesses, K4Job.transfer, k4NbiPut] at hacc
      rcases hacc with ⟨_, he, _⟩ | ⟨_, he, _⟩ | ⟨_, he, _⟩ | ⟨_, he, _⟩ | ⟨_, he, _⟩
      · exact (byte_ne_flag _ _ _ _ he.symm).elim
      · exact (byte_ne_flag _ _ _ _ he.symm).elim
      · exact (byte_ne_flag _ _ _ _ he.symm).elim
      · exact (byte_ne_flag _ _ _ _ he.symm).elim
      · obtain ⟨hd, hs⟩ := flag_pair_ne _ _ _ _ he.symm
        have hjEq : K4Job.nbi r' = j := k4Job_dst_seg_inj hd hs
        subst hjEq; have heq := (inv.delivUnique iDeliv k (.nbi r') st st' hDeliv hk).1; omega
    | direct r' =>
      simp [Occurrence.access, Event.accesses, Bump.accesses, K4Job.transfer, k4DirectPut] at hacc
      rcases hacc with ⟨_, he, _⟩ | ⟨_, he, _⟩ | ⟨_, he, _⟩
      · exact (byte_ne_flag _ _ _ _ he.symm).elim
      · exact (byte_ne_flag _ _ _ _ he.symm).elim
      · obtain ⟨hd, hs⟩ := flag_pair_ne _ _ _ _ he.symm
        have hjEq : K4Job.direct r' = j := k4Job_dst_seg_inj hd hs
        subst hjEq; have heq := (inv.delivUnique iDeliv k (.direct r') st st' hDeliv hk).1; omega
    | relay r' =>
      simp [Occurrence.access, Event.accesses, Bump.accesses, K4Job.transfer, k4RelayPut] at hacc
      rcases hacc with ⟨_, he, _⟩ | ⟨_, he, _⟩ | ⟨_, he, _⟩
      · exact (byte_ne_flag _ _ _ _ he.symm).elim
      · exact (byte_ne_flag _ _ _ _ he.symm).elim
      · obtain ⟨hd, hs⟩ := flag_pair_ne _ _ _ _ he.symm
        have hjEq : K4Job.relay r' = j := k4Job_dst_seg_inj hd hs
        subst hjEq; have heq := (inv.delivUnique iDeliv k (.relay r') st st' hDeliv hk).1; omega

/-- Helper: classify any plain access in a reachable K4 history. -/
private theorem k4_plain_access_cases {numThreads : Nat} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {s : Config Nat} (inv : K4Inv numThreads reach w init s)
    {idx : Nat} {occ : Occurrence} {p : Addr} {k : AccessKind} {m : Mode}
    (hidx : s.history[idx]? = some occ) (hacc : occ.access p k m) (hplain : m = .plain) :
    (k = .load ∧ ¬ WrittenByK4 p) ∨
    (∃ r : Fin 4, ∃ b : Fin 2, k = .load ∧ p = byteAt r ((otherNode r).val * 2 + b.val) ∧
      occ = .issued (relayCta r) ⟨relayCta r, .initiate (k4RelayPut r), .noValue⟩) ∨
    (∃ j : K4Job, ∃ b : Fin 2, ∃ st : Nat, k = .store ∧ p = byteAt j.dst (j.seg.val * 2 + b.val) ∧
      occ = .delivered j.owner j.transfer st) := by
  subst hplain
  rcases inv.histShape idx occ hidx with ⟨_, rfl, _⟩ | ⟨a, ems, n, em, hA, _, hget, _, rfl⟩ | ⟨j, st, _, _, rfl⟩
  · cases k <;> simp [Occurrence.access] at hacc
  · simp only [Occurrence.access] at hacc
    have hemM := List.mem_of_getElem? hget
    cases k4Role_of_some hA with
    | nbi r =>
      simp at hemM; subst hemM; simp [k4NbiPut, Event.accesses] at hacc
    | direct r =>
      simp at hemM; subst hemM; simp [k4DirectPut, Event.accesses] at hacc
      rcases hacc with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · exact Or.inl ⟨rfl, by simpa using own_byte_not_written r 0⟩
      · exact Or.inl ⟨rfl, by simpa using own_byte_not_written r 1⟩
    | relay r =>
      simp [k4RelayEmissions] at hemM
      rcases hemM with rfl | rfl | rfl | rfl
      · simp [k4Poll, Event.accesses] at hacc
      · simp [relayArrEvent, Event.accesses, Bump.accesses, relayPhase] at hacc
      · simp [relayBarEvent, Event.accesses, relayPhase] at hacc
      · simp [k4RelayPut, Event.accesses] at hacc
        rcases hacc with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · exact Or.inr (Or.inl ⟨r, 0, rfl, by simp, rfl⟩)
        · exact Or.inr (Or.inl ⟨r, 1, rfl, rfl, rfl⟩)
    | parent r =>
      simp [k4ParentEmissions] at hemM
      rcases hemM with rfl | rfl
      · simp [ctaEntry, Event.accesses, Bump.accesses] at hacc
      · simp [ctaExit, Event.accesses] at hacc
    | lane r t _ =>
      obtain ⟨ev, hev, rfl⟩ := List.mem_map.mp hemM
      unfold k4LaneEvents at hev; simp only [List.mem_append, List.mem_singleton] at hev
      rcases hev with (rfl | hmid) | rfl
      · simp [threadEntry, Event.accesses] at hacc
      · split at hmid
        · simp at hmid; subst hmid; simp [k4Poll, Event.accesses] at hacc
        · simp at hmid
      · simp [threadExit, Event.accesses, Bump.accesses] at hacc
  · cases j with
    | nbi r =>
      simp [Occurrence.access, Event.accesses, Bump.accesses, K4Job.transfer, k4NbiPut] at hacc
      rcases hacc with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · exact Or.inr (Or.inr ⟨.nbi r, 0, st, rfl, by simp [K4Job.dst, K4Job.seg], rfl⟩)
      · exact Or.inr (Or.inr ⟨.nbi r, 1, st, rfl, rfl, rfl⟩)
      · exact Or.inl ⟨rfl, by simpa using own_byte_not_written r 0⟩
      · exact Or.inl ⟨rfl, by simpa using own_byte_not_written r 1⟩
    | direct r =>
      simp [Occurrence.access, Event.accesses, Bump.accesses, K4Job.transfer, k4DirectPut] at hacc
      rcases hacc with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · exact Or.inr (Or.inr ⟨.direct r, 0, st, rfl, by simp [K4Job.dst, K4Job.seg], rfl⟩)
      · exact Or.inr (Or.inr ⟨.direct r, 1, st, rfl, rfl, rfl⟩)
    | relay r =>
      simp [Occurrence.access, Event.accesses, Bump.accesses, K4Job.transfer, k4RelayPut] at hacc
      rcases hacc with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · exact Or.inr (Or.inr ⟨.relay r, 0, st, rfl, by simp [K4Job.dst, K4Job.seg], rfl⟩)
      · exact Or.inr (Or.inr ⟨.relay r, 1, st, rfl, rfl, rfl⟩)

/-- Data-race freedom for the full K4 launch across ALL schedules and both `.global` and `.ownRank` reach. -/
theorem k4_drf (numThreads : Nat) (hT : 4 ≤ numThreads)
    (reach : ShmemReach) (w : CellWrites) (init : DistState) (hinit : InitK4 init) :
    DRF (k4Launch numThreads reach w) init := by
  intro sched f run race
  obtain ⟨i, j, ox, oy, p, kx, ky, mx, my, hlt, hi, hj, hax, hay, hwr, hnotAt, hnotHB⟩ := race
  have inv := k4_run_inv hT hinit run
  have hpxOrPy : mx = .plain ∨ my = .plain := by
    by_contra hneither
    push Not at hneither
    obtain ⟨hmxNe, hmyNe⟩ := hneither
    have hnonPlain : ∀ {idx : Nat} {occ : Occurrence} {k : AccessKind} {m : Mode},
        f.history[idx]? = some occ → occ.access p k m → m ≠ .plain →
        (∃ dst src : Fin 4, ∃ o, p = signalAt dst src ∧ m = .shmem o) ∨
        (∃ r : Fin 4, ∃ o, (p = perCta.entry (waitCtaId r) ∨ p = perCta.exit (waitCtaId r)) ∧
          occ.owner.rankOf = r.val ∧ m = .atomic .gpu o) := by
      intro idx occ k m hidx hacc hne
      rcases inv.histShape idx occ hidx with ⟨_, rfl, _⟩ | ⟨a, ems, n, em, hA, _, hget, _, rfl⟩ | ⟨job, st, _, _, rfl⟩
      · cases k <;> cases m <;> simp [Occurrence.access] at hacc
      · simp only [Occurrence.access] at hacc
        have hemM := List.mem_of_getElem? hget
        cases k4Role_of_some hA with
        | nbi r => simp at hemM; subst hemM; simp [k4NbiPut, Event.accesses] at hacc
        | direct r =>
          simp at hemM; subst hemM; simp [k4DirectPut, Event.accesses] at hacc
          rcases hacc with ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ <;> exact (hne rfl).elim
        | relay r =>
          simp [k4RelayEmissions] at hemM
          rcases hemM with rfl | rfl | rfl | rfl
          · simp [k4Poll, Event.accesses] at hacc; rcases hacc with ⟨_, rfl, rfl⟩
            exact Or.inl ⟨r, otherNode r, .acquire, rfl, rfl⟩
          · simp [relayArrEvent, Event.accesses, Bump.accesses, relayPhase] at hacc
          · simp [relayBarEvent, Event.accesses, relayPhase] at hacc
          · simp [k4RelayPut, Event.accesses] at hacc
            rcases hacc with ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ <;> exact (hne rfl).elim
        | parent r =>
          simp [k4ParentEmissions] at hemM
          rcases hemM with rfl | rfl
          · simp [ctaEntry, Event.accesses, Bump.accesses] at hacc; rcases hacc with ⟨_, rfl, rfl⟩
            exact Or.inr ⟨r, .release, Or.inl rfl, by simp [Occurrence.owner, waitCta, waitCtaId, Waiting.cta, Agent.rankOf], rfl⟩
          · simp [ctaExit, Event.accesses] at hacc; rcases hacc with ⟨_, rfl, rfl⟩
            exact Or.inr ⟨r, .acquire, Or.inr rfl, by simp [Occurrence.owner, waitCta, waitCtaId, Waiting.cta, Agent.rankOf], rfl⟩
        | lane r t _ =>
          obtain ⟨ev, hev, rfl⟩ := List.mem_map.mp hemM
          unfold k4LaneEvents at hev; simp only [List.mem_append, List.mem_singleton] at hev
          rcases hev with (rfl | hmid) | rfl
          · simp [threadEntry, Event.accesses] at hacc; rcases hacc with ⟨_, rfl, rfl⟩
            exact Or.inr ⟨r, .acquire, Or.inl rfl, by simp [Occurrence.owner, waitLane, Waiting.laneActor, Waiting.cta, Agent.rankOf], rfl⟩
          · split at hmid
            · rename_i hp; simp at hmid; subst hmid
              simp [k4Poll, Event.accesses] at hacc; rcases hacc with ⟨_, rfl, rfl⟩
              exact Or.inl ⟨r, ⟨t, hp.1⟩, .acquire, rfl, rfl⟩
            · simp at hmid
          · simp [threadExit, Event.accesses, Bump.accesses] at hacc; rcases hacc with ⟨_, rfl, rfl⟩
            exact Or.inr ⟨r, .release, Or.inr rfl, by simp [Occurrence.owner, waitLane, Waiting.laneActor, Waiting.cta, Agent.rankOf], rfl⟩
      · cases job with
        | nbi r =>
          simp [Occurrence.access, Event.accesses, Bump.accesses, K4Job.transfer, k4NbiPut] at hacc
          rcases hacc with ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, rfl, rfl⟩
          · exact (hne rfl).elim
          · exact (hne rfl).elim
          · exact (hne rfl).elim
          · exact (hne rfl).elim
          · exact Or.inl ⟨otherNode r, r, .release, rfl, rfl⟩
        | direct r =>
          simp [Occurrence.access, Event.accesses, Bump.accesses, K4Job.transfer, k4DirectPut] at hacc
          rcases hacc with ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, rfl, rfl⟩
          · exact (hne rfl).elim
          · exact (hne rfl).elim
          · exact Or.inl ⟨intraPeer r, r, .release, rfl, rfl⟩
        | relay r =>
          simp [Occurrence.access, Event.accesses, Bump.accesses, K4Job.transfer, k4RelayPut] at hacc
          rcases hacc with ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, rfl, rfl⟩
          · exact (hne rfl).elim
          · exact (hne rfl).elim
          · exact Or.inl ⟨intraPeer r, otherNode r, .release, rfl, rfl⟩
    rcases hnonPlain hi hax hmxNe with ⟨d1, s1, o1, rfl, rfl⟩ | ⟨r1, o1, hp1, hr1, rfl⟩ <;>
      rcases hnonPlain hj hay hmyNe with ⟨d2, s2, o2, hp2, rfl⟩ | ⟨r2, o2, hp2, hr2, rfl⟩
    · exact hnotAt trivial
    · rcases hp2 with hp2 | hp2
      · exact flag_ne_entry d1 s1 r2 hp2
      · exact flag_ne_exit d1 s1 r2 hp2
    · rcases hp1 with hp1 | hp1
      · exact flag_ne_entry d2 s2 r1 (hp2.symm.trans hp1)
      · exact flag_ne_exit d2 s2 r1 (hp2.symm.trans hp1)
    · have hrEq : r1 = r2 := by
        rcases hp1 with hp1 | hp1 <;> rcases hp2 with hp2 | hp2
        · exact entry_inj (hp1.symm.trans hp2)
        · exact (entry_ne_exit r1 r2 (hp1.symm.trans hp2)).elim
        · exact (entry_ne_exit r2 r1 (hp2.symm.trans hp1)).elim
        · exact exit_inj (hp1.symm.trans hp2)
      subst hrEq
      exact hnotAt ⟨by simp [Scope.covers, hr1, hr2], by simp [Scope.covers, hr1, hr2]⟩
  have hbothPlain : mx = .plain ∧ my = .plain := by
    have noAtomicOnByte : ∀ {idx : Nat} {occ : Occurrence} {k : AccessKind} {m : Mode}
        {r : Fin 4} {seg : Fin 4} {b : Fin 2},
        f.history[idx]? = some occ → occ.access (byteAt r (seg.val * 2 + b.val)) k m → m = .plain := by
      intro idx occ k m r seg b hidx hacc
      rcases inv.histShape idx occ hidx with ⟨_, rfl, _⟩ | ⟨a, ems, n, em, hA, _, hget, _, rfl⟩ | ⟨job, st, _, _, rfl⟩
      · cases k <;> cases m <;> simp [Occurrence.access] at hacc
      · simp only [Occurrence.access] at hacc
        have hemM := List.mem_of_getElem? hget
        cases k4Role_of_some hA with
        | nbi r' =>
          simp at hemM; subst hemM; simp [k4NbiPut, Event.accesses] at hacc
        | direct r' =>
          simp at hemM; subst hemM; simp [k4DirectPut, Event.accesses] at hacc
          rcases hacc with ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ <;> rfl
        | relay r' =>
          simp [k4RelayEmissions] at hemM
          rcases hemM with rfl | rfl | rfl | rfl
          · simp [k4Poll, Event.accesses] at hacc; exact (byte_ne_flag _ _ _ _ hacc.2.1).elim
          · simp [relayArrEvent, Event.accesses, Bump.accesses, relayPhase] at hacc
          · simp [relayBarEvent, Event.accesses, relayPhase] at hacc
          · simp [k4RelayPut, Event.accesses] at hacc
            rcases hacc with ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ <;> rfl
        | parent r' =>
          simp [k4ParentEmissions] at hemM
          rcases hemM with rfl | rfl
          · simp [ctaEntry, Event.accesses, Bump.accesses] at hacc
            exact (byte_ne_entry _ _ _ hacc.2.1).elim
          · simp [ctaExit, Event.accesses] at hacc
            exact (byte_ne_exit _ _ _ hacc.2.1).elim
        | lane r' t' _ =>
          obtain ⟨ev, hev, rfl⟩ := List.mem_map.mp hemM
          unfold k4LaneEvents at hev; simp only [List.mem_append, List.mem_singleton] at hev
          rcases hev with (rfl | hmid) | rfl
          · simp [threadEntry, Event.accesses] at hacc
            exact (byte_ne_entry _ _ _ hacc.2.1).elim
          · split at hmid
            · simp at hmid; subst hmid
              simp [k4Poll, Event.accesses] at hacc
              exact (byte_ne_flag _ _ _ _ hacc.2.1).elim
            · simp at hmid
          · simp [threadExit, Event.accesses, Bump.accesses] at hacc
            exact (byte_ne_exit _ _ _ hacc.2.1).elim
      · cases job with
        | nbi r' =>
          simp [Occurrence.access, Event.accesses, Bump.accesses, K4Job.transfer, k4NbiPut] at hacc
          rcases hacc with ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, he, _⟩
          · rfl
          · rfl
          · rfl
          · rfl
          · exact (byte_ne_flag _ _ _ _ he).elim
        | direct r' =>
          simp [Occurrence.access, Event.accesses, Bump.accesses, K4Job.transfer, k4DirectPut] at hacc
          rcases hacc with ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, he, _⟩
          · rfl
          · rfl
          · exact (byte_ne_flag _ _ _ _ he).elim
        | relay r' =>
          simp [Occurrence.access, Event.accesses, Bump.accesses, K4Job.transfer, k4RelayPut] at hacc
          rcases hacc with ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, he, _⟩
          · rfl
          · rfl
          · exact (byte_ne_flag _ _ _ _ he).elim
    have plainIsByte : ∀ {idx : Nat} {occ : Occurrence} {k : AccessKind},
        f.history[idx]? = some occ → occ.access p k .plain →
        ∃ (r seg : Fin 4) (b : Fin 2), p = byteAt r (seg.val * 2 + b.val) := by
      intro idx occ k hidx hacc
      rcases inv.histShape idx occ hidx with ⟨_, rfl, _⟩ | ⟨a, ems, n, em, hA, _, hget, _, rfl⟩ | ⟨job, st, _, _, rfl⟩
      · cases k <;> simp [Occurrence.access] at hacc
      · simp only [Occurrence.access] at hacc
        have hemM := List.mem_of_getElem? hget
        cases k4Role_of_some hA with
        | nbi r =>
          simp at hemM; subst hemM; simp [k4NbiPut, Event.accesses] at hacc
        | direct r =>
          simp at hemM; subst hemM; simp [k4DirectPut, Event.accesses] at hacc
          rcases hacc with ⟨_, rfl⟩ | ⟨_, rfl⟩
          · exact ⟨r, r, 0, by simp⟩
          · exact ⟨r, r, 1, rfl⟩
        | relay r =>
          simp [k4RelayEmissions] at hemM
          rcases hemM with rfl | rfl | rfl | rfl
          · simp [k4Poll, Event.accesses] at hacc
          · simp [relayArrEvent, Event.accesses, Bump.accesses, relayPhase] at hacc
          · simp [relayBarEvent, Event.accesses, relayPhase] at hacc
          · simp [k4RelayPut, Event.accesses] at hacc
            rcases hacc with ⟨_, rfl⟩ | ⟨_, rfl⟩
            · exact ⟨r, otherNode r, 0, by simp⟩
            · exact ⟨r, otherNode r, 1, rfl⟩
        | parent r =>
          simp [k4ParentEmissions] at hemM
          rcases hemM with rfl | rfl <;> simp [ctaEntry, ctaExit, Event.accesses, Bump.accesses] at hacc
        | lane r t _ =>
          obtain ⟨ev, hev, rfl⟩ := List.mem_map.mp hemM
          unfold k4LaneEvents at hev; simp only [List.mem_append, List.mem_singleton] at hev
          rcases hev with (rfl | hmid) | rfl
          · simp [threadEntry, Event.accesses] at hacc
          · split at hmid
            · simp at hmid; subst hmid; simp [k4Poll, Event.accesses] at hacc
            · simp at hmid
          · simp [threadExit, Event.accesses, Bump.accesses] at hacc
      · cases job with
        | nbi r' =>
          simp [Occurrence.access, Event.accesses, Bump.accesses, K4Job.transfer, k4NbiPut] at hacc
          rcases hacc with ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩
          · exact ⟨otherNode r', r', 0, by simp⟩
          · exact ⟨otherNode r', r', 1, rfl⟩
          · exact ⟨r', r', 0, by simp⟩
          · exact ⟨r', r', 1, rfl⟩
        | direct r' =>
          simp [Occurrence.access, Event.accesses, Bump.accesses, K4Job.transfer, k4DirectPut] at hacc
          rcases hacc with ⟨_, rfl⟩ | ⟨_, rfl⟩
          · exact ⟨intraPeer r', r', 0, by simp⟩
          · exact ⟨intraPeer r', r', 1, rfl⟩
        | relay r' =>
          simp [Occurrence.access, Event.accesses, Bump.accesses, K4Job.transfer, k4RelayPut] at hacc
          rcases hacc with ⟨_, rfl⟩ | ⟨_, rfl⟩
          · exact ⟨intraPeer r', otherNode r', 0, by simp⟩
          · exact ⟨intraPeer r', otherNode r', 1, rfl⟩
    rcases hpxOrPy with rfl | rfl
    · obtain ⟨r, seg, b, rfl⟩ := plainIsByte hi hax
      exact ⟨rfl, noAtomicOnByte hj hay⟩
    · obtain ⟨r, seg, b, rfl⟩ := plainIsByte hj hay
      exact ⟨noAtomicOnByte hi hax, rfl⟩
  obtain ⟨rfl, rfl⟩ := hbothPlain
  rcases k4_plain_access_cases inv hi hax rfl with ⟨rfl, hnw⟩ | ⟨r1, b1, rfl, rfl, rfl⟩ | ⟨j1, b1, st1, rfl, rfl, rfl⟩
  · rcases k4_plain_access_cases inv hj hay rfl with ⟨rfl, _⟩ | ⟨_, _, rfl, _, _⟩ | ⟨j2, b2, _, rfl, hp, _⟩
    · simp [AccessKind.writes] at hwr
    · simp [AccessKind.writes] at hwr
    · exact (hnw (hp ▸ k4Job_written_byte j2 b2)).elim
  · rcases k4_plain_access_cases inv hj hay rfl with ⟨rfl, _⟩ | ⟨_, _, rfl, _, _⟩ | ⟨j2, b2, st2, rfl, hp, rfl⟩
    · simp [AccessKind.writes] at hwr
    · simp [AccessKind.writes] at hwr
    · obtain ⟨hd, hs, _⟩ := byte_pair_ne (otherNode r1) r1 j2.seg j2.dst b1 b2 hp
      have hjEq : j2 = .nbi (otherNode r1) :=
        k4Job_dst_seg_inj (hd.symm.trans (otherNode_invol r1).symm) hs.symm
      subst hjEq
      obtain ⟨iBar, hBarLt, hiBar⟩ := inv.relayInitAfterBar i r1 hi
      obtain ⟨iArr, hArrLt, hiArr⟩ := inv.relayBarAfterArr iBar r1 hiBar
      obtain ⟨iW, hWLt, hiW⟩ := inv.relayArrAfterWait iArr r1 hiArr
      obtain ⟨iNbi, stNbi, hNbiLt, hiNbi⟩ := inv.relayWaitAfterNbi iW r1 hiW
      have heq := (inv.delivUnique iNbi j (.nbi (otherNode r1)) stNbi st2 hiNbi hj).1
      omega
  · rcases k4_plain_access_cases inv hj hay rfl with ⟨rfl, hnw⟩ | ⟨r2, b2, rfl, hp, rfl⟩ | ⟨j2, b2, st2, rfl, hp, rfl⟩
    · exact (hnw (k4Job_written_byte j1 b1)).elim
    · -- Write by `j1` (must be `.nbi (otherNode r2)`) at `i`, read by `relayCta r2` at `j`!
      obtain ⟨hd, hs, _⟩ := byte_pair_ne j1.seg j1.dst (otherNode r2) r2 b1 b2 hp
      have hjEq : j1 = .nbi (otherNode r2) :=
        k4Job_dst_seg_inj (hd.trans (otherNode_invol r2).symm) hs
      subst hjEq
      obtain ⟨iBar, hBarLt, hiBar⟩ := inv.relayInitAfterBar j r2 hj
      obtain ⟨iArr, hArrLt, hiArr⟩ := inv.relayBarAfterArr iBar r2 hiBar
      obtain ⟨iW, hWLt, hiW⟩ := inv.relayArrAfterWait iArr r2 hiArr
      obtain ⟨iNbi, stNbi, hNbiLt, hiNbi⟩ := inv.relayWaitAfterNbi iW r2 hiW
      have hiEq : iNbi = i := (inv.delivUnique iNbi i (.nbi (otherNode r2)) stNbi st1 hiNbi hi).1
      subst hiEq
      have hRF : ReadsFrom f.history iNbi iW (.word (signalAt r2 (otherNode r2))) := by
        simpa [K4Job.dst, K4Job.seg, otherNode_invol] using
          k4_readsFrom_flag inv (j := .nbi (otherNode r2)) hNbiLt hi
      have hSync : SyncEdge reach (byteAt r2 ((otherNode r2).val * 2 + b2.val))
          (nbiCta (otherNode r2), Event.complete (k4NbiPut (otherNode r2)))
          (relayThread0 r2, k4Poll r2 (otherNode r2)) := by
        refine ⟨.word (signalAt r2 (otherNode r2)), .shmem .release, .shmem .acquire, ?_, ?_, ?_⟩
        · simp [Event.releaseOf?, k4NbiPut, otherNode_invol]
        · simp [Event.acquireOf?, k4Poll]
        · refine ⟨rfl, rfl, Or.inr ?_⟩
          simp [byteAt, relayThread0, relayCtaId, Agent.rankOf]
      have hbDW : HB (k4Launch numThreads reach w) f.history (byteAt r2 ((otherNode r2).val * 2 + b2.val)) iNbi iW :=
        SyncEdge.hb_of_readsFrom (m := .shmem .release) hSync
          (by rw [hi]; rfl) (by rw [hiW]; rfl)
          (by simp [Event.releaseOf?, k4NbiPut, otherNode_invol]) hRF
      have hbWI : HB (k4Launch numThreads reach w) f.history (byteAt r2 ((otherNode r2).val * 2 + b2.val)) iW j :=
        .single ⟨_, _, hiW, hj, by omega, Or.inl ⟨relayCta r2, rfl, rfl⟩⟩
      exact hnotHB (by simpa [hp] using hbDW.trans hbWI)
    · obtain ⟨hd, hs, _⟩ := byte_pair_ne j1.seg j1.dst j2.seg j2.dst b1 b2 hp
      have hjEq : j1 = j2 := k4Job_dst_seg_inj hd hs
      subst hjEq
      have heq := (inv.delivUnique i j j1 st1 st2 hi hj).1
      omega

/-- No-fault safety for the full K4 launch across ALL schedules. -/
theorem k4_noFault (numThreads : Nat) (hT : 4 ≤ numThreads)
    (reach : ShmemReach) (w : CellWrites) (init : DistState) (hinit : InitK4 init) :
    ∀ sched f, Run (k4Launch numThreads reach w) ((k4Launch numThreads reach w).initial init) sched f →
      ¬ Fault (k4Launch numThreads reach w) f := by
  intro sched f run hfault
  have inv := k4_run_inv hT hinit run
  let l := k4Launch numThreads reach w
  rcases hfault with ⟨a, cursor, hatPC, hnostep, hnotBlocked⟩ | ⟨o, hoMem, hpf⟩
  · cases cursor with
    | ready pc =>
      exact hnostep ⟨_, step.segment (l := l) (s := f) (a := a) (pc := pc) (mem := f.mem)
        hatPC rfl rfl (by simp [l, k4Launch]) rfl⟩
    | waiting h tail cont =>
      have haSome : ∃ ems, k4Emissions numThreads a = some ems := by
        have hsh := inv.pcShape a
        cases he : k4Emissions numThreads a with
        | none => rw [he] at hsh; rw [hsh] at hatPC; cases hatPC
        | some ems => exact ⟨ems, rfl⟩
      obtain ⟨ems, hA⟩ := haSome
      have hshA := inv.pcShape a; rw [hA, hatPC] at hshA
      obtain ⟨rfl, n, hnLt, em', hget, hEq, rfl⟩ := hshA
      subst h
      have hscA : stepCount f a ems.length = n := by simp [stepCount, hatPC]
      have hemMem : em' ∈ ems := List.mem_of_getElem? hget
      have hacc : em'.event.AccessibleBy l.symm em'.actor := k4_event_accessible hA hemMem
      have hfree : ∀ k p m, (k, p, m) ∈ em'.event.accesses → ¬ InFlight f.trace p :=
        k4_event_free inv hA hget (by omega)
      have hord : ¬ PendingFence f.toMachine em' := k4_no_pendingFence inv hA hemMem
      have hown : ∀ x ∈ [em'], x.actor.within a := fun x hx => by
        simp at hx; subst hx; exact (k4_actor_within hA hemMem).1
      have hblockedOfWait : ∀ (p : Addr) (cmp : Cmp) (target : Nat) (mode : Mode) (old : Nat),
          em'.data = .noValue → em'.event = .wait (.word p) cmp target mode →
          (f.mem.cell p).readAs .nat = some old → False := by
        intro p cmp target mode old hdata hevEq hread
        have hemEq : em' = ⟨em'.actor, .wait (.word p) cmp target mode, .noValue⟩ := by
          cases em'; simp at hdata hevEq; subst hdata; subst hevEq; rfl
        by_cases henab : cmp.holds old target
        · exact hnostep ⟨_, step.fire (l := l) hatPC hown
            (.cons hacc hfree hord (hemEq.symm ▸ Fire.wait (l := l) em'.actor (.word p) cmp target mode old
              (by simpa [Machine.count?] using hread) henab) (.nil _))⟩
        · apply hnotBlocked
          refine ⟨hown, [], em', [], f.toMachine, [], rfl, .nil _, ?_⟩
          exact ⟨hacc, hfree, Or.inr ⟨.word p, cmp, target, mode, old, hdata, hevEq,
            by simpa [Machine.count?] using hread, henab⟩⟩
      cases k4Role_of_some hA with
      | nbi r =>
        have hn0 : n = 0 := by simp at hnLt; omega
        subst hn0; simp at hget; subst hget
        exact hnostep ⟨_, step.fire hatPC hown
          (.cons hacc hfree hord (Fire.initiate (nbiCta r) (k4NbiPut r) rfl) (.nil _))⟩
      | direct r =>
        have hn0 : n = 0 := by simp at hnLt; omega
        subst hn0; simp at hget; subst hget
        exact hnostep ⟨_, step.fire hatPC hown
          (.cons hacc hfree hord (Fire.initiate (directCta r) (k4DirectPut r) rfl) (.nil _))⟩
      | relay r =>
        have hn4 : n = 0 ∨ n = 1 ∨ n = 2 ∨ n = 3 := by simp [k4RelayEmissions] at hnLt; omega
        rcases hn4 with rfl | rfl | rfl | rfl
        · simp [k4RelayEmissions] at hget; subst hget
          have hreadNat : ∃ old : Nat, (f.mem.cell (signalAt r (otherNode r))).readAs .nat = some old := by
            by_cases hd : K4JobDelivered (.nbi (otherNode r)) f.history
            · have hfl := (inv.jobState (.nbi (otherNode r))).2.2 hd |>.2.2.1
              simp only [K4Job.dst, K4Job.seg, otherNode_invol] at hfl
              exact ⟨11, by rw [hfl]; rfl⟩
            · obtain ⟨n0, hn0, _⟩ := hinit.flags r (otherNode r) (otherNode_ne r)
              by_cases hs : (K4Job.nbi (otherNode r)).sent f
              · have hfl := (inv.jobState (.nbi (otherNode r))).2.1 hs hd |>.2.1
                simp only [K4Job.dst, K4Job.seg, otherNode_invol] at hfl
                exact ⟨n0, by rw [hfl]; exact hn0⟩
              · have hfl := (inv.jobState (.nbi (otherNode r))).1 hs |>.2.2.1
                simp only [K4Job.dst, K4Job.seg, otherNode_invol] at hfl
                exact ⟨n0, by rw [hfl]; exact hn0⟩
          obtain ⟨old, hread⟩ := hreadNat
          exact hblockedOfWait _ _ _ _ old rfl rfl hread
        · simp [k4RelayEmissions] at hget; subst hget
          exact hnostep ⟨_, step.fire hatPC hown
            (.cons hacc hfree hord (Fire.bump (relayCta r) _
              (Counter.value l.initialCount f.trace (relayPhase r)) (fun _ => rfl)) (.nil _))⟩
        · simp [k4RelayEmissions] at hget; subst hget
          have hp := inv.phaseCount r; simp [k4RelayEmissions] at hscA; rw [hscA] at hp
          exact hnostep ⟨_, step.fire hatPC hown
            (.cons hacc hfree hord (Fire.wait (l := l) (relayCta r) _ _ _ _ 1
              (by simp [Machine.count?, relayPhase]; exact hp) (Nat.le_refl _)) (.nil _))⟩
        · simp [k4RelayEmissions] at hget; subst hget
          exact hnostep ⟨_, step.fire hatPC hown
            (.cons hacc hfree hord (Fire.initiate (relayCta r) (k4RelayPut r) rfl) (.nil _))⟩
      | parent r =>
        have hn2 : n = 0 ∨ n = 1 := by simp [k4ParentEmissions] at hnLt; omega
        rcases hn2 with rfl | rfl
        · simp [k4ParentEmissions] at hget; subst hget
          have hread := inv.entryWord r
          exact hnostep ⟨_, step.fire hatPC hown
            (.cons hacc hfree hord
              (Fire.bump (waitCta r) _ _ (fun _ => by simpa [Machine.count?, ctaEntry] using hread)) (.nil _))⟩
        · simp [k4ParentEmissions] at hget; subst hget
          exact hblockedOfWait _ _ _ _ _ rfl rfl (inv.exitWord r)
      | lane r t _ =>
        obtain ⟨ev, hev, rfl⟩ := List.mem_map.mp hemMem
        unfold k4LaneEvents at hev; simp only [List.mem_append, List.mem_singleton] at hev
        rcases hev with (rfl | hmid) | rfl
        · exact hblockedOfWait _ _ _ _ _ rfl rfl (inv.entryWord r)
        · split at hmid
          · rename_i hp; simp at hmid; subst hmid
            let src : Fin 4 := ⟨t, hp.1⟩
            have hne : src ≠ r := fun e => hp.2 (congrArg Fin.val e)
            let jPeer := jobOfPair r src
            obtain ⟨hJdst, hJseg⟩ := jobOfPair_dst_seg r src hne
            have hreadNat : ∃ old : Nat, (f.mem.cell (signalAt r src)).readAs .nat = some old := by
              by_cases hd : K4JobDelivered jPeer f.history
              · have hfl := (inv.jobState jPeer).2.2 hd |>.2.2.1
                rw [hJdst, hJseg] at hfl; exact ⟨11, by rw [hfl]; rfl⟩
              · obtain ⟨n0, hn0, _⟩ := hinit.flags r src hne
                by_cases hs : jPeer.sent f
                · have hfl := (inv.jobState jPeer).2.1 hs hd |>.2.1
                  rw [hJdst, hJseg] at hfl; exact ⟨n0, by rw [hfl]; exact hn0⟩
                · have hfl := (inv.jobState jPeer).1 hs |>.2.2.1
                  rw [hJdst, hJseg] at hfl; exact ⟨n0, by rw [hfl]; exact hn0⟩
            obtain ⟨old, hread⟩ := hreadNat
            exact hblockedOfWait _ _ _ _ old rfl rfl hread
          · simp at hmid
        · have hread := inv.exitWord r
          exact hnostep ⟨_, step.fire hatPC hown
            (.cons hacc hfree hord
              (Fire.bump (waitLane r t) _ _ (fun _ => by simpa [Machine.count?, threadExit] using hread)) (.nil _))⟩
  · -- PendingFault
    obtain ⟨j0, hown, htr, _, _, _⟩ := inv.pendingInfo o hoMem
    rcases hpf with hacc | ⟨k, p, m, hp, hdead⟩ | ⟨b, hb, hadd, _⟩ | ⟨b, p, hb, hc, hdst⟩
    · apply hacc; rw [hown, htr]; intro k p m hp
      cases j0 with
      | nbi r =>
        simp [K4Job.transfer, k4NbiPut, Event.accesses, Bump.accesses] at hp
        rcases hp with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ <;>
          simp [AccessibleAt, Accessible, k4Launch, byteAt, signalAt]
      | direct r =>
        simp [K4Job.transfer, k4DirectPut, Event.accesses, Bump.accesses] at hp
        rcases hp with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ <;>
          simp [AccessibleAt, Accessible, k4Launch, byteAt, signalAt]
      | relay r =>
        simp [K4Job.transfer, k4RelayPut, Event.accesses, Bump.accesses] at hp
        rcases hp with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ <;>
          simp [AccessibleAt, Accessible, k4Launch, byteAt, signalAt]
    · rw [htr] at hp
      cases j0 with
      | nbi r =>
        simp [K4Job.transfer, k4NbiPut, Event.accesses, Bump.accesses] at hp
        rcases hp with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ <;>
          exact hdead trivial
      | direct r =>
        simp [K4Job.transfer, k4DirectPut, Event.accesses, Bump.accesses] at hp
        rcases hp with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ <;>
          exact hdead trivial
      | relay r =>
        simp [K4Job.transfer, k4RelayPut, Event.accesses, Bump.accesses] at hp
        rcases hp with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ <;>
          exact hdead trivial
    · rw [htr, k4Job_completion] at hb; cases hb; cases hadd
    · rw [htr, k4Job_completion] at hb; rw [htr, k4Job_dst_addrs] at hdst
      cases hb; simp at hc; subst hc; simp at hdst
      rcases hdst with h1 | h1 <;> exact byte_ne_flag _ _ _ _ h1.symm

/-! ## Global S7 postcondition, 2-hop relay HB, and `ImplementsAll` -/

/-- Global happens-before obligations for the full 4-rank K4 allgather:
1. For every remote peer pair `(dst, src)` (`src ≠ dst`), the responsible K4 job's
   issue → delivery → receiver peer-lane `EQ 11` wait → receiver lane `threadExit` →
   receiver waiting CTA `ctaExit` forms a machine-checked `HB` chain on every payload byte
   `byteAt dst (src*2+b)`.
2. For every relay rank `r`, the full 2-hop cross-node → intra-node relay chain
   `iNbiInit < iNbiDeliv < iRelayWait < iRelayArr < iRelayBar < iRelayInit < iRelayDeliv < iRecvPoll < iRecvLexit < iRecvCexit`
   holds with:
   - Hop 1 `HB` on the intermediate cell `byteAt r ((otherNode r)*2+b)` including an explicit
     `RoundEdge` witnessing the relay CTA's `__syncthreads()` phase barrier (`relayPhase r`);
   - Hop 2 `HB` on the destination cell `byteAt (intraPeer r) ((otherNode r)*2+b)` from
     `iRelayInit` through `iRelayDeliv`, `iRecvPoll`, and `iRecvCexit`. -/
def K4GlobalHB (numThreads : Nat) (reach : ShmemReach) (w : CellWrites) (h : History) : Prop :=
  (∀ (dst src : Fin 4), src ≠ dst →
    let job := jobOfPair dst src
    ∃ (iInit iDeliv iPoll iLexit iCexit : Nat),
      iInit < iDeliv ∧ iDeliv < iPoll ∧ iPoll < iLexit ∧ iLexit < iCexit ∧
      h[iInit]? = some (.issued job.owner ⟨job.owner, .initiate job.transfer, .noValue⟩) ∧
      h[iDeliv]? = some (.delivered job.owner job.transfer iInit) ∧
      h[iPoll]? = some (.issued (waitLane dst src.val) ⟨waitLane dst src.val, k4Poll dst src, .noValue⟩) ∧
      h[iLexit]? = some (.issued (waitLane dst src.val) ⟨waitLane dst src.val, threadExit perCta (waitCtaId dst), .noValue⟩) ∧
      h[iCexit]? = some (.issued (waitCta dst) ⟨waitCta dst, ctaExit perCta (waitCtaId dst) 1 numThreads, .noValue⟩) ∧
      ∀ b : Fin 2,
        let p := byteAt dst (src.val * 2 + b.val)
        HB (k4Launch numThreads reach w) h p iInit iDeliv ∧
        HB (k4Launch numThreads reach w) h p iDeliv iPoll ∧
        HB (k4Launch numThreads reach w) h p iDeliv iCexit) ∧
  (∀ r : Fin 4,
    let src := otherNode r
    let dst := intraPeer r
    ∃ (iNbiInit iNbiDeliv iRelayWait iRelayArr iRelayBar iRelayInit iRelayDeliv iRecvPoll iRecvLexit iRecvCexit : Nat),
      iNbiInit < iNbiDeliv ∧ iNbiDeliv < iRelayWait ∧ iRelayWait < iRelayArr ∧
      iRelayArr < iRelayBar ∧ iRelayBar < iRelayInit ∧ iRelayInit < iRelayDeliv ∧
      iRelayDeliv < iRecvPoll ∧ iRecvPoll < iRecvLexit ∧ iRecvLexit < iRecvCexit ∧
      h[iNbiInit]? = some (.issued (nbiCta src) ⟨nbiCta src, .initiate (k4NbiPut src), .noValue⟩) ∧
      h[iNbiDeliv]? = some (.delivered (nbiCta src) (k4NbiPut src) iNbiInit) ∧
      h[iRelayWait]? = some (.issued (relayCta r) ⟨relayThread0 r, k4Poll r src, .noValue⟩) ∧
      h[iRelayArr]? = some (.issued (relayCta r) ⟨relayCta r, relayArrEvent r, .noValue⟩) ∧
      h[iRelayBar]? = some (.issued (relayCta r) ⟨relayCta r, relayBarEvent r, .noValue⟩) ∧
      h[iRelayInit]? = some (.issued (relayCta r) ⟨relayCta r, .initiate (k4RelayPut r), .noValue⟩) ∧
      h[iRelayDeliv]? = some (.delivered (relayCta r) (k4RelayPut r) iRelayInit) ∧
      h[iRecvPoll]? = some (.issued (waitLane dst src.val) ⟨waitLane dst src.val, k4Poll dst src, .noValue⟩) ∧
      h[iRecvLexit]? = some (.issued (waitLane dst src.val) ⟨waitLane dst src.val, threadExit perCta (waitCtaId dst), .noValue⟩) ∧
      h[iRecvCexit]? = some (.issued (waitCta dst) ⟨waitCta dst, ctaExit perCta (waitCtaId dst) 1 numThreads, .noValue⟩) ∧
      ∀ b : Fin 2,
        let pMid := byteAt r (src.val * 2 + b.val)
        let pDst := byteAt dst (src.val * 2 + b.val)
        (HB (k4Launch numThreads reach w) h pMid iNbiInit iNbiDeliv ∧
         HB (k4Launch numThreads reach w) h pMid iNbiDeliv iRelayWait ∧
         HB (k4Launch numThreads reach w) h pMid iRelayWait iRelayArr ∧
         RoundEdge (k4Launch numThreads reach w) h pMid iRelayArr iRelayBar ∧
         HB (k4Launch numThreads reach w) h pMid iRelayBar iRelayInit ∧
         HB (k4Launch numThreads reach w) h pMid iNbiInit iRelayInit) ∧
        (HB (k4Launch numThreads reach w) h pDst iRelayInit iRelayDeliv ∧
         HB (k4Launch numThreads reach w) h pDst iRelayDeliv iRecvPoll ∧
         HB (k4Launch numThreads reach w) h pDst iRecvPoll iRecvCexit ∧
         HB (k4Launch numThreads reach w) h pDst iRelayInit iRecvCexit))

/-- Helper: count how many times `relayArrEvent r` occurs in `h.take n` when `iArr` is its unique position. -/
private theorem k4_relayArr_count_take {numThreads : Nat} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {s : Config Nat} (inv : K4Inv numThreads reach w init s)
    {r : Fin 4} {iArr n : Nat}
    (hiArr : s.history[iArr]? = some (.issued (relayCta r) ⟨relayCta r, relayArrEvent r, .noValue⟩))
    (hle : iArr < n) (hn : n ≤ s.history.length) :
    ((s.history.take n).filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = relayCta r ∧ ae.2.bump? = some ⟨relayPhase r, .add, 1, .atomic .cta .release⟩)) = 1 := by
  let pred : Agent × Event → Bool := fun ae =>
    decide (ae.1 = relayCta r ∧ ae.2.bump? = some ⟨relayPhase r, .add, 1, .atomic .cta .release⟩)
  have hmatchOnly : ∀ (idx : Nat) (occ : Occurrence), s.history[idx]? = some occ →
      (match occ.event? with | some ae => pred ae | none => Bool.false) = decide (idx = iArr) := by
    intro idx occ hidx
    by_cases heq : idx = iArr
    · subst idx; rw [hiArr] at hidx; cases hidx
      simp [pred, Occurrence.event?, relayArrEvent, Event.bump?]
    · simp only [heq, decide_false]
      cases hev : occ.event? with
      | none => rfl
      | some ae =>
        simp only [pred, decide_eq_false_iff_not, not_and]
        intro hact hbp
        rcases inv.histShape idx occ hidx with ⟨_, rfl, _⟩ | ⟨a', emsB, k, em', hB, _, hgb, _, rfl⟩ | ⟨job, st, _, _, rfl⟩
        · simp [Occurrence.event?] at hev
        · simp [Occurrence.event?] at hev; rcases hev with rfl
          have hemM := List.mem_of_getElem? hgb
          cases k4Role_of_some hB with
          | nbi r' => simp at hemM; rw [hemM] at hbp; simp [Event.bump?] at hbp
          | direct r' => simp at hemM; rw [hemM] at hbp; simp [Event.bump?] at hbp
          | relay r' =>
            simp [k4RelayEmissions] at hemM
            rcases hemM with rfl | rfl | rfl | rfl
            · simp [k4Poll, Event.bump?] at hbp
            · simp [relayArrEvent, Event.bump?] at hbp
              have hrEq : r' = r := relayPhase_inj hbp; subst r'
              exact heq (inv.relayIdxUnique idx iArr r 1 _ (by simp [k4RelayEmissions]) hidx hiArr)
            · simp [relayBarEvent, Event.bump?] at hbp
            · simp [Event.bump?] at hbp
          | parent r' =>
            simp [k4ParentEmissions] at hemM
            rcases hemM with rfl | rfl <;> simp [ctaEntry, ctaExit, Event.bump?, relayPhase] at hbp
          | lane r' t' _ =>
            obtain ⟨ev, hevL, rfl⟩ := List.mem_map.mp hemM
            unfold k4LaneEvents at hevL; simp only [List.mem_append, List.mem_singleton] at hevL
            rcases hevL with (rfl | hmid) | rfl
            · simp [threadEntry, Event.bump?] at hbp
            · split at hmid
              · simp at hmid; subst hmid; simp [k4Poll, Event.bump?] at hbp
              · simp at hmid
            · simp [threadExit, Event.bump?, relayPhase] at hbp
        · simp [Occurrence.event?] at hev; rcases hev with rfl
          simp [Event.bump?, k4Job_completion, relayPhase] at hbp
  have hcountTake : ∀ (xs : List Occurrence) (m : Nat),
      (xs.filterMap Occurrence.event?).countP pred =
        xs.countP (fun occ => match occ.event? with | some ae => pred ae | none => Bool.false) := by
    intro xs _; induction xs with
    | nil => rfl
    | cons x rest ih =>
      simp only [List.filterMap_cons, List.countP_cons]
      cases h : x.event? with
      | none => simp [ih]
      | some ae => simp only [List.countP_cons, ih]
  rw [hcountTake _ n]
  have hzip : ∀ (l : List Occurrence), (∀ (k : Nat) occ, l[k]? = some occ →
      (match occ.event? with | some ae => pred ae | none => Bool.false) = decide (k = iArr)) →
      iArr < l.length →
      l.countP (fun occ => match occ.event? with | some ae => pred ae | none => Bool.false) = 1 := by
    intro l
    have go : ∀ (k0 : Nat) (ys : List Occurrence),
        (∀ (k : Nat) occ, ys[k]? = some occ →
          (match occ.event? with | some ae => pred ae | none => Bool.false) = decide (k0 + k = iArr)) →
        ys.countP (fun occ => match occ.event? with | some ae => pred ae | none => Bool.false) =
          if k0 ≤ iArr ∧ iArr < k0 + ys.length then 1 else 0 := by
      intro k0 ys
      induction ys generalizing k0 with
      | nil => intro _; simp
      | cons y rest ih =>
        intro hy
        have h0 := hy 0 y rfl
        have hrest := ih (k0 + 1) (fun k occ hk => by
          have := hy (k + 1) occ hk; simpa [Nat.add_assoc, Nat.add_comm 1 k] using this)
        simp only [List.countP_cons, h0, hrest, List.length_cons]
        by_cases he : k0 = iArr
        · subst he
          simp only [Nat.add_zero, decide_true, ↓reduceIte]
          rw [if_neg (by omega), if_pos ⟨Nat.le_refl _, Nat.lt_add_of_pos_right (Nat.succ_pos _)⟩]
        · have hleIff : (k0 + 1 ≤ iArr ∧ iArr < k0 + 1 + rest.length) ↔ (k0 ≤ iArr ∧ iArr < k0 + (rest.length + 1)) := by omega
          have hdec : decide (k0 + 0 = iArr) = Bool.false := by simp [he]
          rw [hdec]
          by_cases hc : k0 + 1 ≤ iArr ∧ iArr < k0 + 1 + rest.length
          · rw [if_pos hc, if_pos (hleIff.mp hc)]; rfl
          · rw [if_neg hc, if_neg (fun h => hc (hleIff.mpr h))]; rfl
    intro hl hltL
    have := go 0 l (by simpa using hl)
    simpa [hltL] using this
  apply hzip (s.history.take n)
  · intro k occ hk
    have hltK : k < n := by have := (List.getElem?_eq_some_iff.mp hk).1; simp at this; omega
    rw [List.getElem?_take_of_lt hltK] at hk
    exact hmatchOnly k occ hk
  · simp [Nat.min_eq_left hn, hle]

/-- Helper: `ReadsFrom` on `perCta.exit (waitCtaId dst)` between any `iLexit < iCexit`. -/
private theorem k4_readsFrom_exit {numThreads : Nat} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {s : Config Nat} (inv : K4Inv numThreads reach w init s)
    {dst : Fin 4} {iLexit iCexit : Nat} (hlt : iLexit < iCexit) :
    ReadsFrom s.history iLexit iCexit (.word (perCta.exit (waitCtaId dst))) := by
  refine ⟨hlt, ?_, by simp [Counter.IsBarrier]⟩
  intro k occ _ _ hk kAcc mAcc hacc hwr
  rcases inv.histShape k occ hk with ⟨_, rfl, _⟩ | ⟨a', emsB, idx, em', hA, _, hget, _, rfl⟩ | ⟨j', _, _, _, rfl⟩
  · cases kAcc <;> cases mAcc <;> simp [Occurrence.access] at hacc
  · simp only [Occurrence.access] at hacc
    have hemM := List.mem_of_getElem? hget
    cases k4Role_of_some hA with
    | nbi r =>
      simp at hemM; subst hemM; simp [k4NbiPut, Event.accesses] at hacc
    | direct r =>
      simp at hemM; subst hemM; simp [k4DirectPut, Event.accesses] at hacc
      rcases hacc with ⟨_, he, _⟩ | ⟨_, he, _⟩ <;> exact (byte_ne_exit _ _ _ he.symm).elim
    | relay r =>
      simp [k4RelayEmissions] at hemM
      rcases hemM with rfl | rfl | rfl | rfl
      · simp [k4Poll, Event.accesses] at hacc; exact (flag_ne_exit _ _ _ hacc.2.1.symm).elim
      · simp [relayArrEvent, Event.accesses, Bump.accesses, relayPhase] at hacc
      · simp [relayBarEvent, Event.accesses, relayPhase] at hacc
      · simp [k4RelayPut, Event.accesses] at hacc
        rcases hacc with ⟨_, he, _⟩ | ⟨_, he, _⟩ <;> exact (byte_ne_exit _ _ _ he.symm).elim
    | parent r' =>
      simp [k4ParentEmissions] at hemM
      rcases hemM with rfl | rfl
      · simp [ctaEntry, Event.accesses, Bump.accesses] at hacc
        exact (entry_ne_exit r' dst hacc.2.1.symm).elim
      · simp [ctaExit, Event.accesses] at hacc
        rw [hacc.1] at hwr; simp [AccessKind.writes] at hwr
    | lane r' t' _ =>
      obtain ⟨ev, hevL, rfl⟩ := List.mem_map.mp hemM
      unfold k4LaneEvents at hevL; simp only [List.mem_append, List.mem_singleton] at hevL
      rcases hevL with (rfl | hmid) | rfl
      · simp [threadEntry, Event.accesses] at hacc
        exact (entry_ne_exit r' dst hacc.2.1.symm).elim
      · split at hmid
        · simp at hmid; subst hmid
          simp [k4Poll, Event.accesses] at hacc; exact (flag_ne_exit _ _ _ hacc.2.1.symm).elim
        · simp at hmid
      · simp [threadExit, Event.accesses, Bump.accesses] at hacc
        exact ⟨hacc.1, .gpu, .release, hacc.2.2⟩
  · cases j' with
    | nbi r' =>
      simp [Occurrence.access, Event.accesses, Bump.accesses, K4Job.transfer, k4NbiPut] at hacc
      rcases hacc with ⟨_, he, _⟩ | ⟨_, he, _⟩ | ⟨_, he, _⟩ | ⟨_, he, _⟩ | ⟨_, he, _⟩
      · exact (byte_ne_exit _ _ _ he.symm).elim
      · exact (byte_ne_exit _ _ _ he.symm).elim
      · exact (byte_ne_exit _ _ _ he.symm).elim
      · exact (byte_ne_exit _ _ _ he.symm).elim
      · exact (flag_ne_exit _ _ _ he.symm).elim
    | direct r' =>
      simp [Occurrence.access, Event.accesses, Bump.accesses, K4Job.transfer, k4DirectPut] at hacc
      rcases hacc with ⟨_, he, _⟩ | ⟨_, he, _⟩ | ⟨_, he, _⟩
      · exact (byte_ne_exit _ _ _ he.symm).elim
      · exact (byte_ne_exit _ _ _ he.symm).elim
      · exact (flag_ne_exit _ _ _ he.symm).elim
    | relay r' =>
      simp [Occurrence.access, Event.accesses, Bump.accesses, K4Job.transfer, k4RelayPut] at hacc
      rcases hacc with ⟨_, he, _⟩ | ⟨_, he, _⟩ | ⟨_, he, _⟩
      · exact (byte_ne_exit _ _ _ he.symm).elim
      · exact (byte_ne_exit _ _ _ he.symm).elim
      · exact (flag_ne_exit _ _ _ he.symm).elim

/-- On EVERY completed execution of `k4Launch`, all 4 ranks hold all 4 segments (`Result x f.mem`),
all 12 peer flags equal 11, all 4 waiting CTAs completed (`entry = 1`, `exit = numThreads`),
all 4 relay CTA `__syncthreads()` phase counters equal 1, every untouched cell matches `init`,
and `K4GlobalHB` holds (including explicit 2-hop relay ordering with `RoundEdge`). -/
theorem k4_all_completed (numThreads : Nat) (hT : 4 ≤ numThreads)
    (reach : ShmemReach) (w : CellWrites)
    (init : DistState) (hinit : InitK4 init)
    (x : Fin 4 → Fin 2 → Byte) (inputs : Inputs x init)
    {sched : Schedule} {f : Config Nat}
    (run : Run (k4Launch numThreads reach w) ((k4Launch numThreads reach w).initial init) sched f)
    (done_ : Complete f) :
    Result x f.mem ∧
    (∀ (dst src : Fin 4), src ≠ dst → f.mem.cell (signalAt dst src) = .of .nat 11) ∧
    (∀ (r : Fin 4), (f.mem.cell (perCta.entry (waitCtaId r))).readAs .nat = some 1 ∧
      (f.mem.cell (perCta.exit (waitCtaId r))).readAs .nat = some numThreads) ∧
    (∀ (r : Fin 4), Counter.value (k4Launch numThreads reach w).initialCount f.trace (relayPhase r) = 1) ∧
    (∀ p, ¬ WrittenByK4 p → f.mem.cell p = init.cell p) ∧
    K4GlobalHB numThreads reach w f.history := by
  have inv := k4_run_inv hT hinit run
  have hsound := k4SoundInv_run run
  have hallDel : ∀ j : K4Job, K4JobDelivered j f.history := by
    intro j
    have hsent : j.sent f := by
      unfold K4Job.sent; rw [stepCount, done_.1 j.owner]; cases j <;> simp [K4Job.sendStep, K4Job.ownerLen]
    by_contra hnd
    obtain ⟨⟨o, ho, hoTr⟩, _⟩ := (inv.jobState j).2.1 hsent hnd
    have hunb := done_.2 o ho
    rw [hoTr, k4Job_completion] at hunb; cases hunb
  have hpairHB : ∀ (dst src : Fin 4) (ne : src ≠ dst),
      let job := jobOfPair dst src
      ∃ (iInit iDeliv iPoll iLexit iCexit : Nat),
        iInit < iDeliv ∧ iDeliv < iPoll ∧ iPoll < iLexit ∧ iLexit < iCexit ∧
        f.history[iInit]? = some (.issued job.owner ⟨job.owner, .initiate job.transfer, .noValue⟩) ∧
        f.history[iDeliv]? = some (.delivered job.owner job.transfer iInit) ∧
        f.history[iPoll]? = some (.issued (waitLane dst src.val) ⟨waitLane dst src.val, k4Poll dst src, .noValue⟩) ∧
        f.history[iLexit]? = some (.issued (waitLane dst src.val) ⟨waitLane dst src.val, threadExit perCta (waitCtaId dst), .noValue⟩) ∧
        f.history[iCexit]? = some (.issued (waitCta dst) ⟨waitCta dst, ctaExit perCta (waitCtaId dst) 1 numThreads, .noValue⟩) ∧
        ∀ b : Fin 2,
          let p := byteAt dst (src.val * 2 + b.val)
          HB (k4Launch numThreads reach w) f.history p iInit iDeliv ∧
          HB (k4Launch numThreads reach w) f.history p iDeliv iPoll ∧
          HB (k4Launch numThreads reach w) f.history p iDeliv iCexit := by
    intro dst src ne
    dsimp only
    let job := jobOfPair dst src
    obtain ⟨hJdst, hJseg⟩ := jobOfPair_dst_seg dst src ne
    have htLt : src.val < numThreads := lt_of_lt_of_le src.isLt hT
    obtain ⟨iCexit, hCexit⟩ := inv.cexitRecorded dst (by simp [stepCount, done_.1 (waitCta dst)])
    obtain ⟨iLexit, hLltC, hLexit⟩ := inv.cexitAfterLexit iCexit dst hCexit src.val htLt
    obtain ⟨iPoll, hPltL, hPoll⟩ := inv.lexitAfterPoll iLexit dst src ne hLexit
    obtain ⟨iDeliv, iInit, hDltP, hDeliv⟩ := inv.pollAfterDeliv iPoll dst src ne hPoll
    have hInitInfo : iInit < iDeliv ∧
        f.history[iInit]? = some (.issued job.owner ⟨job.owner, .initiate job.transfer, .noValue⟩) := by
      rcases inv.histShape iDeliv _ hDeliv with ⟨_, hc, _⟩ | ⟨_, _, _, _, _, _, _, _, hc⟩ | ⟨j', st', hlt', hst', heq⟩
      · cases hc
      · cases hc
      · injection heq with _ htrEq hstEq
        have hjEq : j' = job := k4Job_transfer_inj htrEq.symm
        subst hjEq; subst hstEq
        exact ⟨hlt', hst'⟩
    obtain ⟨hIltD, hInit⟩ := hInitInfo
    refine ⟨iInit, iDeliv, iPoll, iLexit, iCexit, hIltD, hDltP, hPltL, hLltC,
      hInit, hDeliv, hPoll, hLexit, hCexit, ?_⟩
    intro b
    let p := byteAt dst (src.val * 2 + b.val)
    have hbID : HB (k4Launch numThreads reach w) f.history p iInit iDeliv :=
      .single ⟨_, _, hInit, hDeliv, hIltD, Or.inr (Or.inr (Or.inl ⟨job.owner, job.transfer, rfl, rfl⟩))⟩
    have hRF1 : ReadsFrom f.history iDeliv iPoll (.word (signalAt dst src)) := by
      simpa [hJdst, hJseg] using k4_readsFrom_flag inv hDltP hDeliv
    have hSync1 : SyncEdge reach p
        (job.owner, Event.complete job.transfer)
        (waitLane dst src.val, k4Poll dst src) := by
      refine ⟨.word (signalAt dst src), .shmem .release, .shmem .acquire, ?_, ?_, ?_⟩
      · simp [Event.releaseOf?, k4Job_completion]; rw [hJdst, hJseg]
      · simp [Event.acquireOf?, k4Poll]
      · refine ⟨rfl, rfl, Or.inr ?_⟩
        simp [p, byteAt, waitLane, Waiting.laneActor, Waiting.cta, Agent.rankOf]
    have hbDP : HB (k4Launch numThreads reach w) f.history p iDeliv iPoll :=
      SyncEdge.hb_of_readsFrom (m := .shmem .release) hSync1
        (by rw [hDeliv]; rfl) (by rw [hPoll]; rfl)
        (by simp [Event.releaseOf?, k4Job_completion]; rw [hJdst, hJseg]) hRF1
    have hbPL : HB (k4Launch numThreads reach w) f.history p iPoll iLexit :=
      .single ⟨_, _, hPoll, hLexit, hPltL, Or.inl ⟨waitLane dst src.val, rfl, rfl⟩⟩
    have hRF2 := k4_readsFrom_exit inv (dst := dst) hLltC
    have hSync2 : SyncEdge reach p
        (waitLane dst src.val, threadExit perCta (waitCtaId dst))
        (waitCta dst, ctaExit perCta (waitCtaId dst) 1 numThreads) := by
      refine ⟨.word (perCta.exit (waitCtaId dst)), .atomic .gpu .release, .atomic .gpu .acquire,
        ?_, ?_, ?_⟩
      · simp [Event.releaseOf?, threadExit]
      · simp [Event.acquireOf?, ctaExit]
      · refine ⟨rfl, rfl, ?_, ?_⟩ <;>
          simp [Scope.covers, waitLane, Waiting.laneActor, waitCta, waitCtaId, Waiting.cta, Agent.rankOf]
    have hbLC : HB (k4Launch numThreads reach w) f.history p iLexit iCexit :=
      SyncEdge.hb_of_readsFrom (m := .atomic .gpu .release) hSync2
        (by rw [hLexit]; rfl) (by rw [hCexit]; rfl)
        (by simp [Event.releaseOf?, threadExit]) hRF2
    exact ⟨hbID, hbDP, hbDP.trans (hbPL.trans hbLC)⟩
  refine ⟨?_, ?_, ?_, ?_, inv.frame, hpairHB, ?_⟩
  · -- Result x f.mem
    apply result_of_cells
    intro dst src b
    by_cases heq : src = dst
    · subst heq
      exact (inv.frame _ (own_byte_not_written src b)).trans (inputs src b)
    · let job := jobOfPair dst src
      obtain ⟨hJdst, hJseg⟩ := jobOfPair_dst_seg dst src heq
      have hbyte := (inv.jobState job).2.2 (hallDel job) |>.2.2.2.1 b
      rw [hJdst, hJseg] at hbyte
      exact hbyte.trans (inputs src b)
  · -- All 12 peer flags = 11
    intro dst src ne
    let job := jobOfPair dst src
    obtain ⟨hJdst, hJseg⟩ := jobOfPair_dst_seg dst src ne
    have hfl := (inv.jobState job).2.2 (hallDel job) |>.2.2.1
    rw [hJdst, hJseg] at hfl
    exact hfl
  · -- All 4 waiting CTAs completed: entry = 1, exit = numThreads
    intro r
    refine ⟨?_, ?_⟩
    · have h := inv.entryWord r; simp [stepCount, done_.1 (waitCta r)] at h; exact h
    · have h := inv.exitWord r
      have hex : exitCount numThreads f r = numThreads :=
        countP_range_eq_of_all numThreads _ (fun t _ => by simp [stepCount, done_.1 (waitLane r t)])
      rw [hex] at h; exact h
  · -- All 4 relay CTA phase counters = 1
    intro r
    have hp := inv.phaseCount r; simp [stepCount, done_.1 (relayCta r)] at hp; exact hp
  · -- Explicit 2-hop relay ordering chain for every rank r : Fin 4
    intro r
    dsimp only
    let src := otherNode r
    let dst := intraPeer r
    have hneSD : src ≠ dst := otherNode_ne_intraPeer r
    have hjobRel : jobOfPair dst src = .relay r := by
      have h1 : src ≠ otherNode dst := by
        dsimp only [src, dst]; fin_cases r <;> decide
      simp [jobOfPair, h1, dst, intraPeer_invol, src, otherNode_ne]
    obtain ⟨iRelayInit, iRelayDeliv, iRecvPoll, iRecvLexit, iRecvCexit,
      hRIltRD, hRDltRP, hRPltRL, hRLltRC,
      hRelayInit, hRelayDeliv, hRecvPoll, hRecvLexit, hRecvCexit, hHop2⟩ := hpairHB dst src hneSD
    rw [hjobRel] at hRelayInit hRelayDeliv
    obtain ⟨iRelayBar, hBAltRI, hRelayBar⟩ := inv.relayInitAfterBar iRelayInit r hRelayInit
    obtain ⟨iRelayArr, hARltBA, hRelayArr⟩ := inv.relayBarAfterArr iRelayBar r hRelayBar
    obtain ⟨iRelayWait, hWltAR, hRelayWait⟩ := inv.relayArrAfterWait iRelayArr r hRelayArr
    obtain ⟨iNbiDeliv, iNbiInit, hNDltW, hNbiDeliv⟩ := inv.relayWaitAfterNbi iRelayWait r hRelayWait
    have hNbiInitInfo : iNbiInit < iNbiDeliv ∧
        f.history[iNbiInit]? = some (.issued (nbiCta src) ⟨nbiCta src, .initiate (k4NbiPut src), .noValue⟩) := by
      rcases inv.histShape iNbiDeliv _ hNbiDeliv with ⟨_, hc, _⟩ | ⟨_, _, _, _, _, _, _, _, hc⟩ | ⟨j', st', hlt', hst', heq⟩
      · cases hc
      · cases hc
      · injection heq with _ htrEq hstEq
        have hjEq : j' = .nbi src := k4Job_transfer_inj htrEq.symm
        subst hjEq; subst hstEq
        exact ⟨hlt', hst'⟩
    obtain ⟨hNIltND, hNbiInit⟩ := hNbiInitInfo
    refine ⟨iNbiInit, iNbiDeliv, iRelayWait, iRelayArr, iRelayBar, iRelayInit,
      iRelayDeliv, iRecvPoll, iRecvLexit, iRecvCexit,
      hNIltND, hNDltW, hWltAR, hARltBA, hBAltRI, hRIltRD, hRDltRP, hRPltRL, hRLltRC,
      hNbiInit, hNbiDeliv, hRelayWait, hRelayArr, hRelayBar, hRelayInit,
      hRelayDeliv, hRecvPoll, hRecvLexit, hRecvCexit, ?_⟩
    intro b
    let pMid := byteAt r (src.val * 2 + b.val)
    let pDst := byteAt dst (src.val * 2 + b.val)
    have hbNbiID : HB (k4Launch numThreads reach w) f.history pMid iNbiInit iNbiDeliv :=
      .single ⟨_, _, hNbiInit, hNbiDeliv, hNIltND, Or.inr (Or.inr (Or.inl ⟨nbiCta src, k4NbiPut src, rfl, rfl⟩))⟩
    have hRFnbi : ReadsFrom f.history iNbiDeliv iRelayWait (.word (signalAt r src)) := by
      simpa [K4Job.dst, K4Job.seg, src, otherNode_invol] using
        k4_readsFrom_flag inv (j := .nbi src) hNDltW hNbiDeliv
    have hSyncNbi : SyncEdge reach pMid
        (nbiCta src, Event.complete (k4NbiPut src))
        (relayThread0 r, k4Poll r src) := by
      refine ⟨.word (signalAt r src), .shmem .release, .shmem .acquire, ?_, ?_, ?_⟩
      · simp [Event.releaseOf?, k4NbiPut, src, otherNode_invol]
      · simp [Event.acquireOf?, k4Poll]
      · refine ⟨rfl, rfl, Or.inr ?_⟩
        simp [pMid, byteAt, relayThread0, relayCtaId, Agent.rankOf]
    have hbNbiW : HB (k4Launch numThreads reach w) f.history pMid iNbiDeliv iRelayWait :=
      SyncEdge.hb_of_readsFrom (m := .shmem .release) hSyncNbi
        (by rw [hNbiDeliv]; rfl) (by rw [hRelayWait]; rfl)
        (by simp [Event.releaseOf?, k4NbiPut, src, otherNode_invol]) hRFnbi
    have hbWA : HB (k4Launch numThreads reach w) f.history pMid iRelayWait iRelayArr :=
      .single ⟨_, _, hRelayWait, hRelayArr, hWltAR, Or.inl ⟨relayCta r, rfl, rfl⟩⟩
    have hBarLtLen : iRelayBar < f.history.length := (List.getElem?_eq_some_iff.mp hRelayBar).1
    have hArrLtLen : iRelayArr < f.history.length := (List.getElem?_eq_some_iff.mp hRelayArr).1
    have hRound : RoundEdge (k4Launch numThreads reach w) f.history pMid iRelayArr iRelayBar := by
      refine ⟨relayPhase r, relayCta r, relayCta r, .atomic .cta .release, .atomic .cta .acquire,
        [relayCta r], 1, trivial, by simp [k4Launch], by simp, by simp, by simp,
        by simp [Launch.initialCount, k4Launch, relayPhase], Nat.zero_lt_one, hARltBA,
        by rw [hRelayArr]; rfl, by rw [hRelayBar]; rfl, ?_, ?_, ?_⟩
      · intro x hx ae hae bp hbp hctr
        have hxMem : x ∈ f.history := List.mem_of_mem_take hx
        have haeTr : ae ∈ f.trace := List.mem_filterMap.mpr ⟨x, hxMem, hae⟩
        obtain ⟨r', hr1, hr2, hr3⟩ := (hsound.noOtherBar ae haeTr (relayPhase r) trivial).1 bp hbp hctr
        have hrEq : r' = r := relayPhase_inj hr1.symm
        subst r'
        refine ⟨by simp [hr2], ?_⟩
        obtain ⟨idx, hidx⟩ := List.getElem?_of_mem hxMem
        rcases inv.histShape idx x hidx with ⟨_, rfl, _⟩ | ⟨a', ems', k', em', hA', _, hget', _, rfl⟩ | ⟨j', _, _, _, rfl⟩
        · simp [Occurrence.event?] at hae
        · simp [Occurrence.event?] at hae; subst hae
          cases hev : em'.event with
          | bump bp' =>
            rw [hev] at hbp; simp [Event.bump?] at hbp; subst bp'; exact congrArg Event.bump hr3
          | complete tr =>
            have hemM := List.mem_of_getElem? hget'
            cases k4Role_of_some hA' with
            | nbi _ => simp at hemM; rw [hemM] at hev; cases hev
            | direct _ => simp at hemM; rw [hemM] at hev; cases hev
            | relay _ =>
              simp [k4RelayEmissions] at hemM
              rcases hemM with rfl | rfl | rfl | rfl <;> simp [k4Poll, relayArrEvent, relayBarEvent] at hev
            | parent _ =>
              simp [k4ParentEmissions] at hemM
              rcases hemM with rfl | rfl <;> simp [ctaEntry, ctaExit] at hev
            | lane _ _ _ =>
              obtain ⟨evL, hevL, rfl⟩ := List.mem_map.mp hemM
              simp at hev; subst hev
              unfold k4LaneEvents at hevL; simp only [List.mem_append, List.mem_singleton] at hevL
              rcases hevL with (h1 | hmid) | h2
              · simp [threadEntry] at h1
              · split at hmid <;> simp [k4Poll] at hmid
              · simp [threadExit] at h2
          | _ => rw [hev] at hbp; simp [Event.bump?] at hbp
        · simp [Occurrence.event?] at hae; subst hae
          simp [Event.bump?, k4Job_completion] at hbp
          rw [← hbp] at hr3; simp [relayPhase] at hr3
      · refine ⟨k4_relayArr_count_take inv hRelayArr (Nat.lt_succ_self _) hArrLtLen, ?_⟩
        intro who hwho; simp at hwho; subst hwho
        have hcnt := k4_relayArr_count_take inv hRelayArr hARltBA (Nat.le_of_lt hBarLtLen)
        change 1 ≤ ((f.history.take iRelayBar).filterMap Occurrence.event?).countP _
        rw [hcnt]
      · exact ⟨rfl, rfl, by simp [Scope.covers, relayCta, Agent.cta?], by simp [Scope.covers, relayCta, Agent.cta?]⟩
    have hbAB : HB (k4Launch numThreads reach w) f.history pMid iRelayArr iRelayBar :=
      .single ⟨_, _, hRelayArr, hRelayBar, hARltBA, Or.inr (Or.inl hRound)⟩
    have hbBI : HB (k4Launch numThreads reach w) f.history pMid iRelayBar iRelayInit :=
      .single ⟨_, _, hRelayBar, hRelayInit, hBAltRI, Or.inl ⟨relayCta r, rfl, rfl⟩⟩
    obtain ⟨h2ID, h2DP, h2DC⟩ := hHop2 b
    have h2PL : HB (k4Launch numThreads reach w) f.history pDst iRecvPoll iRecvLexit :=
      .single ⟨_, _, hRecvPoll, hRecvLexit, hRPltRL, Or.inl ⟨waitLane dst src.val, rfl, rfl⟩⟩
    have h2RF := k4_readsFrom_exit inv (dst := dst) hRLltRC
    have h2Sync : SyncEdge reach pDst
        (waitLane dst src.val, threadExit perCta (waitCtaId dst))
        (waitCta dst, ctaExit perCta (waitCtaId dst) 1 numThreads) := by
      refine ⟨.word (perCta.exit (waitCtaId dst)), .atomic .gpu .release, .atomic .gpu .acquire,
        ?_, ?_, ?_⟩
      · simp [Event.releaseOf?, threadExit]
      · simp [Event.acquireOf?, ctaExit]
      · refine ⟨rfl, rfl, ?_, ?_⟩ <;>
          simp [Scope.covers, waitLane, Waiting.laneActor, waitCta, waitCtaId, Waiting.cta, Agent.rankOf]
    have h2LC : HB (k4Launch numThreads reach w) f.history pDst iRecvLexit iRecvCexit :=
      SyncEdge.hb_of_readsFrom (m := .atomic .gpu .release) h2Sync
        (by rw [hRecvLexit]; rfl) (by rw [hRecvCexit]; rfl)
        (by simp [Event.releaseOf?, threadExit]) h2RF
    exact ⟨⟨hbNbiID, hbNbiW, hbWA, hRound, hbBI, hbNbiID.trans (hbNbiW.trans (hbWA.trans (hbAB.trans hbBI)))⟩,
      ⟨h2ID, h2DP, h2PL.trans h2LC, h2ID.trans h2DC⟩⟩

/-- Signed (K-T03.2, #154). Main K4 `ImplementsAll` judgment: `Safe` (`SoundLaunch`, `DRF`,
`NoFault`) plus global S7 `Result x f.mem`, flags, waiting CTA completion, relay phase
completion, global frame, and global 2-hop relay HB on EVERY completed schedule. -/
theorem k4_implementsAll (numThreads : Nat) (hT : 4 ≤ numThreads)
    (reach : ShmemReach) (w : CellWrites)
    (init : DistState) (hinit : InitK4 init)
    (x : Fin 4 → Fin 2 → Byte) (inputs : Inputs x init) :
    ImplementsAll (k4Launch numThreads reach w) init
      (fun f =>
        Result x f.mem ∧
        (∀ (dst src : Fin 4), src ≠ dst → f.mem.cell (signalAt dst src) = .of .nat 11) ∧
        (∀ (r : Fin 4), (f.mem.cell (perCta.entry (waitCtaId r))).readAs .nat = some 1 ∧
          (f.mem.cell (perCta.exit (waitCtaId r))).readAs .nat = some numThreads) ∧
        (∀ (r : Fin 4), Counter.value (k4Launch numThreads reach w).initialCount f.trace (relayPhase r) = 1) ∧
        (∀ p, ¬ WrittenByK4 p → f.mem.cell p = init.cell p) ∧
        K4GlobalHB numThreads reach w f.history) :=
  ⟨⟨k4_soundLaunch numThreads reach w,
    k4_drf numThreads hT reach w init hinit,
    k4_noFault numThreads hT reach w init hinit⟩,
   fun _ _ run done_ => k4_all_completed numThreads hT reach w init hinit x inputs run done_⟩

/-! ## `CanCompleteFromEveryPrefix` and `Completes` -/

private theorem run_append {l : Launch Nat} {s m u : Config Nat} {xs ys : Schedule}
    (r1 : Run l s xs m) (r2 : Run l m ys u) : Run l s (xs ++ ys) u := by
  induction r1 with
  | nil => exact r2
  | cons st _ ih => exact .cons st (ih r2)

private theorem k4_seg_exec {numThreads : Nat} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} (hinit : InitK4 init) {s : Config Nat} (inv : K4Inv numThreads reach w init s)
    {a : Agent} {pc : Nat} (atPC : s.pc a = some (.ready pc)) :
    ∃ u, step (k4Launch numThreads reach w) s (.agent a) u ∧
      K4Inv numThreads reach w init u ∧
      u.mem = s.mem ∧
      u.pc = Function.update s.pc a (((k4Launch numThreads reach w).program a).next pc s.mem).cursor := by
  have st := step.segment (l := k4Launch numThreads reach w) (s := s) (a := a) (pc := pc) (mem := s.mem)
    atPC rfl rfl (by simp [k4Launch]) rfl
  exact ⟨_, st, k4_step_inv hinit inv st, rfl, rfl⟩

private theorem k4_deliver_one {numThreads : Nat} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {s : Config Nat} (inv : K4Inv numThreads reach w init s)
    {o : Outstanding} (ho : o ∈ s.pending) :
    ∃ u, step (k4Launch numThreads reach w) s (.delivery o.start) u ∧
      u.pending.length + 1 = s.pending.length ∧ u.pc = s.pc := by
  obtain ⟨pre, post, hq⟩ := List.append_of_mem ho
  obtain ⟨j0, hown, htr, _, _, _⟩ := inv.pendingInfo o ho
  let b : Bump := ⟨.word (signalAt j0.dst j0.seg), .set, 11, .shmem .release⟩
  have hnodup := inv.pendingNodup
  rw [hq, List.pairwise_append] at hnodup
  have hneOther : ∀ u ∈ pre ++ post, u.transfer ≠ j0.transfer := by
    intro u hu
    rcases List.mem_append.mp hu with h1 | h2
    · exact htr ▸ hnodup.2.2 u h1 o (List.mem_cons_self ..)
    · exact htr ▸ Ne.symm ((List.pairwise_cons.mp hnodup.2.1).1 u h2)
  refine ⟨_, step.deliver (l := k4Launch numThreads reach w) (s := s)
      (pre := pre) (post := post) (o := o) (b := b) (old := 0)
      hq (by rw [htr, k4Job_completion]) (by intro h; cases h) ?_ ?_ ?_ ?_,
      by rw [hq]; simp; omega, rfl⟩
  · -- ordered: K4 has no fences
    intro prior _ ⟨_, _, ⟨_, i, mode, _, _, _, _, atFence⟩, _⟩
    obtain ⟨occ, hocc, hev⟩ := Option.bind_eq_some_iff.mp atFence
    rcases inv.histShape i occ hocc with ⟨_, rfl, _⟩ | ⟨b', emsB, k, em', hB, _, hgb, _, rfl⟩ | ⟨_, _, _, _, rfl⟩
    · simp [Occurrence.event?] at hev
    · simp [Occurrence.event?] at hev; obtain ⟨_, hfe⟩ := hev
      have hemM := List.mem_of_getElem? hgb
      cases k4Role_of_some hB with
      | nbi r => simp at hemM; rw [hemM] at hfe; cases hfe
      | direct r => simp at hemM; rw [hemM] at hfe; cases hfe
      | relay r =>
        simp [k4RelayEmissions] at hemM
        rcases hemM with rfl | rfl | rfl | rfl <;> simp [k4Poll, relayArrEvent, relayBarEvent] at hfe
      | parent r =>
        simp [k4ParentEmissions] at hemM
        rcases hemM with rfl | rfl <;> simp [ctaEntry, ctaExit] at hfe
      | lane r t _ =>
        obtain ⟨ev, hevL, rfl⟩ := List.mem_map.mp hemM
        simp at hfe; subst hfe
        unfold k4LaneEvents at hevL; simp only [List.mem_append, List.mem_singleton] at hevL
        rcases hevL with (h1 | hmid) | h2
        · simp [threadEntry] at h1
        · split at hmid <;> simp [k4Poll] at hmid
        · simp [threadExit] at h2
    · simp [Occurrence.event?] at hev
  · -- disjointSignal
    intro p hp; simp [b] at hp; subst hp
    rw [htr, k4Job_dst_addrs]; simp [(byte_ne_flag _ _ _ _).symm]
  · -- access
    rw [hown, htr]
    intro k p m hp
    cases j0 with
    | nbi r =>
      simp [K4Job.transfer, k4NbiPut, Event.accesses, Bump.accesses] at hp
      rcases hp with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ <;>
        simp [AccessibleAt, Accessible, k4Launch, byteAt, signalAt]
    | direct r =>
      simp [K4Job.transfer, k4DirectPut, Event.accesses, Bump.accesses] at hp
      rcases hp with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ <;>
        simp [AccessibleAt, Accessible, k4Launch, byteAt, signalAt]
    | relay r =>
      simp [K4Job.transfer, k4RelayPut, Event.accesses, Bump.accesses] at hp
      rcases hp with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ <;>
        simp [AccessibleAt, Accessible, k4Launch, byteAt, signalAt]
  · -- free: other pending transfers have disjoint dst
    intro k p m hp other hoth hdst
    have hothMem : other ∈ s.pending := by rw [hq]; simp at hoth ⊢; tauto
    obtain ⟨j2, _, htr2, _, _, _⟩ := inv.pendingInfo other hothMem
    have hneJob : j2 ≠ j0 := fun e => hneOther other hoth (htr2.trans (congrArg K4Job.transfer e))
    rw [htr] at hp; rw [htr2, k4Job_dst_addrs] at hdst
    simp at hdst
    have hdstByte : ∀ (b0 : Fin 2), byteAt j0.dst (j0.seg.val * 2 + b0.val) = byteAt j2.dst (j2.seg.val * 2) ∨
        byteAt j0.dst (j0.seg.val * 2 + b0.val) = byteAt j2.dst (j2.seg.val * 2 + 1) → False := by
      intro b0 hd
      rcases hd with h | h
      · obtain ⟨hd, hs, _⟩ := byte_pair_ne j0.seg j0.dst j2.seg j2.dst b0 0 (by simpa using h)
        exact hneJob (k4Job_dst_seg_inj hd.symm hs.symm)
      · obtain ⟨hd, hs, _⟩ := byte_pair_ne j0.seg j0.dst j2.seg j2.dst b0 1 h
        exact hneJob (k4Job_dst_seg_inj hd.symm hs.symm)
    cases j0 with
    | nbi r =>
      simp [K4Job.transfer, k4NbiPut, Event.accesses, Bump.accesses] at hp
      rcases hp with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
      · exact hdstByte 0 (by simpa [K4Job.dst, K4Job.seg] using hdst)
      · exact hdstByte 1 (by simpa [K4Job.dst, K4Job.seg] using hdst)
      · rcases hdst with h | h
        · exact own_byte_not_written r 0 (by simpa [h] using k4Job_written_byte j2 0)
        · exact own_byte_not_written r 0 (by simpa [h] using k4Job_written_byte j2 1)
      · rcases hdst with h | h
        · exact own_byte_not_written r 1 (by simpa [h] using k4Job_written_byte j2 0)
        · exact own_byte_not_written r 1 (by simpa [h] using k4Job_written_byte j2 1)
      · rcases hdst with h | h <;> exact byte_ne_flag _ _ _ _ h.symm
    | direct r =>
      simp [K4Job.transfer, k4DirectPut, Event.accesses, Bump.accesses] at hp
      rcases hp with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
      · exact hdstByte 0 (by simpa [K4Job.dst, K4Job.seg] using hdst)
      · exact hdstByte 1 (by simpa [K4Job.dst, K4Job.seg] using hdst)
      · rcases hdst with h | h <;> exact byte_ne_flag _ _ _ _ h.symm
    | relay r =>
      simp [K4Job.transfer, k4RelayPut, Event.accesses, Bump.accesses] at hp
      rcases hp with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
      · exact hdstByte 0 (by simpa [K4Job.dst, K4Job.seg] using hdst)
      · exact hdstByte 1 (by simpa [K4Job.dst, K4Job.seg] using hdst)
      · rcases hdst with h | h <;> exact byte_ne_flag _ _ _ _ h.symm

private theorem k4_drain_pending {numThreads : Nat} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} (hinit : InitK4 init) (s : Config Nat) (inv : K4Inv numThreads reach w init s) :
    ∃ cs u, Run (k4Launch numThreads reach w) s cs u ∧
      K4Inv numThreads reach w init u ∧ u.pending = [] ∧ ∀ a, u.pc a = s.pc a := by
  generalize hn : s.pending.length = n
  induction n generalizing s with
  | zero => exact ⟨[], s, .nil _, inv, List.eq_nil_of_length_eq_zero hn, fun _ => rfl⟩
  | succ k ih =>
    have hne : s.pending ≠ [] := fun h => by simp [h] at hn
    obtain ⟨o, ho⟩ := List.exists_mem_of_ne_nil _ hne
    obtain ⟨u1, hst, hlen, hpc1⟩ := k4_deliver_one inv ho
    have inv1 := k4_step_inv hinit inv hst
    obtain ⟨cs, u2, r2, inv2, hemp, hpc2⟩ := ih u1 inv1 (by omega)
    exact ⟨_ :: cs, u2, .cons hst r2, inv2, hemp, fun a => (hpc2 a).trans (congrFun hpc1 a)⟩

/-- Helper: retire one 1-step sender CTA (`nbiCta r` or `directCta r`). -/
private theorem k4_retire_oneStep_sender {numThreads : Nat} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} (hinit : InitK4 init) (a : Agent) (tr : Transfer)
    (hsizes : tr.src.length = tr.dst.length)
    (hA : k4Emissions numThreads a = some [⟨a, .initiate tr, .noValue⟩])
    (hown : a.within a)
    (s : Config Nat) (inv : K4Inv numThreads reach w init s) :
    ∃ cs u, Run (k4Launch numThreads reach w) s cs u ∧
      K4Inv numThreads reach w init u ∧ u.pc a = none ∧
      ∀ b, b ≠ a → u.pc b = s.pc b := by
  have retireFromReady1 : ∀ (s0 : Config Nat) (inv0 : K4Inv numThreads reach w init s0),
      s0.pc a = some (.ready 1) →
      ∃ cs u, Run (k4Launch numThreads reach w) s0 cs u ∧
        K4Inv numThreads reach w init u ∧ u.pc a = none ∧
        ∀ b, b ≠ a → u.pc b = s0.pc b := by
    intro s0 inv0 hpc0
    obtain ⟨u1, st1, inv1, _, hpc1⟩ := k4_seg_exec hinit inv0 hpc0
    refine ⟨[.agent a], u1, .cons st1 (.nil _), inv1, ?_, ?_⟩
    · rw [hpc1, Function.update_self]; simp [k4Launch, hA, Next.cursor]
    · intro b hne; rw [hpc1, Function.update_of_ne hne]
  have retireFromWait0 : ∀ (s0 : Config Nat) (inv0 : K4Inv numThreads reach w init s0),
      s0.pc a = some (.waiting ⟨a, .initiate tr, .noValue⟩ [] (fun _ => 1)) →
      ∃ cs u, Run (k4Launch numThreads reach w) s0 cs u ∧
        K4Inv numThreads reach w init u ∧ u.pc a = none ∧
        ∀ b, b ≠ a → u.pc b = s0.pc b := by
    intro s0 inv0 hpc0
    have st1 := step.fire (l := k4Launch numThreads reach w) hpc0 (by simpa using hown)
      (.cons (k4_event_accessible hA (by simp))
        (k4_event_free inv0 hA (n := 0) (by simp) (by simp [stepCount, hpc0]))
        (k4_no_pendingFence inv0 hA (by simp)) (Fire.initiate a tr hsizes) (.nil _))
    have inv1 := k4_step_inv hinit inv0 st1
    obtain ⟨cs2, u2, r2, inv2, hpc2, hoth2⟩ := retireFromReady1 _ inv1 (by simp)
    exact ⟨.agent a :: cs2, u2, .cons st1 r2, inv2, hpc2,
      fun b hne => (hoth2 b hne).trans (by simp [Function.update_of_ne hne])⟩
  have hsh := inv.pcShape a; rw [hA] at hsh
  cases hpc : s.pc a with
  | none => exact ⟨[], s, .nil _, inv, hpc, fun _ _ => rfl⟩
  | some c =>
    rw [hpc] at hsh
    cases c with
    | ready n =>
      have hn : n = 0 ∨ n = 1 := by simp at hsh; omega
      rcases hn with rfl | rfl
      · obtain ⟨u1, st1, inv1, _, hpc1⟩ := k4_seg_exec hinit inv hpc
        have hwait1 : u1.pc a = some (.waiting ⟨a, .initiate tr, .noValue⟩ [] (fun _ => 1)) := by
          rw [hpc1, Function.update_self]; simp [k4Launch, hA, Next.cursor]
        obtain ⟨cs2, u2, r2, inv2, hpc2, hoth2⟩ := retireFromWait0 u1 inv1 hwait1
        exact ⟨.agent a :: cs2, u2, .cons st1 r2, inv2, hpc2,
          fun b hne => (hoth2 b hne).trans (by rw [hpc1, Function.update_of_ne hne])⟩
      · exact retireFromReady1 s inv hpc
    | waiting e tail cont =>
      obtain ⟨rfl, n, hnLt, em, hget, rfl, rfl⟩ := hsh
      have hn0 : n = 0 := by simp at hnLt; omega
      subst hn0; simp at hget; subst hget
      exact retireFromWait0 s inv hpc

/-- Helper: once `k4NbiPut (otherNode r)` is delivered (`signalAt r (otherNode r) = 11`),
`relayCta r` can advance through all 4 steps (wait, phase arrival, phase wait, blocking put) to retirement. -/
private theorem k4_retire_relay {numThreads : Nat} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} (hinit : InitK4 init) (r : Fin 4)
    (s : Config Nat) (inv : K4Inv numThreads reach w init s)
    (hnbiDel : K4JobDelivered (.nbi (otherNode r)) s.history) :
    ∃ cs u, Run (k4Launch numThreads reach w) s cs u ∧
      K4Inv numThreads reach w init u ∧ u.pc (relayCta r) = none ∧
      ∀ b, b ≠ relayCta r → u.pc b = s.pc b := by
  let a := relayCta r
  have hA : k4Emissions numThreads a = some (k4RelayEmissions r) := k4Emissions_relay numThreads r
  have fireOne : ∀ (s0 : Config Nat) (inv0 : K4Inv numThreads reach w init s0) (n : Nat) (em : Emission),
      s0.pc a = some (.waiting em [] (fun _ => n + 1)) →
      (k4RelayEmissions r)[n]? = some em →
      K4JobDelivered (.nbi (otherNode r)) s0.history →
      ∃ u, step (k4Launch numThreads reach w) s0 (.agent a) u ∧
        K4Inv numThreads reach w init u ∧
        u.pc a = some (.ready (n + 1)) ∧
        K4JobDelivered (.nbi (otherNode r)) u.history ∧
        ∀ b, b ≠ a → u.pc b = s0.pc b := by
    intro s0 inv0 n em hpc0 hget0 hdel0
    have hown : ∀ x ∈ [em], x.actor.within a := fun x hx => by
      simp at hx; subst hx; exact (k4_actor_within hA (List.mem_of_getElem? hget0)).1
    have hacc := @k4_event_accessible numThreads reach w _ _ hA _ (List.mem_of_getElem? hget0)
    have hfree := k4_event_free inv0 hA hget0 (by simp [stepCount, hpc0])
    have hord := k4_no_pendingFence inv0 hA (List.mem_of_getElem? hget0)
    have hn4 : n = 0 ∨ n = 1 ∨ n = 2 ∨ n = 3 := by
      have := (List.getElem?_eq_some_iff.mp hget0).1; simp [k4RelayEmissions] at this; omega
    rcases hn4 with rfl | rfl | rfl | rfl
    · simp [k4RelayEmissions] at hget0; subst hget0
      have hfl : s0.mem.cell (signalAt r (otherNode r)) = .of .nat 11 := by
        simpa [K4Job.dst, K4Job.seg, otherNode_invol] using (inv0.jobState (.nbi (otherNode r))).2.2 hdel0 |>.2.2.1
      have st := step.fire (l := k4Launch numThreads reach w) hpc0 hown
        (.cons hacc hfree hord (Fire.wait _ _ _ _ _ 11 (by simp [Machine.count?, hfl]) rfl) (.nil _))
      exact ⟨_, st, k4_step_inv hinit inv0 st, by simp, k4JobDelivered_append hdel0,
        fun b hne => by simp [Function.update_of_ne hne]⟩
    · simp [k4RelayEmissions] at hget0; subst hget0
      have st := step.fire (l := k4Launch numThreads reach w) hpc0 hown
        (.cons hacc hfree hord (Fire.bump _ _ (Counter.value (k4Launch numThreads reach w).initialCount s0.trace (relayPhase r)) (fun _ => rfl)) (.nil _))
      exact ⟨_, st, k4_step_inv hinit inv0 st, by simp, k4JobDelivered_append hdel0,
        fun b hne => by simp [Function.update_of_ne hne]⟩
    · simp [k4RelayEmissions] at hget0; subst hget0
      have hp := inv0.phaseCount r; simp [stepCount, a, hpc0] at hp
      have st := step.fire (l := k4Launch numThreads reach w) hpc0 hown
        (.cons hacc hfree hord (Fire.wait (l := k4Launch numThreads reach w) (relayCta r) _ _ _ _ 1
          (by simp [Machine.count?, relayPhase]; exact hp) (Nat.le_refl _)) (.nil _))
      exact ⟨_, st, k4_step_inv hinit inv0 st, by simp, k4JobDelivered_append hdel0,
        fun b hne => by simp [Function.update_of_ne hne]⟩
    · simp [k4RelayEmissions] at hget0; subst hget0
      have st := step.fire (l := k4Launch numThreads reach w) hpc0 hown
        (.cons hacc hfree hord (Fire.initiate _ _ rfl) (.nil _))
      exact ⟨_, st, k4_step_inv hinit inv0 st, by simp, k4JobDelivered_append hdel0,
        fun b hne => by simp [Function.update_of_ne hne]⟩
  have advanceFromReady : ∀ (rem : Nat) (s0 : Config Nat) (inv0 : K4Inv numThreads reach w init s0) (n : Nat),
      s0.pc a = some (.ready n) → 4 - n = rem →
      K4JobDelivered (.nbi (otherNode r)) s0.history →
      ∃ cs u, Run (k4Launch numThreads reach w) s0 cs u ∧
        K4Inv numThreads reach w init u ∧ u.pc a = none ∧
        ∀ b, b ≠ a → u.pc b = s0.pc b := by
    intro rem
    induction rem with
    | zero =>
      intro s0 inv0 n hpc0 hrem _
      have hsh0 := inv0.pcShape a; rw [hA, hpc0] at hsh0
      have hge : (k4RelayEmissions r).length ≤ n := by simp [k4RelayEmissions]; omega
      have hnone : (k4RelayEmissions r)[n]? = none := List.getElem?_eq_none hge
      obtain ⟨u1, st1, inv1, _, hpc1⟩ := k4_seg_exec hinit inv0 hpc0
      refine ⟨[.agent a], u1, .cons st1 (.nil _), inv1, ?_, ?_⟩
      · rw [hpc1, Function.update_self]; simp [k4Launch, hA, hnone, Next.cursor]
      · intro b hne; rw [hpc1, Function.update_of_ne hne]
    | succ k ih =>
      intro s0 inv0 n hpc0 hrem hdel0
      have hlt : n < (k4RelayEmissions r).length := by simp [k4RelayEmissions]; omega
      have hget : (k4RelayEmissions r)[n]? = some ((k4RelayEmissions r)[n]'hlt) := List.getElem?_eq_getElem hlt
      let em := (k4RelayEmissions r)[n]'hlt
      obtain ⟨u1, st1, inv1, _, hpc1⟩ := k4_seg_exec hinit inv0 hpc0
      have hwait1 : u1.pc a = some (.waiting em [] (fun _ => n + 1)) := by
        rw [hpc1, Function.update_self]; simp [k4Launch, hA, hget, Next.cursor, em]
      have hdel1 : K4JobDelivered (.nbi (otherNode r)) u1.history := by
        obtain ⟨ext, hext⟩ := (Run.cons st1 (.nil _)).history_ext
        rw [hext]; exact k4JobDelivered_append hdel0
      obtain ⟨u2, st2, inv2, hpc2, hdel2, hoth2⟩ := fireOne u1 inv1 n em hwait1 hget hdel1
      obtain ⟨cs, u3, r3, inv3, hpc3, hoth3⟩ := ih u2 inv2 (n + 1) hpc2 (by omega) hdel2
      refine ⟨.agent a :: .agent a :: cs, u3, .cons st1 (.cons st2 r3), inv3, hpc3, ?_⟩
      intro b hne; rw [hoth3 b hne, hoth2 b hne, hpc1, Function.update_of_ne hne]
  have hsh := inv.pcShape a; rw [hA] at hsh
  cases hpc : s.pc a with
  | none => exact ⟨[], s, .nil _, inv, hpc, fun _ _ => rfl⟩
  | some c =>
    rw [hpc] at hsh
    cases c with
    | ready n => exact advanceFromReady (4 - n) s inv n hpc rfl hnbiDel
    | waiting e tail cont =>
      obtain ⟨rfl, n, hnLt, em, hget, hEq, rfl⟩ := hsh
      subst e
      obtain ⟨u1, st1, inv1, hpc1, hdel1, hoth1⟩ := fireOne s inv n em hpc hget hnbiDel
      obtain ⟨cs, u2, r2, inv2, hpc2, hoth2⟩ := advanceFromReady (4 - (n + 1)) u1 inv1 (n + 1) hpc1 rfl hdel1
      exact ⟨.agent a :: cs, u2, .cons st1 r2, inv2, hpc2, fun b hne => (hoth2 b hne).trans (hoth1 b hne)⟩

private theorem k4_parent_enter {numThreads : Nat} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} (hinit : InitK4 init) (r : Fin 4)
    (s : Config Nat) (inv : K4Inv numThreads reach w init s) :
    ∃ cs u, Run (k4Launch numThreads reach w) s cs u ∧
      K4Inv numThreads reach w init u ∧ 1 ≤ stepCount u (waitCta r) 2 ∧
      ∀ b, b ≠ waitCta r → u.pc b = s.pc b := by
  let a := waitCta r
  have hA : k4Emissions numThreads a = some (k4ParentEmissions numThreads r) := k4Emissions_waitCta numThreads r
  have hown : a.within a := by simp [a, waitCta, Agent.within, Agent.cta?]
  have fireEntry : ∀ (s0 : Config Nat) (inv0 : K4Inv numThreads reach w init s0),
      s0.pc a = some (.waiting ⟨a, ctaEntry perCta (waitCtaId r), .noValue⟩ [] (fun _ => 1)) →
      ∃ cs u, Run (k4Launch numThreads reach w) s0 cs u ∧
        K4Inv numThreads reach w init u ∧ 1 ≤ stepCount u (waitCta r) 2 ∧
        ∀ b, b ≠ waitCta r → u.pc b = s0.pc b := by
    intro s0 inv0 hpc0
    have hread := inv0.entryWord r
    have st1 := step.fire (l := k4Launch numThreads reach w) hpc0 (by simpa using hown)
      (.cons (k4_event_accessible hA (by simp [k4ParentEmissions, a]))
        (k4_event_free inv0 hA (n := 0) (by simp [k4ParentEmissions, a]) (by simp [stepCount, hpc0]))
        (k4_no_pendingFence inv0 hA (by simp [k4ParentEmissions, a]))
        (Fire.bump a _ _ (fun _ => by simpa [Machine.count?, ctaEntry] using hread)) (.nil _))
    refine ⟨[.agent a], _, .cons st1 (.nil _), k4_step_inv hinit inv0 st1,
      by simp [stepCount, a], fun b hne => by simp [a, Function.update_of_ne hne]⟩
  have hsh := inv.pcShape a; rw [hA] at hsh
  cases hpc : s.pc a with
  | none => exact ⟨[], s, .nil _, inv, by simp [stepCount, a, hpc], fun _ _ => rfl⟩
  | some c =>
    rw [hpc] at hsh
    cases c with
    | ready n =>
      by_cases h1 : 1 ≤ n
      · exact ⟨[], s, .nil _, inv, by simp [stepCount, a, hpc, h1], fun _ _ => rfl⟩
      · have hn0 : n = 0 := by omega
        subst hn0
        obtain ⟨u1, st1, inv1, _, hpc1⟩ := k4_seg_exec hinit inv hpc
        have hwait1 : u1.pc a = some (.waiting ⟨a, ctaEntry perCta (waitCtaId r), .noValue⟩ [] (fun _ => 1)) := by
          rw [hpc1, Function.update_self]; simp [k4Launch, hA, k4ParentEmissions, Next.cursor, a]
        obtain ⟨cs2, u2, r2, inv2, hen2, hoth2⟩ := fireEntry u1 inv1 hwait1
        exact ⟨.agent a :: cs2, u2, .cons st1 r2, inv2, hen2,
          fun b hne => (hoth2 b hne).trans (by rw [hpc1, Function.update_of_ne hne])⟩
    | waiting e tail cont =>
      obtain ⟨rfl, n, hnLt, em, hget, rfl, rfl⟩ := hsh
      by_cases h1 : 1 ≤ n
      · exact ⟨[], s, .nil _, inv, by simp [stepCount, a, hpc, h1], fun _ _ => rfl⟩
      · have hn0 : n = 0 := by omega
        subst hn0; simp [k4ParentEmissions] at hget; subst hget
        exact fireEntry s inv hpc

private theorem k4_retire_lane {numThreads : Nat} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} (hinit : InitK4 init) (r : Fin 4) (t : Nat) (ht : t < numThreads)
    (s : Config Nat) (inv : K4Inv numThreads reach w init s)
    (hflags : ∀ src : Fin 4, src ≠ r → s.mem.cell (signalAt r src) = .of .nat 11)
    (hentry : 1 ≤ stepCount s (waitCta r) 2) :
    ∃ cs u, Run (k4Launch numThreads reach w) s cs u ∧
      K4Inv numThreads reach w init u ∧ u.pc (waitLane r t) = none ∧
      (∀ b, b ≠ waitLane r t → u.pc b = s.pc b) ∧
      (∀ src : Fin 4, src ≠ r → u.mem.cell (signalAt r src) = .of .nat 11) := by
  let a := waitLane r t
  have hA : k4Emissions numThreads a = some (k4LaneEmissions r t) := k4Emissions_waitLane numThreads r ht
  have hown : a.within a := by simp [a, waitLane, Waiting.laneActor, Agent.within]
  have fireOne : ∀ (s0 : Config Nat) (inv0 : K4Inv numThreads reach w init s0) (n : Nat) (em : Emission),
      s0.pc a = some (.waiting em [] (fun _ => n + 1)) →
      (k4LaneEmissions r t)[n]? = some em →
      (∀ src : Fin 4, src ≠ r → s0.mem.cell (signalAt r src) = .of .nat 11) →
      1 ≤ stepCount s0 (waitCta r) 2 →
      ∃ u, step (k4Launch numThreads reach w) s0 (.agent a) u ∧
        K4Inv numThreads reach w init u ∧
        u.pc a = some (.ready (n + 1)) ∧
        (∀ b, b ≠ a → u.pc b = s0.pc b) ∧
        (∀ src : Fin 4, src ≠ r → u.mem.cell (signalAt r src) = .of .nat 11) := by
    intro s0 inv0 n em hpc0 hget0 hfl0 hen0
    have hemM := List.mem_of_getElem? hget0
    have hacc := @k4_event_accessible numThreads reach w _ _ hA _ hemM
    have hfree := k4_event_free inv0 hA hget0 (by simp [stepCount, hpc0])
    have hord := k4_no_pendingFence inv0 hA hemM
    obtain ⟨ev, hevM, rfl⟩ := List.mem_map.mp hemM
    unfold k4LaneEvents at hevM; simp only [List.mem_append, List.mem_singleton] at hevM
    rcases hevM with (rfl | hmid) | rfl
    · have hread := inv0.entryWord r; rw [if_pos hen0] at hread
      have st := step.fire (l := k4Launch numThreads reach w) hpc0 (by simpa using hown)
        (.cons hacc hfree hord (Fire.wait a _ _ _ _ 1 (by simpa [Machine.count?, threadEntry] using hread) (Nat.le_refl _)) (.nil _))
      exact ⟨_, st, k4_step_inv hinit inv0 st, by simp, fun b hne => by simp [Function.update_of_ne hne], hfl0⟩
    · split at hmid
      · rename_i hp; simp at hmid; subst hmid
        let src : Fin 4 := ⟨t, hp.1⟩
        have hne : src ≠ r := fun e => hp.2 (congrArg Fin.val e)
        have hread : (s0.mem.cell (signalAt r src)).readAs .nat = some 11 := by rw [hfl0 src hne]; rfl
        have st := step.fire (l := k4Launch numThreads reach w) hpc0 (by simpa using hown)
          (.cons hacc hfree hord (Fire.wait a _ _ _ _ 11 (by simpa [Machine.count?, k4Poll] using hread) rfl) (.nil _))
        exact ⟨_, st, k4_step_inv hinit inv0 st, by simp, fun b hne => by simp [Function.update_of_ne hne], hfl0⟩
      · simp at hmid
    · have hread := inv0.exitWord r
      have st := step.fire (l := k4Launch numThreads reach w) hpc0 (by simpa using hown)
        (.cons hacc hfree hord (Fire.bump a _ _ (fun _ => by simpa [Machine.count?, threadExit] using hread)) (.nil _))
      refine ⟨_, st, k4_step_inv hinit inv0 st, by simp, fun b hne => by simp [Function.update_of_ne hne], ?_⟩
      intro src hne
      simp [bumpMem, k4Launch, w.read_other _ _ _ _ (flag_ne_exit _ _ _), hfl0 src hne]
  have advanceFromReady : ∀ (rem : Nat) (s0 : Config Nat) (inv0 : K4Inv numThreads reach w init s0) (n : Nat),
      s0.pc a = some (.ready n) → (k4LaneEmissions r t).length - n = rem →
      (∀ src : Fin 4, src ≠ r → s0.mem.cell (signalAt r src) = .of .nat 11) →
      1 ≤ stepCount s0 (waitCta r) 2 →
      ∃ cs u, Run (k4Launch numThreads reach w) s0 cs u ∧
        K4Inv numThreads reach w init u ∧ u.pc a = none ∧
        (∀ b, b ≠ a → u.pc b = s0.pc b) ∧
        (∀ src : Fin 4, src ≠ r → u.mem.cell (signalAt r src) = .of .nat 11) := by
    intro rem
    induction rem with
    | zero =>
      intro s0 inv0 n hpc0 hrem hfl0 _
      have hsh0 := inv0.pcShape a; rw [hA, hpc0] at hsh0
      have hge : (k4LaneEmissions r t).length ≤ n := by omega
      have hnone : (k4LaneEmissions r t)[n]? = none := List.getElem?_eq_none hge
      obtain ⟨u1, st1, inv1, hmem1, hpc1⟩ := k4_seg_exec hinit inv0 hpc0
      refine ⟨[.agent a], u1, .cons st1 (.nil _), inv1, ?_, ?_, ?_⟩
      · rw [hpc1, Function.update_self]; simp [k4Launch, hA, hnone, Next.cursor]
      · intro b hne; rw [hpc1, Function.update_of_ne hne]
      · intro src hne; rw [hmem1]; exact hfl0 src hne
    | succ k ih =>
      intro s0 inv0 n hpc0 hrem hfl0 hen0
      have hlt : n < (k4LaneEmissions r t).length := by omega
      have hget : (k4LaneEmissions r t)[n]? = some ((k4LaneEmissions r t)[n]'hlt) := List.getElem?_eq_getElem hlt
      let em := (k4LaneEmissions r t)[n]'hlt
      obtain ⟨u1, st1, inv1, hmem1, hpc1⟩ := k4_seg_exec hinit inv0 hpc0
      have hwait1 : u1.pc a = some (.waiting em [] (fun _ => n + 1)) := by
        rw [hpc1, Function.update_self]; simp [k4Launch, hA, hget, Next.cursor, em]
      have hen1 : 1 ≤ stepCount u1 (waitCta r) 2 := by
        have hp : u1.pc (waitCta r) = s0.pc (waitCta r) := by
          rw [hpc1, Function.update_of_ne (waitCta_ne_waitLane r r t)]
        simpa [stepCount, hp] using hen0
      have hfl1 : ∀ src : Fin 4, src ≠ r → u1.mem.cell (signalAt r src) = .of .nat 11 := fun src hne => by
        rw [hmem1]; exact hfl0 src hne
      obtain ⟨u2, st2, inv2, hpc2, hoth2, hfl2⟩ := fireOne u1 inv1 n em hwait1 hget hfl1 hen1
      have hen2 : 1 ≤ stepCount u2 (waitCta r) 2 := by
        have hp := hoth2 (waitCta r) (waitCta_ne_waitLane r r t)
        simpa [stepCount, hp] using hen1
      obtain ⟨cs, u3, r3, inv3, hpc3, hoth3, hfl3⟩ := ih u2 inv2 (n + 1) hpc2 (by omega) hfl2 hen2
      refine ⟨.agent a :: .agent a :: cs, u3, .cons st1 (.cons st2 r3), inv3, hpc3, ?_, hfl3⟩
      intro b hne; rw [hoth3 b hne, hoth2 b hne, hpc1, Function.update_of_ne hne]
  have hsh := inv.pcShape a; rw [hA] at hsh
  cases hpc : s.pc a with
  | none => exact ⟨[], s, .nil _, inv, hpc, fun _ _ => rfl, hflags⟩
  | some c =>
    rw [hpc] at hsh
    cases c with
    | ready n => exact advanceFromReady ((k4LaneEmissions r t).length - n) s inv n hpc rfl hflags hentry
    | waiting e tail cont =>
      obtain ⟨rfl, n, hnLt, em, hget, hEq, rfl⟩ := hsh
      subst e
      obtain ⟨u1, st1, inv1, hpc1, hoth1, hfl1⟩ := fireOne s inv n em hpc hget hflags hentry
      have hen1 : 1 ≤ stepCount u1 (waitCta r) 2 := by
        have hp := hoth1 (waitCta r) (waitCta_ne_waitLane r r t)
        simpa [stepCount, hp] using hentry
      obtain ⟨cs, u2, r2, inv2, hpc2, hoth2, hfl2⟩ :=
        advanceFromReady ((k4LaneEmissions r t).length - (n + 1)) u1 inv1 (n + 1) hpc1 rfl hfl1 hen1
      exact ⟨.agent a :: cs, u2, .cons st1 r2, inv2, hpc2,
        fun b hne => (hoth2 b hne).trans (hoth1 b hne), hfl2⟩

private theorem k4_retire_parent {numThreads : Nat} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} (hinit : InitK4 init) (r : Fin 4)
    (s : Config Nat) (inv : K4Inv numThreads reach w init s)
    (hlanes : ∀ t < numThreads, s.pc (waitLane r t) = none) :
    ∃ cs u, Run (k4Launch numThreads reach w) s cs u ∧
      K4Inv numThreads reach w init u ∧ u.pc (waitCta r) = none ∧
      ∀ b, b ≠ waitCta r → u.pc b = s.pc b := by
  let a := waitCta r
  have hA : k4Emissions numThreads a = some (k4ParentEmissions numThreads r) := k4Emissions_waitCta numThreads r
  have hown : a.within a := by simp [a, waitCta, Agent.within, Agent.cta?]
  have retireFromReady2 : ∀ (s0 : Config Nat) (inv0 : K4Inv numThreads reach w init s0),
      s0.pc a = some (.ready 2) →
      ∃ cs u, Run (k4Launch numThreads reach w) s0 cs u ∧
        K4Inv numThreads reach w init u ∧ u.pc a = none ∧
        ∀ b, b ≠ a → u.pc b = s0.pc b := by
    intro s0 inv0 hpc0
    obtain ⟨u1, st1, inv1, _, hpc1⟩ := k4_seg_exec hinit inv0 hpc0
    refine ⟨[.agent a], u1, .cons st1 (.nil _), inv1, ?_, ?_⟩
    · rw [hpc1, Function.update_self]; simp [k4Launch, hA, k4ParentEmissions, Next.cursor]
    · intro b hne; rw [hpc1, Function.update_of_ne hne]
  have retireFromWait1 : ∀ (s0 : Config Nat) (inv0 : K4Inv numThreads reach w init s0),
      s0.pc a = some (.waiting ⟨a, ctaExit perCta (waitCtaId r) 1 numThreads, .noValue⟩ [] (fun _ => 2)) →
      exitCount numThreads s0 r = numThreads →
      ∃ cs u, Run (k4Launch numThreads reach w) s0 cs u ∧
        K4Inv numThreads reach w init u ∧ u.pc a = none ∧
        ∀ b, b ≠ a → u.pc b = s0.pc b := by
    intro s0 inv0 hpc0 hex0
    have hread := inv0.exitWord r; rw [hex0] at hread
    have st1 := step.fire (l := k4Launch numThreads reach w) hpc0 (by simpa using hown)
      (.cons (k4_event_accessible hA (by simp [k4ParentEmissions, a]))
        (k4_event_free inv0 hA (n := 1) (by simp [k4ParentEmissions, a]) (by simp [stepCount, hpc0]))
        (k4_no_pendingFence inv0 hA (by simp [k4ParentEmissions, a]))
        (Fire.wait a _ _ _ _ numThreads (by simpa [Machine.count?, ctaExit] using hread)
          (by change 1 * numThreads ≤ numThreads; omega)) (.nil _))
    have inv1 := k4_step_inv hinit inv0 st1
    obtain ⟨cs2, u2, r2, inv2, hpc2, hoth2⟩ := retireFromReady2 _ inv1 (by simp)
    exact ⟨.agent a :: cs2, u2, .cons st1 r2, inv2, hpc2,
      fun b hne => (hoth2 b hne).trans (by simp [Function.update_of_ne hne])⟩
  obtain ⟨cs1, s1, r1, inv1, hen1, hoth1⟩ := k4_parent_enter hinit r s inv
  have hex1 : exitCount numThreads s1 r = numThreads :=
    countP_range_eq_of_all numThreads _ (fun t ht => by
      have hpcT : s1.pc (waitLane r t) = none :=
        (hoth1 (waitLane r t) (waitCta_ne_waitLane r r t).symm).trans (hlanes t ht)
      simp [stepCount, hpcT])
  have hsh1 := inv1.pcShape a; rw [hA] at hsh1
  cases hpc1 : s1.pc a with
  | none => exact ⟨cs1, s1, r1, inv1, hpc1, hoth1⟩
  | some c =>
    rw [hpc1] at hsh1
    cases c with
    | ready n =>
      have hn12 : n = 1 ∨ n = 2 := by
        change 1 ≤ stepCount s1 a 2 at hen1
        simp only [stepCount, hpc1] at hen1
        simp only [k4ParentEmissions, List.length_cons, List.length_nil] at hsh1
        omega
      rcases hn12 with rfl | rfl
      · obtain ⟨u1, st1, inv2, _, hpc2⟩ := k4_seg_exec hinit inv1 hpc1
        have hwait2 : u1.pc a =
            some (.waiting ⟨a, ctaExit perCta (waitCtaId r) 1 numThreads, .noValue⟩ [] (fun _ => 2)) := by
          rw [hpc2, Function.update_self]; simp [k4Launch, hA, k4ParentEmissions, Next.cursor, a]
        have hex2 : exitCount numThreads u1 r = numThreads := by
          have : exitCount numThreads u1 r = exitCount numThreads s1 r :=
            countP_range_congr _ _ _ (fun t _ => by
              have hp : u1.pc (waitLane r t) = s1.pc (waitLane r t) := by
                rw [hpc2, Function.update_of_ne (waitCta_ne_waitLane r r t).symm]
              simp [stepCount, hp])
          exact this.trans hex1
        obtain ⟨cs3, u3, r3, inv3, hpc3, hoth3⟩ := retireFromWait1 u1 inv2 hwait2 hex2
        exact ⟨cs1 ++ .agent a :: cs3, u3, run_append r1 (.cons st1 r3), inv3, hpc3,
          fun b hne => (hoth3 b hne).trans ((by rw [hpc2, Function.update_of_ne hne] : u1.pc b = s1.pc b).trans (hoth1 b hne))⟩
      · obtain ⟨cs2, u2, r2, inv2, hpc2, hoth2⟩ := retireFromReady2 s1 inv1 hpc1
        exact ⟨cs1 ++ cs2, u2, run_append r1 r2, inv2, hpc2,
          fun b hne => (hoth2 b hne).trans (hoth1 b hne)⟩
    | waiting e tail cont =>
      obtain ⟨rfl, n, hnLt, em, hget, rfl, rfl⟩ := hsh1
      have hn1 : n = 1 := by
        change 1 ≤ stepCount s1 a 2 at hen1
        simp only [stepCount, hpc1] at hen1
        simp only [k4ParentEmissions, List.length_cons, List.length_nil] at hnLt
        omega
      subst hn1; simp [k4ParentEmissions] at hget; subst hget
      obtain ⟨cs2, u2, r2, inv2, hpc2, hoth2⟩ := retireFromWait1 s1 inv1 hpc1 hex1
      exact ⟨cs1 ++ cs2, u2, run_append r1 r2, inv2, hpc2,
        fun b hne => (hoth2 b hne).trans (hoth1 b hne)⟩

/-- Signed (K-T03.2, #154). Every reachable finite prefix of `k4Launch` can be extended to a
completed configuration (`CanCompleteFromEveryPrefix`): no reachable prefix can deadlock. -/
theorem k4_canCompleteFromEveryPrefix (numThreads : Nat) (hT : 4 ≤ numThreads)
    (reach : ShmemReach) (w : CellWrites) (init : DistState) (hinit : InitK4 init) :
    CanCompleteFromEveryPrefix (k4Launch numThreads reach w) init := by
  intro sched f run
  have inv0 := k4_run_inv hT hinit run
  -- Phase 1: retire all 4 NBI CTAs and all 4 direct CTAs
  let nbiRet := fun (r : Fin 4) (s : Config Nat) (inv : K4Inv numThreads reach w init s) =>
    k4_retire_oneStep_sender hinit (nbiCta r) (k4NbiPut r) rfl (k4Emissions_nbi numThreads r)
      (by simp [nbiCta, Agent.within, Agent.cta?]) s inv
  let dirRet := fun (r : Fin 4) (s : Config Nat) (inv : K4Inv numThreads reach w init s) =>
    k4_retire_oneStep_sender hinit (directCta r) (k4DirectPut r) rfl (k4Emissions_direct numThreads r)
      (by simp [directCta, Agent.within, Agent.cta?]) s inv
  obtain ⟨cn0, n0, rn0, in0, hn0, on0⟩ := nbiRet 0 f inv0
  obtain ⟨cn1, n1, rn1, in1, hn1, on1⟩ := nbiRet 1 n0 in0
  obtain ⟨cn2, n2, rn2, in2, hn2, on2⟩ := nbiRet 2 n1 in1
  obtain ⟨cn3, n3, rn3, in3, hn3, on3⟩ := nbiRet 3 n2 in2
  obtain ⟨cd0, d0, rd0, id0, hd0, od0⟩ := dirRet 0 n3 in3
  obtain ⟨cd1, d1, rd1, id1, hd1, od1⟩ := dirRet 1 d0 id0
  obtain ⟨cd2, d2, rd2, id2, hd2, od2⟩ := dirRet 2 d1 id1
  obtain ⟨cd3, d3, rd3, id3, hd3, od3⟩ := dirRet 3 d2 id2
  have rP1 := run_append (run_append (run_append (run_append (run_append (run_append (run_append rn0 rn1) rn2) rn3) rd0) rd1) rd2) rd3
  have hnbiDone1 : ∀ r : Fin 4, d3.pc (nbiCta r) = none := by
    intro r
    have hnd : ∀ r' : Fin 4, nbiCta r ≠ directCta r' := fun r' e => by
      have := k4Job_owner_inj (j1 := .nbi r) (j2 := .direct r') e; cases this
    have hnNe : ∀ r1 r2 : Fin 4, r1 ≠ r2 → nbiCta r1 ≠ nbiCta r2 := fun r1 r2 hne e =>
      hne (by cases k4Job_owner_inj (j1 := .nbi r1) (j2 := .nbi r2) e; rfl)
    rw [od3 _ (hnd 3), od2 _ (hnd 2), od1 _ (hnd 1), od0 _ (hnd 0)]
    fin_cases r
    · change n3.pc (nbiCta 0) = none
      rw [on3 _ (hnNe 0 3 (by decide)), on2 _ (hnNe 0 2 (by decide)), on1 _ (hnNe 0 1 (by decide))]; exact hn0
    · change n3.pc (nbiCta 1) = none
      rw [on3 _ (hnNe 1 3 (by decide)), on2 _ (hnNe 1 2 (by decide))]; exact hn1
    · change n3.pc (nbiCta 2) = none
      rw [on3 _ (hnNe 2 3 (by decide))]; exact hn2
    · exact hn3
  have hdirDone1 : ∀ r : Fin 4, d3.pc (directCta r) = none := by
    intro r
    have hdNe : ∀ r1 r2 : Fin 4, r1 ≠ r2 → directCta r1 ≠ directCta r2 := fun r1 r2 hne e =>
      hne (by cases k4Job_owner_inj (j1 := .direct r1) (j2 := .direct r2) e; rfl)
    fin_cases r
    · change d3.pc (directCta 0) = none
      rw [od3 _ (hdNe 0 3 (by decide)), od2 _ (hdNe 0 2 (by decide)), od1 _ (hdNe 0 1 (by decide))]; exact hd0
    · change d3.pc (directCta 1) = none
      rw [od3 _ (hdNe 1 3 (by decide)), od2 _ (hdNe 1 2 (by decide))]; exact hd1
    · change d3.pc (directCta 2) = none
      rw [od3 _ (hdNe 2 3 (by decide))]; exact hd2
    · exact hd3
  -- Phase 2: drain all pending transfers (all 4 NBI + 4 direct are now delivered)
  obtain ⟨cp2, s2, rP2, inv2, hpend2, hpc2⟩ := k4_drain_pending hinit d3 id3
  have hnbiDel2 : ∀ r : Fin 4, K4JobDelivered (.nbi r) s2.history := by
    intro r
    have hsent : (K4Job.nbi r).sent s2 := by
      simp [K4Job.sent, K4Job.owner, K4Job.ownerLen, K4Job.sendStep, stepCount, hpc2, hnbiDone1 r]
    by_contra hnd
    obtain ⟨⟨o, ho, _⟩, _⟩ := (inv2.jobState (.nbi r)).2.1 hsent hnd
    rw [hpend2] at ho; cases ho
  have hdirDel2 : ∀ r : Fin 4, K4JobDelivered (.direct r) s2.history := by
    intro r
    have hsent : (K4Job.direct r).sent s2 := by
      simp [K4Job.sent, K4Job.owner, K4Job.ownerLen, K4Job.sendStep, stepCount, hpc2, hdirDone1 r]
    by_contra hnd
    obtain ⟨⟨o, ho, _⟩, _⟩ := (inv2.jobState (.direct r)).2.1 hsent hnd
    rw [hpend2] at ho; cases ho
  -- Phase 3: retire all 4 relay CTAs
  have extDel : ∀ {s u : Config Nat} {cs : Schedule}, Run (k4Launch numThreads reach w) s cs u →
      ∀ j, K4JobDelivered j s.history → K4JobDelivered j u.history := by
    intro _ _ _ rRun j hj; obtain ⟨ext, hext⟩ := rRun.history_ext; rw [hext]; exact k4JobDelivered_append hj
  obtain ⟨cr0, q0, rq0, iq0, hq0, oq0⟩ := k4_retire_relay hinit 0 s2 inv2 (hnbiDel2 (otherNode 0))
  obtain ⟨cr1, q1, rq1, iq1, hq1, oq1⟩ := k4_retire_relay hinit 1 q0 iq0 (extDel rq0 _ (hnbiDel2 (otherNode 1)))
  obtain ⟨cr2, q2, rq2, iq2, hq2, oq2⟩ := k4_retire_relay hinit 2 q1 iq1 (extDel rq1 _ (extDel rq0 _ (hnbiDel2 (otherNode 2))))
  obtain ⟨cr3, q3, rq3, iq3, hq3, oq3⟩ := k4_retire_relay hinit 3 q2 iq2 (extDel rq2 _ (extDel rq1 _ (extDel rq0 _ (hnbiDel2 (otherNode 3)))))
  have rP3 := run_append (run_append (run_append rq0 rq1) rq2) rq3
  have hrelDone3 : ∀ r : Fin 4, q3.pc (relayCta r) = none := by
    intro r
    have hrNe : ∀ r1 r2 : Fin 4, r1 ≠ r2 → relayCta r1 ≠ relayCta r2 := fun r1 r2 hne e =>
      hne (relayCta_inj e)
    fin_cases r
    · change q3.pc (relayCta 0) = none
      rw [oq3 _ (hrNe 0 3 (by decide)), oq2 _ (hrNe 0 2 (by decide)), oq1 _ (hrNe 0 1 (by decide))]; exact hq0
    · change q3.pc (relayCta 1) = none
      rw [oq3 _ (hrNe 1 3 (by decide)), oq2 _ (hrNe 1 2 (by decide))]; exact hq1
    · change q3.pc (relayCta 2) = none
      rw [oq3 _ (hrNe 2 3 (by decide))]; exact hq2
    · exact hq3
  have hnbiDone3 : ∀ r : Fin 4, q3.pc (nbiCta r) = none := by
    intro r
    have hnr : ∀ r' : Fin 4, nbiCta r ≠ relayCta r' := fun r' e => by
      have := k4Job_owner_inj (j1 := .nbi r) (j2 := .relay r') e; cases this
    rw [oq3 _ (hnr 3), oq2 _ (hnr 2), oq1 _ (hnr 1), oq0 _ (hnr 0), hpc2]; exact hnbiDone1 r
  have hdirDone3 : ∀ r : Fin 4, q3.pc (directCta r) = none := by
    intro r
    have hdr : ∀ r' : Fin 4, directCta r ≠ relayCta r' := fun r' e => by
      have := k4Job_owner_inj (j1 := .direct r) (j2 := .relay r') e; cases this
    rw [oq3 _ (hdr 3), oq2 _ (hdr 2), oq1 _ (hdr 1), oq0 _ (hdr 0), hpc2]; exact hdirDone1 r
  -- Phase 4: drain all pending transfers again (now ALL 12 K4 jobs are delivered!)
  obtain ⟨cp4, s4, rP4, inv4, hpend4, hpc4⟩ := k4_drain_pending hinit q3 iq3
  have hallJobDone4 : ∀ j : K4Job, s4.pc j.owner = none := by
    intro j; rw [hpc4]
    cases j with
    | nbi r => exact hnbiDone3 r
    | direct r => exact hdirDone3 r
    | relay r => exact hrelDone3 r
  have hallDel4 : ∀ j : K4Job, K4JobDelivered j s4.history := by
    intro j
    have hsent : j.sent s4 := by
      unfold K4Job.sent; rw [stepCount, hallJobDone4 j]; cases j <;> simp [K4Job.sendStep, K4Job.ownerLen]
    by_contra hnd
    obtain ⟨⟨o, ho, _⟩, _⟩ := (inv4.jobState j).2.1 hsent hnd
    rw [hpend4] at ho; cases ho
  -- Phase 5: retire all 4 waiting CTAs and all 4 * numThreads waiting lanes
  have retireRank : ∀ (r : Fin 4) (s : Config Nat),
      K4Inv numThreads reach w init s →
      (∀ j : K4Job, K4JobDelivered j s.history) →
      ∃ cs u, Run (k4Launch numThreads reach w) s cs u ∧
        K4Inv numThreads reach w init u ∧
        (∀ j : K4Job, K4JobDelivered j u.history) ∧
        u.pc (waitCta r) = none ∧ (∀ t < numThreads, u.pc (waitLane r t) = none) ∧
        (∀ b, b ≠ waitCta r → (∀ t < numThreads, b ≠ waitLane r t) → u.pc b = s.pc b) := by
    intro r s invS hdelS
    obtain ⟨csE, sE, rE, invE, henE, hothE⟩ := k4_parent_enter hinit r s invS
    have hdelE : ∀ j : K4Job, K4JobDelivered j sE.history := fun j => extDel rE j (hdelS j)
    have hflE : ∀ src : Fin 4, src ≠ r → sE.mem.cell (signalAt r src) = .of .nat 11 := by
      intro src ne
      obtain ⟨hJdst, hJseg⟩ := jobOfPair_dst_seg r src ne
      simpa [hJdst, hJseg] using (invE.jobState (jobOfPair r src)).2.2 (hdelE _) |>.2.2.1
    have retireLanes : ∀ (k : Nat), k ≤ numThreads →
        ∀ (s0 : Config Nat), K4Inv numThreads reach w init s0 →
        1 ≤ stepCount s0 (waitCta r) 2 →
        (∀ src : Fin 4, src ≠ r → s0.mem.cell (signalAt r src) = .of .nat 11) →
        ∃ cs u, Run (k4Launch numThreads reach w) s0 cs u ∧
          K4Inv numThreads reach w init u ∧
          (∀ t < k, u.pc (waitLane r t) = none) ∧
          (∀ b, (∀ t < k, b ≠ waitLane r t) → u.pc b = s0.pc b) := by
      intro k
      induction k with
      | zero => intro _ s0 inv0 _ _; exact ⟨[], s0, .nil _, inv0, by simp, fun _ _ => rfl⟩
      | succ j ih =>
        intro hjLe s0 inv0 hen0 hfl0
        obtain ⟨csA, sA, rA, invA, hpcA, hothA, hflA⟩ :=
          k4_retire_lane hinit r j (by omega) s0 inv0 hfl0 hen0
        have henA : 1 ≤ stepCount sA (waitCta r) 2 := by
          have hp := hothA (waitCta r) (waitCta_ne_waitLane r r j)
          simpa [stepCount, hp] using hen0
        obtain ⟨csB, sB, rB, invB, hpcB, hothB⟩ := ih (by omega) sA invA henA hflA
        refine ⟨csA ++ csB, sB, run_append rA rB, invB, ?_, ?_⟩
        · intro t ht
          by_cases heq : t = j
          · subst t; exact (hothB _ (fun t' ht' e => by have := (waitLane_inj e).2; omega)).trans hpcA
          · exact hpcB t (by omega)
        · intro b hb
          exact (hothB b (fun t' ht' => hb t' (by omega))).trans (hothA b (hb j (by omega)))
    obtain ⟨csL, sL, rL, invL, hlanesL, hothL⟩ := retireLanes numThreads (le_refl _) sE invE henE hflE
    obtain ⟨csP, sP, rP, invP, hparP, hothP⟩ := k4_retire_parent hinit r sL invL hlanesL
    have rAll := run_append (run_append rE rL) rP
    refine ⟨csE ++ csL ++ csP, sP, rAll, invP, fun j => extDel rAll j (hdelS j), hparP, ?_, ?_⟩
    · intro t ht; exact (hothP _ (waitCta_ne_waitLane r r t).symm).trans (hlanesL t ht)
    · intro b hbP hbL; exact (hothP b hbP).trans ((hothL b hbL).trans (hothE b hbP))
  obtain ⟨c0, u0, ru0, iu0, hd0, wp0, wl0, o0⟩ := retireRank 0 s4 inv4 hallDel4
  obtain ⟨c1, u1, ru1, iu1, hd1, wp1, wl1, o1⟩ := retireRank 1 u0 iu0 hd0
  obtain ⟨c2, u2, ru2, iu2, hd2, wp2, wl2, o2⟩ := retireRank 2 u1 iu1 hd1
  obtain ⟨c3, u3, ru3, iu3, hd3, wp3, wl3, o3⟩ := retireRank 3 u2 iu2 hd2
  have hpend3 : u3.pending = [] := by
    cases hp : u3.pending with
    | nil => rfl
    | cons o _ =>
      have ho : o ∈ u3.pending := by rw [hp]; simp
      obtain ⟨j, _, htr, _, _, _⟩ := iu3.pendingInfo o ho
      exact ((iu3.jobState j).2.2 (hd3 j) |>.2.1 o ho htr).elim
  refine ⟨_, u3,
    run_append (run_append (run_append (run_append (run_append (run_append (run_append rP1 rP2) rP3) rP4) ru0) ru1) ru2) ru3,
    ?_, fun o ho => by rw [hpend3] at ho; cases ho⟩
  intro a
  cases he : k4Emissions numThreads a with
  | none => have hsh := iu3.pcShape a; rw [he] at hsh; exact hsh
  | some ems =>
    have hjobDone3 : ∀ j : K4Job, u3.pc j.owner = none := fun j => by
      rw [o3 _ (k4Job_owner_ne_waitCta j 3) (fun t _ => k4Job_owner_ne_waitLane j 3 t),
          o2 _ (k4Job_owner_ne_waitCta j 2) (fun t _ => k4Job_owner_ne_waitLane j 2 t),
          o1 _ (k4Job_owner_ne_waitCta j 1) (fun t _ => k4Job_owner_ne_waitLane j 1 t),
          o0 _ (k4Job_owner_ne_waitCta j 0) (fun t _ => k4Job_owner_ne_waitLane j 0 t)]
      exact hallJobDone4 j
    cases k4Role_of_some he with
    | nbi r => exact hjobDone3 (.nbi r)
    | direct r => exact hjobDone3 (.direct r)
    | relay r => exact hjobDone3 (.relay r)
    | parent r =>
      fin_cases r
      · exact (o3 _ (fun e => by cases waitCta_inj e) (fun t _ => waitCta_ne_waitLane 0 3 t)).trans
          ((o2 _ (fun e => by cases waitCta_inj e) (fun t _ => waitCta_ne_waitLane 0 2 t)).trans
            ((o1 _ (fun e => by cases waitCta_inj e) (fun t _ => waitCta_ne_waitLane 0 1 t)).trans wp0))
      · exact (o3 _ (fun e => by cases waitCta_inj e) (fun t _ => waitCta_ne_waitLane 1 3 t)).trans
          ((o2 _ (fun e => by cases waitCta_inj e) (fun t _ => waitCta_ne_waitLane 1 2 t)).trans wp1)
      · exact (o3 _ (fun e => by cases waitCta_inj e) (fun t _ => waitCta_ne_waitLane 2 3 t)).trans wp2
      · exact wp3
    | lane r t ht =>
      fin_cases r
      · exact (o3 _ (waitCta_ne_waitLane 3 0 t).symm (fun t' _ e => by cases (waitLane_inj e).1)).trans
          ((o2 _ (waitCta_ne_waitLane 2 0 t).symm (fun t' _ e => by cases (waitLane_inj e).1)).trans
            ((o1 _ (waitCta_ne_waitLane 1 0 t).symm (fun t' _ e => by cases (waitLane_inj e).1)).trans (wl0 t ht)))
      · exact (o3 _ (waitCta_ne_waitLane 3 1 t).symm (fun t' _ e => by cases (waitLane_inj e).1)).trans
          ((o2 _ (waitCta_ne_waitLane 2 1 t).symm (fun t' _ e => by cases (waitLane_inj e).1)).trans (wl1 t ht))
      · exact (o3 _ (waitCta_ne_waitLane 3 2 t).symm (fun t' _ e => by cases (waitLane_inj e).1)).trans (wl2 t ht)
      · exact wl3 t ht

/-- Signed (K-T03.2, #154). Existence of a completed, race-free execution from any valid
initial state (`Completes`). -/
theorem k4_completes (numThreads : Nat) (hT : 4 ≤ numThreads)
    (reach : ShmemReach) (w : CellWrites) (init : DistState) (hinit : InitK4 init) :
    Completes (k4Launch numThreads reach w) init := by
  obtain ⟨sched, final, run, done_⟩ :=
    k4_canCompleteFromEveryPrefix numThreads hT reach w init hinit [] _ (.nil _)
  exact ⟨sched, final, run, done_, k4_drf numThreads hT reach w init hinit sched final run⟩

#axiomsClean k4_drf
#axiomsClean k4_noFault
#axiomsClean k4_all_completed
#axiomsClean k4_implementsAll
#axiomsClean k4_canCompleteFromEveryPrefix
#axiomsClean k4_completes
#print_trust_assumptions k4_implementsAll
#print_trust_assumptions k4_canCompleteFromEveryPrefix
#print_trust_assumptions k4_completes

end
end VeriTile.Bench.T03.K4Grid

#stmtSurfaceSubset VeriTile.Bench.T03.K4Grid.k4_implementsAll ⊆
  [VeriTile.Bench.T03.Byte, VeriTile.Bench.T03.Inputs, VeriTile.Bench.T03.K4Grid.InitK4,
   VeriTile.Bench.T03.K4Grid.K4GlobalHB, VeriTile.Bench.T03.K4Grid.WrittenByK4,
   VeriTile.Bench.T03.K4Grid.k4Launch, VeriTile.Bench.T03.K4Grid.relayPhase,
   VeriTile.Bench.T03.K4Grid.waitCtaId, VeriTile.Bench.T03.Result, VeriTile.Bench.T03.signalAt,
   VeriTile.Dist.Addr, VeriTile.Dist.CellWrites, VeriTile.Dist.Config,
   VeriTile.Dist.Config.toMachine, VeriTile.Dist.Counter.value, VeriTile.Dist.DistState,
   VeriTile.Dist.DistState.cell, VeriTile.Dist.Frontend.RegionHandoff.Words.entry,
   VeriTile.Dist.Frontend.RegionHandoff.Words.exit, VeriTile.Dist.Frontend.RegionHandoff.perCta,
   VeriTile.Dist.ImplementsAll, VeriTile.Dist.Launch.initialCount, VeriTile.Dist.Machine.history,
   VeriTile.Dist.Machine.mem, VeriTile.Dist.Machine.trace, VeriTile.Dist.ShmemReach,
   VeriTile.Triton.MemCell, VeriTile.Triton.MemCell.of, VeriTile.Triton.MemCell.readAs,
   VeriTile.Triton.TileCarrier, VeriTile.Triton.TileDType.nat]

#stmtSurfaceSubset VeriTile.Bench.T03.K4Grid.k4_completes ⊆
  [VeriTile.Bench.T03.K4Grid.InitK4, VeriTile.Bench.T03.K4Grid.k4Launch, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Completes, VeriTile.Dist.DistState, VeriTile.Dist.ShmemReach]

#stmtSurfaceSubset VeriTile.Bench.T03.K4Grid.k4_canCompleteFromEveryPrefix ⊆
  [VeriTile.Bench.T03.K4Grid.InitK4, VeriTile.Bench.T03.K4Grid.k4Launch,
   VeriTile.Dist.CanCompleteFromEveryPrefix, VeriTile.Dist.CellWrites, VeriTile.Dist.DistState,
   VeriTile.Dist.ShmemReach]
