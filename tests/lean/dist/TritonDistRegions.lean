-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/common_ops.py:171-196; ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/03-inter-node-allgather.py:61-95,111-177; ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/all_to_all_single_2d.py:91-95
-- Licence: MIT
-- Changes: transcribed to Lean; K15 with K16 inlined twice with fresh argument bindings and signed rank subtraction inside each region, without its `tl.static_assert` on the flag dtype; K3 and K4 with the int8 pointer cast written at each put as the NVSHMEM byte view; D1 preserves the guarded helper and slice, followed by a reduced CTA read
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Triton.DSL.CallSignature
import VeriTile.Meta.StatementAudit
import VeriTile.Staging.Dist.TritonDistProgram
import VeriTile.Staging.Dist.ProtocolSpec
import tests.lean.dist.E2ReadsFromDetermined

/-! SIMT regions and thread branches in Triton-distributed kernels (#699, #840).
K15/K16 use whole-kernel lane programs. D1, K3 and K4 select their CTA and
lane programs from the original control flow, using signed A14. -/

namespace VeriTile.Tests.TritonDistRegions

open VeriTile.Triton VeriTile.Triton.DSL VeriTile.Dist
open VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist

private def launchArgs (a : Agent) (ranks : Nat := 2) : LaunchArgs :=
  { agent := a, numRanks := ranks, symmetric := fun _ => Bool.true
    signalRegion := fun p => if p.region = "flag" then some .int32 else none
    waitReading := .eq, order := fun _ _ => Equiv.refl _, wholeCta := Bool.true }

private def cta : Cta := ⟨0, [0]⟩

private noncomputable def emissions (args : LaunchArgs) (cuts : Nat) (body : Body) : Option (List Emission) :=
  (projectFlat args cuts body.start default).map (List.filterMap Sum.getRight?)

/-! ## Step 1: lane names and `tid` -/

private def laneStore (p : RegionName) : Body := triton {
  with dl.simt_exec_region() as (lane, size) {
    t = tid(0)
    st(p + t, $((1 : Nat)))
  }
}

private def laneStoreY (p : RegionName) : Body := triton {
  with dl.simt_exec_region() as (lane, size) {
    t = tid(1)
    st(p + t, $((1 : Nat)))
  }
}

private def ctaStore (p : RegionName) : Body := triton {
  t = tid(0)
  st(p + t, $((1 : Nat)))
}

private def lane (body : Body) (count t : Nat) : Option LaunchArgs :=
  (body.threadArgs (launchArgs (.cta cta)) count).bind (·[t]?)

/-- Every lane keeps group index 0 (tier-A decision 6), also above 32 lanes. -/
theorem laneNames : (lane (laneStore "p") 40 39).map (·.agent) = some (.thread cta 0 39) := by rfl'

set_option maxRecDepth 8192 in
/-- `tid(0)` of lane 39 is 39; the store's offset is read from it, not from the region's index. -/
theorem tidIsLane :
    ((lane (laneStore "p") 40 39).bind fun args => emissions args 1 (laneStore "p")) =
      some [⟨.thread cta 0 39, .access .store ⟨.global 0, "p", 39⟩ (.atomic .gpu .relaxed),
        .store ⟨.nat, 1⟩⟩] := by rfl'

set_option maxRecDepth 8192 in
theorem tidYUnprojected :
    ((lane (laneStoreY "p") 40 39).bind fun args => emissions args 1 (laneStoreY "p")) = none := by rfl'

set_option maxRecDepth 8192 in
theorem tidCtaUnprojected : emissions (launchArgs (.cta cta)) 1 (ctaStore "p") = none := by rfl'

/-- A warp operation remains visible under both a loop and a conditional. -/
private def warpCopy (p : RegionName) : Body := triton {
  with dl.simt_exec_region() as (lane, size) {
    for j in range(2) {
      if lane == j {
        libshmem_device.putmem_signal_nbi_warp(p, p, 8, p, 1, libshmem_device.NVSHMEM_SIGNAL_SET, 0)
      }
    }
  }
}

private def warpShuffle (p : RegionName) : Body := triton {
  with dl.simt_exec_region() as (lane, size) {
    x = __shfl_sync_i32(0xffffffff, lane, 1)
    st(p + lane, x)
  }
}

/-- Same nested loop/branch kernel shape as `warpCopy`, with the warp put
replaced by a lane store (#889). -/
private def warpCopyWithoutWarpEvent (p : RegionName) : Body := triton {
  with dl.simt_exec_region() as (lane, size) {
    for j in range(2) {
      if lane == j {
        st(p + lane, $((1 : Nat)))
      }
    }
  }
}

private def roster (body : Body) (count : Nat) : Except String Nat :=
  (body.checkedThreadArgs (launchArgs (.cta cta)) count).map List.length

/-- Probe each A14 cut independently through the public group-zero roster.
At 32 lanes the classifier is active. The first site declares whole-kernel SIMT. -/
private def rosterForCut (call : Call) : Except String Nat :=
  let site (i : Nat) (c : Call) : Node := .site {
    id := i, call := c, operands := [], dest := none, waitSource := none, operandTypes := [],
    sourceStorage := []
  }
  roster ⟨[], [], [site 0 (.simtParam Bool.false), site 1 call]⟩ 32

/-- The synthetic selector has no physical operand. The public projection retains
every source site, including its storage declaration, in the appropriate arm. -/
theorem roleSourceStorage (cta lanes : Body) (reg : RegName) :
    (match (Body.forRoles cta lanes reg).nodes with
    | [.site selector, .branch _ ts fs] =>
      selector.sourceStorage = [] ∧ ts = lanes.nodes ∧ fs = cta.nodes
    | _ => False) := ⟨rfl, rfl, rfl⟩

#axiomsClean roleSourceStorage

theorem selectRoleRoster : rosterForCut (.selectRole "role") = .ok 32 := by rfl'
theorem entryHandoffRoster : rosterForCut (.handoff Bool.true) = .ok 32 := by rfl'
theorem exitHandoffRoster : rosterForCut (.handoff Bool.false) = .ok 32 := by rfl'

#axiomsClean selectRoleRoster
#axiomsClean entryHandoffRoster
#axiomsClean exitHandoffRoster

private def warpMessage := "TritonDist: group-zero projection of 32 or more lanes cannot issue a warp-scoped operation"

example : roster (warpCopy "p") 32 = .error warpMessage := by rfl'
example : roster (warpShuffle "p") 33 = .error warpMessage := by rfl'
example : roster (warpCopy "p") 31 = .ok 31 := by rfl'
example : roster (laneStore "p") 32 = .ok 32 := by rfl'
example : (lane (warpCopy "p") 32 0).isNone = Bool.true := by rfl'

/-- #889: replacing `warpCopy`'s warp-scoped put with a lane store restores the
32-lane roster. -/
theorem warpCopyWithoutWarpEventRoster :
    roster (warpCopyWithoutWarpEvent "p") 32 = .ok 32 := by rfl'

set_option maxRecDepth 8192 in
/-- #889: in the same nested loop/branch kernel without the warp event, lane 0
projects its lane store emission at 32 lanes. -/
theorem warpCopyWithoutWarpEventProjects :
    ((lane (warpCopyWithoutWarpEvent "p") 32 0).bind fun args =>
      emissions args 1 (warpCopyWithoutWarpEvent "p")) =
      some [⟨.thread cta 0 0, .access .store ⟨.global 0, "p", 0⟩ (.atomic .gpu .relaxed),
        .store ⟨.nat, 1⟩⟩] := by rfl'

#axiomsClean warpCopyWithoutWarpEventRoster
#axiomsClean warpCopyWithoutWarpEventProjects

/-! ## Step 2: K15, a whole kernel of two SIMT regions -/

/-- K15 with K16 inlined twice (Q13 (a)); the second call passes
`symm_flags + num_ranks`. -/
private def k15Body (flags : RegionName) (localRank rank numRanks target : Nat) : Body := triton {
  with dl.simt_exec_region() as (thread_idx, block_size) {
    local_rank = $(localRank)
    rank = $((rank : Int))
    local_world_size = $(numRanks)
    symm_flags = flags + $((0 : Nat))
    target_value = $((target : Int))
    if thread_idx < local_world_size {
      local_rank_offset = rank - local_rank
      remote_ptr = dl.symm_at(symm_flags + local_rank, thread_idx + local_rank_offset)
      st(remote_ptr, target_value, scope="sys", semantic="release")
      while ld(symm_flags + thread_idx, scope="sys", semantic="acquire") != target_value { pass }
    }
    __syncthreads()
  }
  with dl.simt_exec_region() as (thread_idx, block_size) {
    local_rank = $(localRank)
    rank = $((rank : Int))
    local_world_size = $(numRanks)
    symm_flags = flags + $(numRanks)
    target_value = $((target : Int))
    if thread_idx < local_world_size {
      local_rank_offset = rank - local_rank
      remote_ptr = dl.symm_at(symm_flags + local_rank, thread_idx + local_rank_offset)
      st(remote_ptr, target_value, scope="sys", semantic="release")
      while ld(symm_flags + thread_idx, scope="sys", semantic="acquire") != target_value { pass }
    }
    __syncthreads()
  }
}

open VeriTile.Tests.E2ReadsFromDetermined in
private noncomputable def cuts (args : LaunchArgs) (pc : Cursor) (state : BlockState) :
    Nat → Option (List Group)
  | 0 => do
    guard (← pc.prepare args state).next.isNone
    return []
  | fuel + 1 => do
    let prepared ← pc.prepare args state
    let (group, rest) ← prepared.next
    guard group.readLane.isNone
    return (group.head.emission args.agent, group.tail.map (·.emission args.agent)) ::
      (← cuts args rest prepared.evaluated.state fuel)

/-- One node of `local_world_size = 2` ranks, one CTA each, two lanes. -/
private noncomputable def k15Programs (rank : Nat) :
    Option (List (Agent × List (Emission × List Emission))) := do
  let body := k15Body "flag" rank rank 2 1
  let roster ← body.threadArgs (launchArgs (.cta ⟨rank, [0]⟩)) 2
  roster.mapM fun args => return (args.agent, ← cuts args body.start default 8)

private def k15Expected (rank t : Nat) : List (Emission × List Emission) :=
  let actor := Agent.thread ⟨rank, [0]⟩ 0 t
  let phase := Counter.phase ⟨rank, [0]⟩ 0
  let round (base k : Nat) : List (Emission × List Emission) :=
    [(⟨actor, .access .store ⟨.global t, "flag", base + rank⟩ (.atomic .sys .release), .store ⟨.nat, 1⟩⟩, []),
     (⟨actor, .wait (.word ⟨.global rank, "flag", base + t⟩) .eq 1 (.atomic .sys .acquire), .noValue⟩, []),
     (⟨actor, .bump ⟨phase, .add, 1, .atomic .cta .release⟩, .noValue⟩, []),
     (⟨actor, .wait phase .ge (2 * k) (.atomic .cta .acquire), .noValue⟩, [])]
  round 0 1 ++ round 2 2

set_option maxRecDepth 8192 in
set_option maxHeartbeats 3000000 in
/-- Each lane of each rank: `st`, word wait and phase pair for each region.
The second region uses words `num_ranks` higher and phase 2. -/
theorem k15TwoRegions :
    ∀ rank : Fin 2, k15Programs rank =
      some [(.thread ⟨rank, [0]⟩ 0 0, k15Expected rank 0),
            (.thread ⟨rank, [0]⟩ 0 1, k15Expected rank 1)] := by
  intro rank
  fin_cases rank <;> rfl'

section K15
open VeriTile.Tests.E2ReadsFromDetermined

private noncomputable def k15Script (a : Agent) : Option (List Group) := do
  let programs ← k15Programs 0
  programs.findSome? fun (actor, groups) => if a = actor then some groups else none

private theorem k15Script_cases {a : Agent} {gs : List Group} (h : k15Script a = some gs) :
    (a = .thread cta 0 0 ∧ gs = k15Expected 0 0) ∨
    (a = .thread cta 0 1 ∧ gs = k15Expected 0 1) := by
  unfold k15Script at h
  change ((k15Programs ((0 : Fin 2) : Nat)).bind _) = some gs at h
  rw [k15TwoRegions 0] at h
  change ([(Agent.thread cta 0 0, k15Expected 0 0),
    (Agent.thread cta 0 1, k15Expected 0 1)].findSome?
      fun (actor, groups) => if a = actor then some groups else none) = some gs at h
  by_cases first : a = .thread cta 0 0
  · exact .inl ⟨first, by simpa [List.findSome?, first] using h.symm⟩
  · by_cases second : a = .thread cta 0 1
    · exact .inr ⟨second, by simpa [List.findSome?, first, second] using h.symm⟩
    · simp [List.findSome?, first, second] at h

private theorem k15Actor {t : Nat} {g : Group} (hg : g ∈ k15Expected 0 t)
    {e : Emission} (he : e ∈ g.1 :: g.2) : e.actor = .thread cta 0 t := by
  simp [k15Expected] at hg
  rcases hg with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    simp at he <;> subst he <;> rfl

private theorem k15NoInit {t : Nat} {g : Group} (hg : g ∈ k15Expected 0 t)
    {e : Emission} (he : e ∈ g.1 :: g.2) (transfer : Transfer) : e.event ≠ .initiate transfer := by
  simp [k15Expected] at hg
  rcases hg with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    simp at he <;> subst he <;> simp

private theorem k15Group {t : Nat} {g : Group} (hg : g ∈ k15Expected 0 t) : CASGroup g.1 g.2 := by
  simp [k15Expected] at hg
  rcases hg with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> exact .inl rfl

private noncomputable def k15EventLaunch (w : CellWrites) : Launch Nat :=
  { lineLaunch k15Script w with
    roster := fun counter => if counter = .phase cta 0 then
      (k15Programs 0).map (List.map Prod.fst) else none }

theorem k15LaunchRoster (w : CellWrites) :
    (k15EventLaunch w).roster (.phase cta 0) = some [.thread cta 0 0, .thread cta 0 1] := by
  change (if Counter.phase cta 0 = .phase cta 0 then
    (k15Programs ((0 : Fin 2) : Nat)).map (List.map Prod.fst) else none) = _
  rw [if_pos rfl, k15TwoRegions 0]
  rfl

set_option hygiene false in
local macro "k15_entry" : tactic => `(tactic| (
  refine ⟨fun b hb hc => ?_, fun cmp' k' m' ms hw hrost => ?_⟩
  · first
    | (cases hb; done)
    | (subst hb; subst hc; simp [Counter.IsBarrier] at barrier; done)
    | (subst hb; subst hc
       refine ⟨[.thread cta 0 0, .thread cta 0 1], _, k15LaunchRoster w, by decide, rfl, by simp [cta], rfl, ?_⟩
       first
       | (left; simp [Trace.arrivals, Event.bump?, cta]; done)
       | (right; refine ⟨.atomic .cta .acquire, ?_⟩; simp [Trace.arrivals, Event.bump?, cta]))
  · first
    | (cases hw; done)
    | (obtain ⟨rfl, -⟩ := hw; simp [Counter.IsBarrier] at barrier; done)
    | (obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
       obtain rfl : [.thread cta 0 0, .thread cta 0 1] = ms := Option.some.inj ((k15LaunchRoster w).symm.trans hrost)
       refine ⟨by simp [cta], rfl, ?_, ?_⟩ <;> simp [Trace.arrivals, Event.bump?, cta])))

/-- The fixed-event K15 launch (tier-A decision 7) uses the groups projected
from the source, with the CTA's two lanes on its phase counter. Since #818 B
its `rosters` field checks each lane's two rounds against that roster. -/
theorem k15LaunchSound (w : CellWrites) : SoundLaunch (k15EventLaunch w) := by
  refine line_sound_with (r := (k15EventLaunch w).roster) ?_ ?_ ?_ ?_ ?_
  · intro a gs hs g hg e he transfer
    rcases k15Script_cases hs with ⟨_, rfl⟩ | ⟨_, rfl⟩ <;> exact k15NoInit hg he transfer
  · intro a gs hs g hg
    rcases k15Script_cases hs with ⟨_, rfl⟩ | ⟨_, rfl⟩ <;> exact k15Group hg
  · intro a gs hs g hg e he
    rcases k15Script_cases hs with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> exact k15Actor hg he
  · intro a gs c hs hc
    rcases k15Script_cases hs with ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> cases hc <;> rfl
  · intro a gs hs
    rcases k15Script_cases hs with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
      refine RosterDiscipline.of_entries fun i hi c barrier => ?_ <;>
      simp only [lineEvents, k15Expected, List.flatMap_cons, List.flatMap_append, List.flatMap_nil,
        List.cons_append, List.nil_append, List.append_nil, List.map_cons, List.map_nil,
        List.length_cons, List.length_nil] at hi ⊢ <;>
      interval_cases i <;>
      simp only [List.getElem_cons_succ, List.getElem_cons_zero, List.take_succ_cons, List.take_zero,
        Event.bump?, Option.some.injEq, reduceCtorEq, Event.wait.injEq] <;>
      k15_entry

end K15

/-! ## Step 3: thread-0 branches under launch-determined branches (K4) -/

/-- K4 `all_gather_push_2d_kernel`. -/
private def k4Body (symm_ptr symm_flag : RegionName)
    (bytes_per_rank NNODES WORLD_SIZE rank signal_value : Nat) : Body := triton {
  pid = tl.program_id(0)
  thread_idx = tid(0)
  LOCAL_WORLD_SIZE = WORLD_SIZE // NNODES
  node_id = rank // LOCAL_WORLD_SIZE
  local_rank = rank % LOCAL_WORLD_SIZE
  peer_rank = pid
  peer_node_id = peer_rank // LOCAL_WORLD_SIZE
  peer_local_rank = peer_rank % LOCAL_WORLD_SIZE
  if peer_local_rank == local_rank {
    if peer_rank != rank {
      peer = peer_node_id * LOCAL_WORLD_SIZE + local_rank
      segment = rank
      libshmem_device.putmem_signal_nbi_block(
        tl.cast(symm_ptr, tl.pointer_type(tl.int8)) + segment * bytes_per_rank,
        tl.cast(symm_ptr, tl.pointer_type(tl.int8)) + segment * bytes_per_rank,
        bytes_per_rank,
        symm_flag + segment,
        signal_value,
        libshmem_device.NVSHMEM_SIGNAL_SET,
        peer)
    } else {
      if thread_idx < WORLD_SIZE and thread_idx != rank {
        libshmem_device.signal_wait_until(
          symm_flag + thread_idx,
          libshmem_device.NVSHMEM_CMP_EQ,
          signal_value)
      }
      __syncthreads()
    }
  } else {
    peer = node_id * LOCAL_WORLD_SIZE + peer_local_rank
    segment = peer_node_id * LOCAL_WORLD_SIZE + local_rank
    if peer_node_id != node_id {
      if thread_idx == 0 {
        libshmem_device.signal_wait_until(
          symm_flag + segment,
          libshmem_device.NVSHMEM_CMP_EQ,
          signal_value)
      }
      __syncthreads()
    }
    libshmem_device.putmem_signal_block(
      tl.cast(symm_ptr, tl.pointer_type(tl.int8)) + segment * bytes_per_rank,
      tl.cast(symm_ptr, tl.pointer_type(tl.int8)) + segment * bytes_per_rank,
      bytes_per_rank,
      symm_flag + segment,
      signal_value,
      libshmem_device.NVSHMEM_SIGNAL_SET,
      peer)
  }
}

/-- Two nodes of two ranks; rank 0; 2-byte segments; signal value 1. -/
private def k4 : Body := k4Body "buf" "flag" 2 2 4 0 1

private def k4Args (pid : Nat) : LaunchArgs :=
  { launchArgs (.cta ⟨0, [pid]⟩) 4 with
    signalRegion := fun p => if p.region = "flag" then some (.nvshmem Bool.true) else none
    collectiveReady := fun _ => Bool.true
    byteRange := fun _ addr offset count =>
      some ((List.range count).map fun i => { addr with offset := addr.offset + offset.getD 0 + i }) }

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1500000 in
/-- CTA 3 of rank 0 takes the intra-node branch with `peer_node_id != node_id`:
thread 0's wait (actor `.thread c 0 0`), the A13 CTA phase pair, then the CTA's
`putmem_signal_block` of segment 2 to rank 1. -/
theorem k4IntraNode :
    let c : Cta := ⟨0, [3]⟩
    emissions (k4Args 3) 4 k4 =
      some [⟨.thread c 0 0, .wait (.word ⟨.global 0, "flag", 2⟩) .eq 1 (.shmem .acquire), .noValue⟩,
        ⟨.cta c, .bump ⟨.phase c 0, .add, 1, .atomic .cta .release⟩, .noValue⟩,
        ⟨.cta c, .wait (.phase c 0) .ge 1 (.atomic .cta .acquire), .noValue⟩,
        ⟨.cta c, .initiate ⟨[⟨.global 0, "buf", 4⟩, ⟨.global 0, "buf", 5⟩],
          [⟨.global 1, "buf", 4⟩, ⟨.global 1, "buf", 5⟩], Bool.false,
          some ⟨.word ⟨.global 1, "flag", 2⟩, .set, 1, .shmem .release⟩⟩, .noValue⟩] := by rfl'

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1500000 in
/-- CTA 0 of rank 0 reaches the per-thread wait, which needs a region fork
(#840). A launch without private words cannot enter this branch. -/
theorem k4WithoutPrivateWords : emissions (k4Args 0) 4 k4 = none := by rfl'

-- The elected wait requires its source-side barrier before later CTA work.
/-- error: TritonDist: thread-0 wait requires a CTA __syncthreads() before the next CTA statement -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  thread_idx = tid(0)
  if thread_idx == 0 {
    libshmem_device.signal_wait_until(p, libshmem_device.NVSHMEM_CMP_EQ, 7)
  }
  with dl.simt_exec_region() as (lane, size) {
    st(p + lane, $((1 : Nat)))
  }
}

-- K4 wait-to-put path with its barrier removed.
/-- error: TritonDist: thread-0 wait requires a CTA __syncthreads() before the next CTA statement -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  lane = tid(0)
  if lane == 0 {
    libshmem_device.signal_wait_until(p, libshmem_device.NVSHMEM_CMP_EQ, 7)
  }
  libshmem_device.putmem_signal_block(p, p, 8, p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
}

-- A store before the CTA barrier.
/-- error: TritonDist: thread-0 wait requires a CTA __syncthreads() before the next CTA statement -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  lane = tid(0)
  if lane == 0 {
    libshmem_device.signal_wait_until(p, libshmem_device.NVSHMEM_CMP_EQ, 7)
  }
  tl.store(p, 1)
  __syncthreads()
}

-- The enclosing CTA resumes after an inner wait.
/-- error: TritonDist: thread-0 wait requires a CTA __syncthreads() before the next CTA statement -/
#guard_msgs in
example (p : RegionName) (k : Nat) : Body := triton {
  lane = tid(0)
  if $(k) == 1 {
    if lane == 0 {
      libshmem_device.signal_wait_until(p, libshmem_device.NVSHMEM_CMP_EQ, 7)
    }
  }
  libshmem_device.putmem_signal_block(p, p, 8, p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
}

-- A conditional wait inside the thread-zero branch still requires a CTA barrier.
/-- error: TritonDist: thread-0 wait requires a CTA __syncthreads() before the next CTA statement -/
#guard_msgs in
example (p : RegionName) (k : Nat) : Body := triton {
  lane = tid(0)
  if lane == 0 {
    if $(k) == 1 {
      libshmem_device.signal_wait_until(p, libshmem_device.NVSHMEM_CMP_EQ, 7)
    }
  }
  libshmem_device.putmem_signal_block(p, p, 8, p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
}

-- The barrier appears in only one arm.
/-- error: TritonDist: thread-0 wait requires a CTA __syncthreads() before the next CTA statement -/
#guard_msgs in
example (p : RegionName) (k : Nat) : Body := triton {
  lane = tid(0)
  if lane == 0 {
    libshmem_device.signal_wait_until(p, libshmem_device.NVSHMEM_CMP_EQ, 7)
  }
  if $(k) == 1 {
    __syncthreads()
  }
  libshmem_device.putmem_signal_block(p, p, 8, p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
}

-- Scalar-only CTA statements are also refused.
/-- error: TritonDist: thread-0 wait requires a CTA __syncthreads() before the next CTA statement -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  lane = tid(0)
  if lane == 0 {
    libshmem_device.signal_wait_until(p, libshmem_device.NVSHMEM_CMP_EQ, 7)
  }
  v = tl.program_id(0)
  __syncthreads()
}

-- W4 permits two consecutive thread-zero waits before the barrier.
example (p : RegionName) : Body := triton {
  lane = tid(0)
  if lane == 0 {
    libshmem_device.signal_wait_until(p, libshmem_device.NVSHMEM_CMP_EQ, 7)
  }
  if lane == 0 {
    libshmem_device.signal_wait_until(p, libshmem_device.NVSHMEM_CMP_EQ, 7)
  }
  __syncthreads()
  libshmem_device.putmem_signal_block(p, p, 8, p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
}

-- #1577 item 2 (region-free elected-signal after-side check): CTA work after an
-- elected thread-0 `signal_op` requires a closing CTA `__syncthreads()` or
-- cooperative `barrier_on_this_grid` (optionally preceded by `quiet()`).
/-- error: TritonDist: thread-0 release requires a CTA __syncthreads() or cooperative barrier_on_this_grid before subsequent CTA work -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  lane = tid(0)
  if lane == 0 {
    libshmem_device.signal_op(p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
  }
  libshmem_device.putmem_signal_block(p, p, 8, p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
}

-- #1577 item 2 probe: elected signal followed by CTA `tl.store` without barrier.
/-- error: TritonDist: thread-0 release requires a CTA __syncthreads() or cooperative barrier_on_this_grid before subsequent CTA work -/
#guard_msgs in
example (p q : RegionName) : Body := triton {
  lane = tid(0)
  if lane == 0 {
    libshmem_device.signal_op(p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
  }
  tl.store(q, 0)
}

-- #1577 item 2 probe: `quiet()` without a closing exit barrier before CTA work.
/-- error: TritonDist: thread-0 release requires a CTA __syncthreads() or cooperative barrier_on_this_grid before subsequent CTA work -/
#guard_msgs in
example (p q : RegionName) : Body := triton {
  lane = tid(0)
  if lane == 0 {
    libshmem_device.signal_op(p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
  }
  libshmem_device.quiet()
  tl.store(q, 0)
}

-- #1577 item 2 probe: trailing `quiet()` after elected release without closing barrier.
/-- error: TritonDist: thread-0 release with quiet() requires a closing CTA __syncthreads() or cooperative barrier_on_this_grid -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  lane = tid(0)
  if lane == 0 {
    libshmem_device.signal_op(p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
  }
  libshmem_device.quiet()
}

-- #1577 item 2 probe: non-cooperative `barrier_on_this_grid` does not discharge exit.
/-- error: TritonDist: thread-0 release requires a CTA __syncthreads() or cooperative barrier_on_this_grid before subsequent CTA work -/
#guard_msgs in
example (p q g : RegionName) : Body := triton {
  lane = tid(0)
  if lane == 0 {
    libshmem_device.signal_op(p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
  }
  libshmem_device.quiet()
  barrier_on_this_grid(g, false)
  tl.store(q, 0)
}

-- #1577 item 2 probe: one-armed barrier leaves the else arm unbarriered.
/-- error: TritonDist: thread-0 release requires a CTA __syncthreads() or cooperative barrier_on_this_grid before subsequent CTA work -/
#guard_msgs in
example (p q : RegionName) (branch : Nat) : Body := triton {
  lane = tid(0)
  if lane == 0 {
    libshmem_device.signal_op(p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
  }
  libshmem_device.quiet()
  if $(branch) == 0 {
    __syncthreads()
  }
  tl.store(q, 0)
}

-- #1577 item 2 probe: loop back-edge without a closing barrier before the next iteration's CTA store.
/-- error: TritonDist: thread-0 release requires a CTA __syncthreads() or cooperative barrier_on_this_grid before subsequent CTA work -/
#guard_msgs in
example (p q : RegionName) : Body := triton {
  lane = tid(0)
  for i in range(2) {
    tl.store(q + i, 1)
    __syncthreads()
    if lane == 0 {
      libshmem_device.signal_op(p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
    }
  }
}

-- #1577 item 2 reverse controls:
-- (a) terminal elected signal with no subsequent CTA work is accepted.
example (p : RegionName) : Body := triton {
  lane = tid(0)
  if lane == 0 {
    libshmem_device.signal_op(p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
  }
}

-- (b) `quiet()` then closing `__syncthreads()` discharges subsequent CTA communication (#1654 option B).
example (p : RegionName) : Body := triton {
  lane = tid(0)
  if lane == 0 {
    libshmem_device.signal_op(p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
  }
  libshmem_device.quiet()
  __syncthreads()
  libshmem_device.putmem_signal_block(p, p, 8, p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
}

-- (c) A13 reading-3 exit window (`quiet()` then `__syncthreads()`) discharges subsequent CTA work.
example (p q : RegionName) : Body := triton {
  lane = tid(0)
  if lane == 0 {
    libshmem_device.signal_op(p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
  }
  libshmem_device.quiet()
  __syncthreads()
  tl.store(q, 0)
}

-- (d) `quiet()` then cooperative `barrier_on_this_grid` discharges subsequent CTA work.
example (p q g : RegionName) : Body := triton {
  lane = tid(0)
  if lane == 0 {
    libshmem_device.signal_op(p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
  }
  libshmem_device.quiet()
  barrier_on_this_grid(g, true)
  tl.store(q, 0)
}

-- (e) Conditional elected release discharged by `quiet()` then closing `__syncthreads()` before CTA work (#1654 option B).
example (p q : RegionName) (branch : Nat) : Body := triton {
  lane = tid(0)
  if $(branch) == 0 {
    if lane == 0 {
      libshmem_device.signal_op(p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
    }
  }
  libshmem_device.quiet()
  __syncthreads()
  tl.store(q, 1)
}

-- #1654 (DL-38 option B) negative probes: every non-final 2B `signal_op` requires `quiet()`
-- before the closing barrier or before any subsequent `signal_op`.

-- Non-terminal `signal_op` -> `__syncthreads()` (no `quiet()`) -> `putmem_signal_block` (former (b) shape).
/-- error: TritonDist: thread-0 release requires libshmem_device.quiet() before the closing CTA __syncthreads() or cooperative barrier_on_this_grid -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  lane = tid(0)
  if lane == 0 {
    libshmem_device.signal_op(p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
  }
  __syncthreads()
  libshmem_device.putmem_signal_block(p, p, 8, p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
}

-- Conditional elected release -> `__syncthreads()` (no `quiet()`) -> `tl.store` (former (e) shape).
/-- error: TritonDist: thread-0 release requires libshmem_device.quiet() before the closing CTA __syncthreads() or cooperative barrier_on_this_grid -/
#guard_msgs in
example (p q : RegionName) (branch : Nat) : Body := triton {
  lane = tid(0)
  if $(branch) == 0 {
    if lane == 0 {
      libshmem_device.signal_op(p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
    }
  }
  __syncthreads()
  tl.store(q, 1)
}

-- Conditional `quiet()` leaves the else arm unquieted before `__syncthreads()`.
/-- error: TritonDist: thread-0 release requires libshmem_device.quiet() before the closing CTA __syncthreads() or cooperative barrier_on_this_grid -/
#guard_msgs in
example (p q : RegionName) (branch : Nat) : Body := triton {
  lane = tid(0)
  if lane == 0 {
    libshmem_device.signal_op(p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
  }
  if $(branch) == 0 {
    libshmem_device.quiet()
  }
  __syncthreads()
  tl.store(q, 1)
}

-- Two consecutive elected `signal_op` branches with no `quiet()` + closing barrier between them.
/-- error: TritonDist: thread-0 release requires libshmem_device.quiet() and a closing CTA __syncthreads() or cooperative barrier_on_this_grid before another signal_op -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  lane = tid(0)
  if lane == 0 {
    libshmem_device.signal_op(p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
  }
  if lane == 0 {
    libshmem_device.signal_op(p, 8, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
  }
}

-- Two `signal_op` calls inside one `if lane == 0` branch.
/-- error: TritonDist: thread-0 release requires libshmem_device.quiet() and a closing CTA __syncthreads() or cooperative barrier_on_this_grid before another signal_op -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  lane = tid(0)
  if lane == 0 {
    libshmem_device.signal_op(p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
    libshmem_device.signal_op(p, 8, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
  }
}

-- A `range(2)` loop with an elected `signal_op` and `__syncthreads()` (no `quiet()`).
/-- error: TritonDist: thread-0 release requires libshmem_device.quiet() before the closing CTA __syncthreads() or cooperative barrier_on_this_grid -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  lane = tid(0)
  for i in range(2) {
    if lane == 0 {
      libshmem_device.signal_op(p + i, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
    }
    __syncthreads()
  }
}

-- A `range(2)` loop with an elected `signal_op` and no `quiet()` or barrier (refused on back-edge).
/-- error: TritonDist: thread-0 release requires libshmem_device.quiet() and a closing CTA __syncthreads() or cooperative barrier_on_this_grid before another signal_op -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  lane = tid(0)
  for i in range(2) {
    if lane == 0 {
      libshmem_device.signal_op(p + i, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
    }
  }
}

-- #1654 (DL-38 option B) positive controls:
-- P1: terminal elected `signal_op` followed only by a closing `__syncthreads()` (no subsequent CTA work or `signal_op`) is accepted.
example (p : RegionName) : Body := triton {
  lane = tid(0)
  if lane == 0 {
    libshmem_device.signal_op(p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
  }
  __syncthreads()
}

-- P1 (cooperative barrier): terminal elected `signal_op` followed only by cooperative `barrier_on_this_grid` is accepted.
example (p g : RegionName) : Body := triton {
  lane = tid(0)
  if lane == 0 {
    libshmem_device.signal_op(p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
  }
  barrier_on_this_grid(g, true)
}

-- P1 + CTA work: terminal-looking `signal_op` + `__syncthreads()` followed by `tl.store` is refused (no `quiet()`).
/-- error: TritonDist: thread-0 release requires libshmem_device.quiet() before the closing CTA __syncthreads() or cooperative barrier_on_this_grid -/
#guard_msgs in
example (p q : RegionName) : Body := triton {
  lane = tid(0)
  if lane == 0 {
    libshmem_device.signal_op(p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
  }
  __syncthreads()
  tl.store(q, 1)
}

-- P1 + second elected `signal_op`: `signal_op` + `__syncthreads()` (no `quiet()`) followed by a second `signal_op` is refused.
/-- error: TritonDist: thread-0 release requires libshmem_device.quiet() before the closing CTA __syncthreads() or cooperative barrier_on_this_grid -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  lane = tid(0)
  if lane == 0 {
    libshmem_device.signal_op(p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
  }
  __syncthreads()
  if lane == 0 {
    libshmem_device.signal_op(p, 8, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
  }
}

-- Two elected `signal_op` branches separated by `quiet(); __syncthreads()` are accepted.
example (p : RegionName) : Body := triton {
  lane = tid(0)
  if lane == 0 {
    libshmem_device.signal_op(p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
  }
  libshmem_device.quiet()
  __syncthreads()
  if lane == 0 {
    libshmem_device.signal_op(p, 8, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
  }
}

-- Conditional elected `signal_op` followed by `quiet(); __syncthreads()` and a second terminal
-- elected `signal_op` is accepted.
example (p : RegionName) (branch : Nat) : Body := triton {
  lane = tid(0)
  if $(branch) == 0 {
    if lane == 0 {
      libshmem_device.signal_op(p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
    }
  }
  libshmem_device.quiet()
  __syncthreads()
  if lane == 0 {
    libshmem_device.signal_op(p, 8, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
  }
}

-- A second thread-zero signal does not discharge the first wait.
/-- error: TritonDist: thread-0 wait requires a CTA __syncthreads() before the next CTA statement -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  lane = tid(0)
  if lane == 0 {
    libshmem_device.signal_wait_until(p, libshmem_device.NVSHMEM_CMP_EQ, 7)
  }
  if lane == 0 {
    libshmem_device.signal_op(p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
  }
  libshmem_device.putmem_signal_block(p, p, 8, p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
}

/-! ## Q5(d): a CTA fence, load, store or communication after the barrier cannot
be published by thread zero. The scalar computations in W4 do not invalidate it. -/

private def releaseAfterScalar (p : RegionName) : Body := triton {
  lane = tid(0)
  __syncthreads()
  peer = tl.program_id(0) + 1
  if lane == 0 {
    libshmem_device.signal_op(p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, peer)
  }
}

example : ((emissions (k4Args 0) 3 (releaseAfterScalar "flag")).map
    (List.map (·.event))) = some [
      .bump ⟨.phase cta 0,.add,1,.atomic .cta .release⟩,
      .wait (.phase cta 0) .ge 1 (.atomic .cta .acquire),
      .bump ⟨.word ⟨.global 1,"flag",0⟩,.set,7,.shmem .release⟩] := by rfl'

-- #1654 (DL-38 option B): an unquieted `range` loop of `signal_op` calls inside a
-- single 2B thread-0 branch is refused (A13 reading 3 still admits such loops when
-- checked by `CheckedLaneScope` with `quiet(); __syncthreads()`).
/-- error: TritonDist: thread-0 release requires libshmem_device.quiet() and a closing CTA __syncthreads() or cooperative barrier_on_this_grid before another signal_op -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  lane = tid(0)
  __syncthreads()
  n = tl.program_id(0) + 2
  if lane == 0 {
    for i in range(n) {
      libshmem_device.signal_op(p + i, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
    }
  }
}

-- A `range` loop of waits in the thread-0 branch (no `signal_op`) remains accepted by `threadSignalTree`.
private def waitLoop (p : RegionName) : Body := triton {
  lane = tid(0)
  __syncthreads()
  n = tl.program_id(0) + 2
  if lane == 0 {
    for i in range(n) {
      libshmem_device.signal_wait_until(p + i, libshmem_device.NVSHMEM_CMP_EQ, 7)
    }
  }
}

example : ((emissions (k4Args 0) 8 (waitLoop "flag")).map
    (List.map (·.event))) = some [
      .bump ⟨.phase cta 0,.add,1,.atomic .cta .release⟩,
      .wait (.phase cta 0) .ge 1 (.atomic .cta .acquire),
      .wait (.word ⟨.global 0,"flag",0⟩) .eq 7 (.shmem .acquire),
      .wait (.word ⟨.global 0,"flag",1⟩) .eq 7 (.shmem .acquire)] := by rfl'

-- Reverse control: a loop header that reads the thread index elects no thread.
/-- error: TritonDist: implicit region requires a closing __syncthreads before CTA work -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  lane = tid(0)
  __syncthreads()
  if lane == 0 {
    for i in range(lane + 1) {
      libshmem_device.signal_op(p + i, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
    }
  }
}

-- Reverse control: a loop header that reads CTA memory is refused, as an `if`
-- condition that does.
/-- error: TritonDist: thread-0 release operands must not perform a CTA memory access -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  lane = tid(0)
  __syncthreads()
  if lane == 0 {
    for i in range(tl.load(p)) {
      libshmem_device.signal_op(p + i, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
    }
  }
}

-- Reverse control: a store in the loop body is not a signal.
/-- error: TritonDist: implicit region requires a closing __syncthreads before CTA work -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  lane = tid(0)
  __syncthreads()
  if lane == 0 {
    for i in range(2) {
      tl.store(p + i, 1)
    }
  }
}

-- Decision bm B: the original T04 handoff has no source CTA barrier.
/-- error: TritonDist: thread-0 release requires a CTA __syncthreads() after the last CTA event or memory access -/
#guard_msgs in
example (dst src flag : RegionName) : Body := triton {
  lane = tid(0)
  libshmem_device.putmem_nbi_block(dst, src, 1, 1)
  libshmem_device.fence()
  if lane == 0 { libshmem_device.signal_op(flag, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1) }
}

/-- error: TritonDist: thread-0 release requires a CTA __syncthreads() after the last CTA event or memory access -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  lane = tid(0)
  __syncthreads()
  libshmem_device.fence()
  if lane == 0 {
    libshmem_device.signal_op(p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
  }
}

/-- error: TritonDist: thread-0 release requires a CTA __syncthreads() after the last CTA event or memory access -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  tl.store(p, 1)
  lane = tid(0)
  if lane == 0 {
    libshmem_device.signal_op(p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
  }
}

/-- error: TritonDist: thread-0 release requires a CTA __syncthreads() after the last CTA event or memory access -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  lane = tid(0)
  __syncthreads()
  unused = tl.load(p)
  if lane == 0 {
    libshmem_device.signal_op(p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
  }
}

/-- A later barrier on every arm discharges preceding work. -/
example (p : RegionName) (branch : Nat) : Body := triton {
  lane = tid(0)
  tl.store(p, 1)
  if $(branch) == 0 { __syncthreads() } else { __syncthreads() }
  if lane == 0 {
    libshmem_device.signal_op(p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
  }
}

/-- error: TritonDist: thread-0 branch requires launch-determined enclosing conditions -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  status = ld(p, scope="gpu", semantic="acquire")
  renamed = status + 1
  lane = tid(0)
  if renamed == 2 {
    if lane == 0 {
      libshmem_device.signal_wait_until(p, libshmem_device.NVSHMEM_CMP_EQ, 7)
    }
  }
  __syncthreads()
}

/-- error: TritonDist: thread-0 branch requires launch-determined enclosing conditions -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  status = tl.load(p)
  use_wait = 0
  if status == 1 { use_wait = 1 }
  lane = tid(0)
  if use_wait == 1 {
    if lane == 0 {
      libshmem_device.signal_wait_until(p, libshmem_device.NVSHMEM_CMP_EQ, 7)
    }
  }
  __syncthreads()
}

#axiomsClean laneNames
#axiomsClean tidIsLane
#axiomsClean tidYUnprojected
#axiomsClean tidCtaUnprojected
#axiomsClean k15TwoRegions
#axiomsClean k15LaunchRoster
#axiomsClean k4IntraNode
#axiomsClean k4WithoutPrivateWords
#axiomsClean k15LaunchSound

/-! ## A14 source-level fork and join -/
open VeriTile.Dist.Frontend.RegionHandoff (perCta)
private def roleArgs (c : Cta) (lane : Option Nat := none) : LaunchArgs :=
  { k4Args (c.pid.getD 0 0) with
    signalRegion := fun p => if p.region = "casFlag" then some .int32 else (k4Args 0).signalRegion p
    agent := lane.elim (.cta c) (.thread c 0)
    wholeCta := lane.isNone, threadCount := 2
    handoffWords := some ⟨perCta, Frontend.RegionHandoff.perCta_separated⟩ }

private def one (a : Agent) (e : Event) : Emission × List Emission := (⟨a,e,.noValue⟩,[])
private def ctaPair (c : Cta) : List (Emission × List Emission) :=
  [one (.cta c) (Frontend.RegionHandoff.ctaEntry perCta c),
   one (.cta c) (Frontend.RegionHandoff.ctaExit perCta c 1 2)]

private noncomputable def roleCuts (b : Body) (c : Cta) (t : Option Nat) (fuel : Nat) :=
  cuts (roleArgs c t) b.start { (default : BlockState) with pids := DistState.programIds c.pid } fuel

/-- D1: scalar PID and the actual :93 K11 helper under its launch guard,
followed by a CTA read of the receive buffer. -/
private def d1 (buf flags : RegionName) (r : Nat) (intra : Bool) : Body := triton {
  pid = tl.program_id(0)
  IS_INTRA_NODE = $((if intra then 1 else 0 : Nat)) == 1
  if IS_INTRA_NODE {
    barrier_all_intra_node_atomic_cas_block($(r), $(r), $((2 : Nat)), flags + pid * $((2 : Nat)))
  }
  received = tl.load(buf + pid)
}

private def d1Thread (c : Cta) (t : Nat) : List (Emission × List Emission) :=
  let a := Agent.thread c 0 t
  let offset := c.pid.getD 0 0 * 2
  let send := Counter.word ⟨.global t,"casFlag",offset + c.rank⟩
  let recv := Counter.word ⟨.global c.rank,"casFlag",offset + t⟩
  [one a (Frontend.RegionHandoff.threadEntry perCta c 1),
   (⟨a,.wait send .eq 0 (.atomic .sys .relaxed),.noValue⟩,
    [⟨a,.bump ⟨send,.set,1,.atomic .sys .release⟩,.noValue⟩]),
   (⟨a,.wait recv .eq 1 (.atomic .sys .acquire),.noValue⟩,
    [⟨a,.bump ⟨recv,.set,0,.atomic .sys .relaxed⟩,.noValue⟩]),
   one a (.bump ⟨.phase c 0,.add,1,.atomic .cta .release⟩),
   one a (.wait (.phase c 0) .ge 2 (.atomic .cta .acquire)),
   one a (Frontend.RegionHandoff.threadExit perCta c)]

set_option maxRecDepth 16000 in
set_option maxHeartbeats 3000000 in
theorem d1Projected (rank pid lane : Fin 2) :
    let c : Cta := ⟨rank,[pid]⟩
    let body := d1 "recv" "casFlag" rank Bool.true
    roleCuts body c none 2 = some (ctaPair c) ∧
    roleCuts body c (some lane) 6 = some (d1Thread c lane) := by
  fin_cases rank <;> fin_cases pid <;> fin_cases lane <;> exact ⟨by rfl',by rfl'⟩

/-- #1097 form 6: launch-determined rank and world size may be replayed
inside an explicit region. The two calls do not issue events (E-TD6). -/
private def launchQuerySignature : CallSignature where
  pointers := [("p", .i32)]
  scalars := []
  constexpr := []

private def launchQueriesInRegion (p : RegionName) : Body :=
  with_triton_signature launchQuerySignature in triton {
    rank = dl.rank()
    world_size = dl.num_ranks()
    index_base = rank * world_size
    with dl.simt_exec_region() as (lane, size) {
      st(p + index_base + lane, rank + world_size)
    }
  }

private def launchQueryLane (c : Cta) (t : Nat) : List (Emission × List Emission) :=
  let a := Agent.thread c 0 t
  [one a (Frontend.RegionHandoff.threadEntry perCta c 1),
   (⟨a, .access .store ⟨.global c.rank, "p", c.rank * 4 + t⟩ (.atomic .gpu .relaxed),
      .store ⟨.nat, c.rank + 4⟩⟩, []),
   one a (Frontend.RegionHandoff.threadExit perCta c)]

set_option maxRecDepth 16000 in
set_option maxHeartbeats 3000000 in
theorem launchQueriesReplay (rank : Fin 4) (lane : Fin 2) :
    let c : Cta := ⟨rank, [0]⟩
    roleCuts (launchQueriesInRegion "p") c none 2 = some (ctaPair c) ∧
    roleCuts (launchQueriesInRegion "p") c (some lane) 3 = some (launchQueryLane c lane) := by
  fin_cases rank <;> fin_cases lane <;> exact ⟨by rfl', by rfl'⟩

#axiomsClean launchQueriesReplay

/-- Both roles actually bind the source query registers before the handoff.
The lane event check above additionally checks the derived address and value. -/
private noncomputable def initialLaunchQueries (c : Cta) (lane : Option Nat) :
    Option (Nat × Nat) := do
  let body := launchQueriesInRegion "p"
  let cut ← body.start.prepare (roleArgs c lane)
    { (default : BlockState) with pids := DistState.programIds c.pid }
  let rank ← cut.evaluated.state.regs .nat [] "rank"
  let size ← cut.evaluated.state.regs .nat [] "world_size"
  return (rank.data PUnit.unit, size.data PUnit.unit)

set_option maxRecDepth 16000 in
set_option maxHeartbeats 3000000 in
theorem launchQueriesAtBothRoles (rank : Fin 4) (lane : Fin 2) :
    let c : Cta := ⟨rank, [0]⟩
    initialLaunchQueries c none = some (rank.val, 4) ∧
    initialLaunchQueries c (some lane) = some (rank.val, 4) := by
  fin_cases rank <;> fin_cases lane <;> exact ⟨by rfl', by rfl'⟩

#axiomsClean launchQueriesAtBothRoles

-- An unmodified CTA load is still rejected.
/-- error: TritonDist: region input depends on CTA memory or an event -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  tl.region p = tl.int32
  loaded = tl.load(p)
  with dl.simt_exec_region() as (lane, size) { st(p + lane, loaded) }
}

-- Real CTA memory still cannot be replayed through the region input cut.
/-- error: TritonDist: region input depends on CTA memory or an event -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  tl.region p = tl.int32
  rank = dl.rank()
  loaded = tl.load(p)
  index_base = rank + loaded
  with dl.simt_exec_region() as (lane, size) { st(p + lane, index_base) }
}

-- An event-derived result is still tainted, even when mixed with a launch query.
/-- error: TritonDist: region input depends on CTA memory or an event -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  tl.region p = tl.int32
  rank = dl.rank()
  loaded = ld(p, scope="gpu", semantic="acquire")
  index_base = rank + loaded
  with dl.simt_exec_region() as (lane, size) { st(p + lane, index_base) }
}

/-! #1097 form 3a: the pasted Python suite has exactly the brace semantics. -/
private def nestedBrace (p : RegionName) : Body := with_triton_signature launchQuerySignature in triton {
  rank = dl.rank()
  if rank < 2 {
    with dl.simt_exec_region() as (lane, size) {
      for idx in range(lane, 4, size) {
        if idx < 3 {
          st(p + idx, rank)
        }
      }
    }
  }
}

private def nestedColon (p : RegionName) : Body := with_triton_signature launchQuerySignature in triton {
  rank = dl.rank()
  if rank < 2:
    # The pinned exchange has a nested runtime range and condition.
    with dl.simt_exec_region() as (lane, size):
      for idx in range(lane, 4, size):
        if idx < 3:
          st(p + idx, rank)
}

theorem colonRegionMatchesBrace (p : RegionName) : nestedColon p = nestedBrace p := rfl
#axiomsClean colonRegionMatchesBrace

/-- error: expected an indented Triton suite -/
#guard_msgs in
example (p : RegionName) : Body := with_triton_signature launchQuerySignature in triton {
  with dl.simt_exec_region() as (lane, size):
  st(p + lane, 1)
}

private def regionConstSig : CallSignature :=
  {launchQuerySignature with constexpr := ["N"]}

/-- error: runtime assignment shadows an integer constexpr -/
#guard_msgs in
example (p : RegionName) (N : Nat) : Body := with_triton_signature regionConstSig in triton {
  with dl.simt_exec_region() as (lane, size):
    N = 2
    st(p + lane, N)
}

-- The exact dl.* branch of scalarExpr must reject an event result.
/-- error: TritonDist: region input depends on CTA memory or an event -/
#guard_msgs in
example (p flag : RegionName) : Body := triton {
  tl.region p = tl.int32, flag = tl.int32
  rank = dl.rank()
  token = dl.wait(flag, 1, "gpu", "acquire", waitValue=1)
  index_base = rank + token
  with dl.simt_exec_region() as (lane, size) { st(p + lane, index_base) }
}

/-! D3 refusal inventory row 3 (#1534): a region in a launch-bounded loop is
checked a second time from the loop's end flow, where every name the region
wrote is CTA data. A local bound on both arms of an if/else (the lowered
`val = a if c else b` of a lane callee), or inside a loop body before its use,
is not a region input. -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  tl.region p = tl.int32
  rank = dl.rank()
  for nid in range(2) {
    with dl.simt_exec_region() as (lane, size) {
      if lane < 3 { val = rank } else { val = 0 }
      st(p + lane, val)
      for k in range(2) {
        w = rank + k
        st(p + lane + k, w)
      }
    }
  }
}

-- The local is CTA memory read before the region binds it.
/-- error: TritonDist: region input depends on CTA memory or an event -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  tl.region p = tl.int32
  rank = dl.rank()
  val = tl.load(p)
  for nid in range(2) {
    with dl.simt_exec_region() as (lane, size) {
      st(p + lane, val)
      if lane < 3 { val = rank } else { val = 0 }
    }
  }
}

-- Bound on one arm only, the earlier trip's register reaches the store.
/-- error: TritonDist: region input depends on CTA memory or an event -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  tl.region p = tl.int32
  rank = dl.rank()
  for nid in range(2) {
    with dl.simt_exec_region() as (lane, size) {
      if lane < 3 { val = rank }
      st(p + lane, val)
    }
  }
}

-- A binding inside an inner loop body does not escape it.
/-- error: TritonDist: region input depends on CTA memory or an event -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  tl.region p = tl.int32
  rank = dl.rank()
  for nid in range(2) {
    with dl.simt_exec_region() as (lane, size) {
      for k in range(2) { w = rank + k }
      st(p + lane, w)
    }
  }
}

-- An inner loop header reads CTA memory.
/-- error: TritonDist: region input depends on CTA memory or an event -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  tl.region p = tl.int32
  loaded = tl.load(p)
  with dl.simt_exec_region() as (lane, size) {
    for k in range(loaded) { st(p + lane + k, 1) }
  }
}

/-! Follow-up #1637 (review 7680983268 of #1636): pin the four loop-carried and
one-arm refusal probes (A, B, F, O) for `freeScoped`. -/

-- Probe A (#1637): loop-carried read at region level inside `for nid`
-- (reads `w` before rebinding `w = rank + 1`, so trip 2 would read trip 1's lane register).
/-- error: TritonDist: region input depends on CTA memory or an event -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  tl.region p = tl.int32
  rank = dl.rank()
  w = rank
  for nid in range(2) {
    with dl.simt_exec_region() as (lane, size) {
      st(p + lane, w)
      w = rank + 1
    }
  }
}

-- Probe B (#1637): loop-carried read of CTA data in an inner loop inside the region
-- (reads `w` before rebinding `w = rank` inside `for k`).
/-- error: TritonDist: region input depends on CTA memory or an event -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  tl.region p = tl.int32
  rank = dl.rank()
  w = tl.load(p)
  with dl.simt_exec_region() as (lane, size) {
    for k in range(2) {
      st(p + lane + k, w)
      w = rank
    }
  }
}

-- Probe F (#1637): if/else whose else arm binds `val` only inside a nested loop;
-- the loop binding must not leak out of the else arm into the if/else intersection.
/-- error: TritonDist: region input depends on CTA memory or an event -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  tl.region p = tl.int32
  rank = dl.rank()
  val = tl.load(p)
  with dl.simt_exec_region() as (lane, size) {
    if lane < 3 { val = rank } else { for k in range(2) { val = 0 } }
    st(p + lane, val)
  }
}

-- Probe O (#1637): inside the launch loop, an inner loop whose body binds `w` on one arm
-- only (`if k < 1 { w = rank }`), followed by a use.
/-- error: TritonDist: region input depends on CTA memory or an event -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  tl.region p = tl.int32
  rank = dl.rank()
  w = rank
  for nid in range(2) {
    with dl.simt_exec_region() as (lane, size) {
      for k in range(2) {
        if k < 1 { w = rank + 1 }
        st(p + lane + k, w)
      }
    }
  }
}

-- Probe J (#1637, review 7680983268): loop-carried read in an inner loop header
-- (`for k in range(n)` then `n = rank + 1` inside `for nid`); dropping header reads
-- in `freeScoped` turns this from refused to silently accepted.
/-- error: TritonDist: region input depends on CTA memory or an event -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  tl.region p = tl.int32
  rank = dl.rank()
  n = rank
  for nid in range(2) {
    with dl.simt_exec_region() as (lane, size) {
      for k in range(n) { st(p + lane + k, 1) }
      n = rank + 1
    }
  }
}

/-- The 1-D source has a scalar alias for the lane. Its other CTA path
issues the complete signal-carrying put. -/
private def k3 (p flag : RegionName) (bytes world rank value : Nat) : Body := triton {
  pid = tl.program_id(0)
  thread_idx = tid(0)
  if pid == rank {
    peer = thread_idx
    if peer < world and peer != rank {
      libshmem_device.signal_wait_until(flag + peer, libshmem_device.NVSHMEM_CMP_EQ, value)
    }
    __syncthreads()
  } else {
    peer = pid
    segment = rank
    libshmem_device.putmem_signal_block(
      tl.cast(p, tl.pointer_type(tl.int8)) + segment * bytes,
      tl.cast(p, tl.pointer_type(tl.int8)) + segment * bytes, bytes,
      flag + segment, value, libshmem_device.NVSHMEM_SIGNAL_SET, peer)
  }
}

private def waitLane (c : Cta) (t : Nat) : List (Emission × List Emission) :=
  let a := Agent.thread c 0 t
  [one a (Frontend.RegionHandoff.threadEntry perCta c 1)] ++
    (if t = c.rank then [] else [one a (.wait (.word ⟨.global c.rank,"flag",t⟩) .eq 1 (.shmem .acquire))]) ++
    [one a (Frontend.RegionHandoff.threadExit perCta c)]

set_option maxHeartbeats 3000000 in
set_option maxRecDepth 16000 in
theorem k3k4Waiting (t : Fin 2) :
    let c : Cta := ⟨0,[0]⟩
    let b := k3 "buf" "flag" 2 2 0 1
    roleCuts b c none 2 = some (ctaPair c) ∧
    roleCuts b c (some t) (if t.val = 0 then 2 else 3) = some (waitLane c t) ∧
    roleCuts k4 c none 2 = some (ctaPair c) ∧
    roleCuts k4 c (some t) (if t.val = 0 then 2 else 3) = some (waitLane c t) := by
  fin_cases t <;> exact ⟨by rfl',by rfl',by rfl',by rfl'⟩

/-- error: TritonDist: implicit region requires a separating __syncthreads after CTA work -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  t = tid(0)
  unused = tl.load(p)
  if t < 2 { libshmem_device.fence() }
  __syncthreads()
}

/-- error: TritonDist: implicit region requires a separating __syncthreads after CTA work -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  t = tid(0)
  x = 0
  if tl.load(p) == 1 { x = 1 }
  if t < 2 { st(p + t, 1) }
  __syncthreads()
}

/-- error: TritonDist: implicit region requires a separating __syncthreads after CTA work -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  t = tid(0)
  if ld(p, scope="gpu", semantic="acquire") == 1 { x = 1 }
  if t < 2 { st(p + t, 1) }
  __syncthreads()
}

/-- error: TritonDist: implicit region requires a separating __syncthreads after CTA work -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  t = tid(0)
  tl.store(p + 1, 1)
  if t < 2 { v = ld(p + 1, scope="gpu", semantic="acquire") }
  __syncthreads()
}

/- The reduce_scatter CTA store followed by an elected-thread release also
requires a separating barrier (reduce_scatter.py:318–335). -/
/-- error: TritonDist: implicit region requires a separating __syncthreads after CTA work -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  t = tid(0)
  tl.store(p + 1, 1)
  if t == 0 { st(p, 1, scope="gpu", semantic="release") }
  __syncthreads()
}

/-- A14 permits scalar arithmetic before the closing rendezvous. -/
private def scalarBeforeClose (p : RegionName) : Body := triton {
  pid = tl.program_id(0)
  t = tid(0)
  q = pid + 1
  if t < 2 { st(p + t, 1) }
  r = q * 2
  __syncthreads()
  tl.store(p + r, 1)
}

example : roleCuts (scalarBeforeClose "p") (⟨0,[0]⟩ : Cta) none 2 =
    some (ctaPair ⟨0,[0]⟩) := by rfl'

/-- error: TritonDist: implicit region requires a closing __syncthreads before CTA work -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  t = tid(0)
  if t < 2 { libshmem_device.fence() }
  tl.store(p, 1)
  __syncthreads()
}

-- D3 still rejects a CTA fence between the barrier and elected release when
-- a caller selects ordinary source IR for a kernel with data-dependent control.
set_option tritonDist.inferImplicitRegions false in
/-- error: TritonDist: thread-0 release requires a CTA __syncthreads() after the last CTA event or memory access -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  lane = tid(0)
  __syncthreads()
  libshmem_device.fence()
  if lane == 0 {
    libshmem_device.signal_op(p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
  }
}

-- Ordinary-source clients still check data-dependent control on an explicit region.
set_option tritonDist.inferImplicitRegions false in
/-- error: TritonDist: region requires launch-determined control -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  status = tl.load(p)
  if status == 1 {
    with dl.simt_exec_region() as (t,n) { libshmem_device.fence() }
  }
}

/-- error: TritonDist: region input depends on CTA memory or an event -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  status = tl.load(p)
  with dl.simt_exec_region() as (t,n) { st(p + t,status) }
}

/-- error: TritonDist: thread-0 release operands must not perform a CTA memory access -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  t = tid(0)
  __syncthreads()
  if t == 0 { libshmem_device.signal_op(p,tl.load(p),libshmem_device.NVSHMEM_SIGNAL_SET,1) }
}

-- #1213 (owner decision list ec): default-deny guard for unhandled `tid()` uses
-- outside an explicit SIMT region or recognized A14 thread-0 form.

-- Bypass 1a: inline `tid(0)` directly in a top-level branch condition.
/-- error: TritonDist: unsupported tid() use outside a SIMT region or recognized A14 thread-0 form -/
#guard_msgs in
example (counter barrier : RegionName) : Body := triton {
  __syncthreads()
  if tid(0) == 0 {
    count = atomic_add(counter, 1, semantic="release", scope="gpu")
    if count == 0 {
      st(barrier, 1, semantic="release", scope="sys")
    }
  }
}

-- Bypass 1b: inline `tid(0)` directly in a branch condition inside a persistent loop (D4 shape).
/-- error: TritonDist: unsupported tid() use outside a SIMT region or recognized A14 thread-0 form -/
#guard_msgs in
example (counter barrier : RegionName) : Body := triton {
  pid = tl.program_id(0)
  num = tl.num_programs(0)
  for i in range(pid, 8, num) {
    __syncthreads()
    if tid(0) == 0 {
      count = atomic_add(counter, 1, semantic="release", scope="gpu")
      if count == 0 {
        st(barrier, 1, semantic="release", scope="sys")
      }
    }
  }
}

-- Bypass 2a: `tid(0)` binding nested inside a loop (D5 persistent shape).
/-- error: TritonDist: unsupported tid() use outside a SIMT region or recognized A14 thread-0 form -/
#guard_msgs in
example (counter barrier : RegionName) : Body := triton {
  pid = tl.program_id(0)
  num = tl.num_programs(0)
  for i in range(pid, 8, num) {
    thread_idx = tid(axis=0)
    __syncthreads()
    if thread_idx == 0 {
      count = atomic_add(counter, 1, semantic="release", scope="gpu")
      if count == 0 {
        atomic_add(barrier, 1, semantic="release", scope="sys")
      }
    }
  }
}

-- Bypass 2b: `tid(0)` binding nested inside a branch arm.
/-- error: TritonDist: unsupported tid() use outside a SIMT region or recognized A14 thread-0 form -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  pid = tl.program_id(0)
  if pid == 0 {
    thread_idx = tid(0)
    __syncthreads()
    if thread_idx == 0 {
      st(p, 1, scope="gpu", semantic="release")
    }
  }
}

-- Unhandled non-binding expression and non-zero axis outside a SIMT region.
/-- error: TritonDist: unsupported tid() use outside a SIMT region or recognized A14 thread-0 form -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  x = tid(0) + 1
  st(p + x, $((1 : Nat)))
}

/-- error: TritonDist: unsupported tid() use outside a SIMT region or recognized A14 thread-0 form -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  y = tid(1)
  st(p + y, $((1 : Nat)))
}

-- #1523: A14 elects thread 0 only through a name bound by `tid(0)` itself. `u` is
-- derived from it and no thread has `u == 0`, so CTA 1 must not signal; the
-- branch is not an elected signal and, without a closing barrier, is refused.
/-- error: TritonDist: implicit region requires a closing __syncthreads before CTA work -/
#guard_msgs in
example (p q : RegionName) : Body := triton {
  t = tid(0)
  u = t + 1
  pid = tl.program_id(0)
  if pid == 0 {
    with dl.simt_exec_region() as (lane, size) {
      st(q + lane, 1)
    }
  } else {
    if u == 0 {
      libshmem_device.signal_op(p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
    }
  }
}

-- #1195 (A13): CTA-level __syncthreads() is refused after (or before) a SIMT or implicit
-- tid region, whether at top level or nested in a loop or branch.

/-- error: TritonDist: CTA-level __syncthreads requires a whole-CTA agent -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  with dl.simt_exec_region() as (t,n) { st(p + t, 1) }
  __syncthreads()
}

/-- error: TritonDist: CTA-level __syncthreads requires a whole-CTA agent -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  pid = tl.program_id(0)
  num = tl.num_programs(0)
  with dl.simt_exec_region() as (t,n) { st(p + t, 1) }
  for i in range(pid, 8, num) {
    __syncthreads()
  }
}

/-- error: TritonDist: CTA-level __syncthreads requires a whole-CTA agent -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  pid = tl.program_id(0)
  num = tl.num_programs(0)
  for i in range(pid, 8, num) {
    __syncthreads()
  }
  with dl.simt_exec_region() as (t,n) { st(p + t, 1) }
}

/-- error: TritonDist: CTA-level __syncthreads requires a whole-CTA agent -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  pid = tl.program_id(0)
  num = tl.num_programs(0)
  t = tid(0)
  if t < 2 { st(p + t, 1) }
  __syncthreads()
  for i in range(pid, 8, num) {
    __syncthreads()
  }
}

/-- error: TritonDist: CTA-level __syncthreads requires a whole-CTA agent -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  pid = tl.program_id(0)
  with dl.simt_exec_region() as (t,n) { st(p + t, 1) }
  if pid == 0 {
    __syncthreads()
  }
}

/-- error: TritonDist: CTA-level __syncthreads requires a whole-CTA agent -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  pid = tl.program_id(0)
  with dl.simt_exec_region() as (t,n) { st(p + t, 1) }
  if pid == 0 {
    tl.store(p, 1)
  } else {
    __syncthreads()
  }
}

/-- error: TritonDist: CTA-level __syncthreads requires a whole-CTA agent -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  pid = tl.program_id(0)
  with dl.simt_exec_region() as (t,n) { st(p + t, 1) }
  if pid == 0 {
    for i in range(0, 2) {
      __syncthreads()
    }
  }
}

/-- error: TritonDist: CTA-level __syncthreads requires a whole-CTA agent -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  pid = tl.program_id(0)
  t = tid(0)
  if t < 2 { st(p + t, 1) }
  __syncthreads()
  if pid == 0 {
    __syncthreads()
  }
}

-- #974 (#1328 / A13 follow-up): a literal false `barrier_on_this_grid` (positional or
-- keyword, before or after a SIMT or implicit thread region, or nested in control flow)
-- is refused at elaboration time beside #1195; runtime-flag callers and cooperative
-- `true` callers must still elaborate.

/-- error: TritonDist: non-cooperative barrier_on_this_grid requires a whole-CTA agent -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  with dl.simt_exec_region() as (t,n) { st(p + t, 1) }
  barrier_on_this_grid(p, false)
}

/-- error: TritonDist: non-cooperative barrier_on_this_grid requires a whole-CTA agent -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  barrier_on_this_grid(p, use_cooperative=false)
  with dl.simt_exec_region() as (t,n) { st(p + t, 1) }
}

/-- error: TritonDist: non-cooperative barrier_on_this_grid requires a whole-CTA agent -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  pid = tl.program_id(0)
  with dl.simt_exec_region() as (t,n) { st(p + t, 1) }
  if pid == 0 {
    for i in range(2) {
      barrier_on_this_grid(p, false)
    }
  }
}

/-- error: TritonDist: non-cooperative barrier_on_this_grid requires a whole-CTA agent -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  t = tid(0)
  if t < 2 { st(p + t, 1) }
  __syncthreads()
  barrier_on_this_grid(p, use_cooperative=false)
}

-- #974 T2 (#1354 review): Python-spelled capitalized `False` flag is also refused.
/-- error: TritonDist: non-cooperative barrier_on_this_grid requires a whole-CTA agent -/
#guard_msgs in
example (p : RegionName) : Body := triton {
  with dl.simt_exec_region() as (t,n) { st(p + t, 1) }
  barrier_on_this_grid(p, use_cooperative=False)
}

-- Positive controls (#974): runtime-flag and cooperative-true callers in a SIMT-region
-- kernel are not refused at elaboration time.
example (p : RegionName) : Body := triton {
  cooperative = false
  with dl.simt_exec_region() as (t,n) { st(p + t, 1) }
  barrier_on_this_grid(p, use_cooperative=cooperative)
}

example (p : RegionName) : Body := triton {
  with dl.simt_exec_region() as (t,n) { st(p + t, 1) }
  barrier_on_this_grid(p, true)
}

#axiomsClean d1Projected
#axiomsClean k3k4Waiting

open VeriTile.Tests.E2ReadsFromDetermined

/-- Two ranks, two CTAs per rank, two group-zero lanes per active CTA. -/
private structure Role where
  rank : Fin 2
  pid : Fin 2
  lane : Option (Fin 2)

private def Role.cta (r : Role) : Cta := ⟨r.rank,[r.pid]⟩
private def Role.actor (r : Role) : Agent := r.lane.elim (.cta r.cta) (.thread r.cta 0 ·)
private theorem Role.ctaOf (r : Role) : r.actor.cta? = some r.cta := by
  cases r with | mk rank pid lane => cases lane <;> rfl

private def roles : List Role := do
  let rank ← List.finRange 2
  let pid ← List.finRange 2
  let lane ← [none,some 0,some 1]
  return ⟨rank,pid,lane⟩

private def d1Groups (r : Role) := r.lane.elim (ctaPair r.cta) (d1Thread r.cta ·)
private def lookupRole (a : Agent) := roles.find? fun r => r.actor == a

private theorem lookupActor (a : Agent) (r : Role) (eq : lookupRole a = some r) : r.actor = a :=
  beq_iff_eq.mp (List.find?_some (p := fun x : Role => x.actor == a) eq)

private def d1Script (a : Agent) : Option (List Group) := (lookupRole a).map d1Groups

theorem d1SourceGroups (r : Role) :
    roleCuts (d1 "recv" "casFlag" r.rank Bool.true) r.cta (r.lane.map Fin.val)
      (r.lane.elim 2 (fun _ => 6)) = some (d1Groups r) := by
  rcases r with ⟨rank,pid,_ | lane⟩
  · exact (d1Projected rank pid 0).1
  · exact (d1Projected rank pid lane).2

private theorem d1GroupFacts (r : Role) (g : Group) (mem : g ∈ d1Groups r) :
    CASGroup g.1 g.2 ∧ ∀ e ∈ g.1 :: g.2, e.actor = r.actor ∧ ∀ tr, e.event ≠ .initiate tr := by
  rcases r with ⟨rank,pid,_ | t⟩
  · simp [d1Groups, ctaPair] at mem
    rcases mem with rfl | rfl <;> exact ⟨.inl rfl, fun _ he => by
      simp [one] at he; subst he; exact ⟨rfl,fun _ => by simp [Frontend.RegionHandoff.ctaEntry, Frontend.RegionHandoff.ctaExit]⟩⟩
  · simp [d1Groups, d1Thread] at mem
    rcases mem with rfl | rfl | rfl | rfl | rfl | rfl
    all_goals refine ⟨?_,?_⟩
    all_goals
      first
      | exact Or.inl rfl
      | exact Or.inr ⟨_,_,0,1,.sys,.relaxed,.release,rfl,rfl,rfl,rfl⟩
      | exact Or.inr ⟨_,_,1,0,.sys,.acquire,.relaxed,rfl,rfl,rfl,rfl⟩
      | skip
    all_goals
      intro e he
      simp [one] at he
      rcases he with rfl | rfl <;> exact ⟨rfl,fun _ => by
        simp [Frontend.RegionHandoff.threadEntry, Frontend.RegionHandoff.threadExit]⟩

private noncomputable def d1Launch (w : CellWrites) : Launch Nat :=
  { lineLaunch d1Script w with
    roster := fun counter => match counter with
      | .phase c 0 => if c.rank < 2 && c.pid.length == 1 && c.pid[0]?.any (· < 2) then
          some [.thread c 0 0,.thread c 0 1] else none
      | _ => none }

private theorem d1Roster (w : CellWrites) (r : Role) :
    (d1Launch w).roster (.phase r.cta 0) = some [.thread r.cta 0 0, .thread r.cta 0 1] := by
  rcases r with ⟨rank, pid, _⟩
  fin_cases rank <;> fin_cases pid <;> simp [d1Launch, Role.cta]

/-- #818 B: the CTA role touches only handoff words; each lane arrives once on its
CTA's phase counter and then waits for round 1 (`ge 2`) under the two-lane roster. -/
private theorem d1Rosters (w : CellWrites) (r : Role) :
    RosterDiscipline (d1Launch w) (lineEvents (d1Groups r)) := by
  rcases r with ⟨rank, pid, _ | lane⟩
  · refine RosterDiscipline.of_quiet fun x hx => ?_
    simp only [lineEvents, d1Groups, Option.elim, ctaPair, one, List.flatMap_cons,
      List.flatMap_nil, List.map_cons, List.map_nil, List.cons_append, List.nil_append,
      List.append_nil, List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl <;>
      exact ⟨fun b hb => by
          simp only [Frontend.RegionHandoff.ctaEntry, Frontend.RegionHandoff.ctaExit, Event.bump?,
            Option.some.injEq, reduceCtorEq] at hb
          try (subst hb; simp [Counter.IsBarrier]),
        fun c _ _ _ hw => by
          simp only [Frontend.RegionHandoff.ctaEntry, Frontend.RegionHandoff.ctaExit,
            Event.wait.injEq, reduceCtorEq] at hw
          try (obtain ⟨rfl, -⟩ := hw; simp [Counter.IsBarrier])⟩
  · have hr := d1Roster w ⟨rank, pid, some lane⟩
    simp only [Role.cta] at hr
    refine RosterDiscipline.of_entries fun i hi c barrier => ?_
    fin_cases lane <;>
      simp only [lineEvents, d1Groups, d1Thread, Option.elim, Role.cta, one,
        Frontend.RegionHandoff.threadEntry, Frontend.RegionHandoff.threadExit,
        List.flatMap_cons, List.flatMap_nil,
        List.cons_append, List.nil_append, List.append_nil, List.map_cons, List.map_nil,
        List.length_cons, List.length_nil] at hi ⊢ <;>
      interval_cases i <;>
      simp only [List.getElem_cons_succ, List.getElem_cons_zero, List.take_succ_cons, List.take_zero,
        Event.bump?, Option.some.injEq, reduceCtorEq, Event.wait.injEq] <;>
      refine ⟨fun b hb hc => ?_, fun cmp' k' m' ms hw hrost => ?_⟩
    all_goals first
      | (cases hb; done)
      | (subst hb; subst hc; simp [Counter.IsBarrier] at barrier; done)
      | (subst hb; subst hc
         refine ⟨_, _, hr, by simp, rfl, by simp, rfl, ?_⟩
         left; simp [Trace.arrivals, Event.bump?])
      | (cases hw; done)
      | (obtain ⟨rfl, -⟩ := hw; simp [Counter.IsBarrier] at barrier; done)
      | (obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
         obtain rfl := Option.some.inj (hr.symm.trans hrost)
         refine ⟨by simp, rfl, ?_, ?_⟩ <;> simp [Trace.arrivals, Event.bump?])

/-- D1 with the two-lane phase roster of each active CTA. Since #818 B its
`rosters` field checks each lane's arrival and round-1 wait against that roster. -/
theorem d1Sound (w : CellWrites) : SoundLaunch (d1Launch w) := by
  refine line_sound_with (r := (d1Launch w).roster) ?_ ?_ ?_ ?_ ?_
  · intro a gs h g hg e he tr
    obtain ⟨r, _, rfl⟩ := Option.map_eq_some_iff.mp h
    exact ((d1GroupFacts r g hg).2 e he).2 tr
  · intro a gs h g hg
    obtain ⟨r, _, rfl⟩ := Option.map_eq_some_iff.mp h
    exact (d1GroupFacts r g hg).1
  · intro a gs h g hg e he
    obtain ⟨r, lookup, rfl⟩ := Option.map_eq_some_iff.mp h
    exact (((d1GroupFacts r g hg).2 e he).1).trans (lookupActor _ _ lookup)
  · intro a gs c h hc
    obtain ⟨r, lookup, _⟩ := Option.map_eq_some_iff.mp h
    rw [← lookupActor _ _ lookup, r.ctaOf] at hc
    cases hc; rfl
  · intro a gs h
    obtain ⟨r, _, rfl⟩ := Option.map_eq_some_iff.mp h
    exact d1Rosters w r

private def k3Sender (r : Role) : Group :=
  let c := r.cta
  let offsets := [r.rank.val * 2, r.rank.val * 2 + 1]
  one (.cta c) (.initiate ⟨offsets.map (⟨.global c.rank,"buf",·⟩),
    offsets.map (⟨.global r.pid,"buf",·⟩), Bool.false,
    some ⟨.word ⟨.global r.pid,"flag",r.rank⟩,.set,1,.shmem .release⟩⟩)

private def k3Groups (r : Role) : Option (List Group) :=
  if r.pid = r.rank then some (r.lane.elim (ctaPair r.cta) (waitLane r.cta ·))
  else if r.lane.isSome then none else some [k3Sender r]

set_option maxHeartbeats 4000000 in
set_option maxRecDepth 16000 in
theorem k3SourceGroups (rank pid : Fin 2) (lane : Option (Fin 2)) :
    let r : Role := ⟨rank,pid,lane⟩
    roleCuts (k3 "buf" "flag" 2 2 rank 1) r.cta (lane.map Fin.val)
      (((k3Groups r).getD []).length) = some ((k3Groups r).getD []) := by
  fin_cases rank <;> fin_cases pid <;> cases lane with
  | none => rfl'
  | some lane => fin_cases lane <;> rfl'

private def k3Script (a : Agent) : Option (List Protocol.Instr) := do
  let r ← lookupRole a
  let gs ← k3Groups r
  return gs.map fun g => .emit g.1.event g.1.data

/-- All groups represented by the singleton protocol compiler are genuine
source singletons, with the same event data and the same actor. -/
theorem k3Singletons (r : Role) (gs : List Group) (hs : k3Groups r = some gs) :
    ∀ g ∈ gs, g.2 = [] ∧ g.1.actor = r.actor := by
  rcases r with ⟨rank,pid,_ | lane⟩ <;> fin_cases rank <;> fin_cases pid
  all_goals try (fin_cases lane)
  all_goals simp [k3Groups] at hs
  all_goals subst gs; intro g hg
  all_goals simp [ctaPair,waitLane, Role.cta, k3Sender, one] at hg
  all_goals rcases hg with rfl | rfl | rfl <;> exact ⟨rfl,rfl⟩

/-- #818 B: no K3 group touches a phase or rendezvous counter. -/
private theorem k3Quiet (r : Role) (gs : List Group) (hs : k3Groups r = some gs) :
    ∀ g ∈ gs, Protocol.touchesBarrier g.1.event = Bool.false := by
  rcases r with ⟨rank,pid,_ | lane⟩ <;> fin_cases rank <;> fin_cases pid
  all_goals try (fin_cases lane)
  all_goals simp [k3Groups] at hs
  all_goals subst gs; intro g hg
  all_goals simp [ctaPair,waitLane, Role.cta, k3Sender, one] at hg
  all_goals rcases hg with rfl | rfl | rfl <;> rfl

theorem k3Sound (w : CellWrites) :
    SoundLaunch (Protocol.launch (lineLaunch (fun _ => none) w) k3Script) := by
  apply Protocol.launch_sound
  · intro a c active hc
    cases lookup : lookupRole a with
    | none => simp [k3Script,lookup] at active
    | some r =>
      rw [← lookupActor _ _ lookup,r.ctaOf] at hc
      cases hc; rfl
  · refine Protocol.launch_rosters _ _ fun a entry active => ?_
    cases lookup : lookupRole a with
    | none => simp [k3Script, lookup] at active
    | some r =>
      cases hs : k3Groups r with
      | none => simp [k3Script, lookup, hs] at active
      | some gs =>
        simp [k3Script, lookup, hs] at active
        subst active
        simp only [Protocol.BarrierFreeCode, List.all_map, List.all_eq_true]
        intro g hg
        simpa using k3Quiet r gs hs g hg

#axiomsClean d1SourceGroups
#axiomsClean d1Sound
#axiomsClean k3SourceGroups
#axiomsClean k3Singletons
#axiomsClean k3Sound

/-- Every source buffer and flag used here is global; the handoff pair is
CTA-shared. All auxiliary words outside the source can be reserved separately. -/
private def initial : DistState where
  numRanks := 2
  cell _ := .of .nat 0
  context _ := ⟨(default : BlockState).regs,(default : BlockState).undef,(default : BlockState).numPids⟩

private def globalCells : Set Addr := {p | ∃ r, p.space = .global r}
private theorem wordsValid : perCta.Valid initial globalCells ∅ where
  toSeparated := Frontend.RegionHandoff.perCta_separated
  fresh := by intro c p hp; rcases hp with rfl | rfl <;> simp [perCta,globalCells]
  zero := by intro c p hp; rfl

private noncomputable def emittedRoster (b : Body) (c : Cta) (count : Nat := 2) : Option (List Agent) :=
  (b.regionPrograms (roleArgs c) count initial globalCells ∅ perCta wordsValid
    (fun _ _ _ _ => ⟨rfl,rfl⟩)).map (List.map (·.agent))

set_option maxRecDepth 16000 in
/-- The actual D1 source contains the role selector plus entry and exit. At the
warp-width boundary it still projects one CTA and all 32 participating lanes. -/
theorem d1FullWidthRoster :
    emittedRoster (d1 "recv" "casFlag" 0 Bool.true) cta 32 =
      some (.cta cta :: (List.range 32).map (.thread cta 0 ·)) := by rfl'

#axiomsClean d1FullWidthRoster

set_option maxRecDepth 16000 in
set_option maxHeartbeats 3000000 in
theorem actualRosters (rank pid : Fin 2) :
    let c : Cta := ⟨rank,[pid]⟩
    let active := [.cta c,.thread c 0 0,.thread c 0 1]
    emittedRoster (d1 "recv" "casFlag" rank Bool.true) c = some active ∧
    emittedRoster (d1 "recv" "casFlag" rank Bool.false) c = some [.cta c] ∧
    emittedRoster (k3 "buf" "flag" 2 2 rank 1) c =
      some (if rank = pid then active else [.cta c]) := by
  fin_cases rank <;> fin_cases pid <;> exact ⟨by rfl',by rfl',by rfl'⟩

private def twice : Body := triton {
  pid = tl.program_id(0)
  with dl.simt_exec_region() as (t,n) { libshmem_device.fence() }
  with dl.simt_exec_region() as (t,n) { libshmem_device.fence() }
}

set_option maxRecDepth 16000 in
theorem secondRound :
    let c : Cta := ⟨0,[1]⟩
    roleCuts twice c none 4 = some (
      ctaPair c ++ [one (.cta c) (Frontend.RegionHandoff.ctaEntry perCta c),
        one (.cta c) (Frontend.RegionHandoff.ctaExit perCta c 2 2)]) ∧
    ((roleCuts twice c (some 1) 6).map (List.map (·.1.event))) = some [
      Frontend.RegionHandoff.threadEntry perCta c 1,.fence (.shmem .release),
      Frontend.RegionHandoff.threadExit perCta c,Frontend.RegionHandoff.threadEntry perCta c 2,
      .fence (.shmem .release),Frontend.RegionHandoff.threadExit perCta c] := by
  exact ⟨by rfl',by rfl'⟩

/-! A13 against W4 (#800, #974): a CTA with thread programs cannot use the CTA-level
barriers of the non-cooperative grid barrier body. A literal false flag is refused at
elaboration time above; a runtime-flag caller still elaborates and fails closed in
`lowerW4` at projection time. -/

private def w4AfterRegion (p : RegionName) : Body := triton {
  pid = tl.program_id(0)
  cooperative = false
  with dl.simt_exec_region() as (t,n) { libshmem_device.fence() }
  barrier_on_this_grid(p, cooperative)
}

/-- The events a cursor issues, until it finishes (`some true`), has no
projection (`some false`) or runs out of fuel (`none`). -/
private noncomputable def issued (args : LaunchArgs) :
    Nat → Cursor → BlockState → List Event × Option Bool
  | 0, _, _ => ([], none)
  | fuel + 1, pc, state =>
    match pc.prepare args state with
    | none => ([], some Bool.false)
    | some cut =>
      match cut.next with
      | none => ([], some Bool.true)
      | some (g, rest) =>
        let (es, r) := issued args fuel (rest.resume g []) cut.evaluated.state
        (g.head.event :: es, r)

set_option maxRecDepth 16000 in
set_option maxHeartbeats 3000000 in
/-- The CTA program that `regionPrograms` builds, with real A14 handoff words,
issues its entry and exit handoffs and then has no projection at the W4 site. -/
theorem w4RegionKernelUnprojected :
    let c : Cta := ⟨0,[1]⟩
    let body := w4AfterRegion "grid"
    ((body.regionPrograms (roleArgs c) 2 initial globalCells ∅ perCta wordsValid
        (fun _ _ _ _ => ⟨rfl,rfl⟩)).bind (·.head?)).map
      (fun args => (args.agent, issued args 8 body.start
        { (default : BlockState) with pids := DistState.programIds c.pid })) =
      some (.cta c, ([Frontend.RegionHandoff.ctaEntry perCta c,
        Frontend.RegionHandoff.ctaExit perCta c 1 2], some Bool.false)) := by
  rfl'

#axiomsClean actualRosters
#axiomsClean secondRound
#axiomsClean w4RegionKernelUnprojected
#axiomsClean regionEvent_sameCta

namespace K4Run
noncomputable section
private def homeCta : Cta := ⟨0,[0]⟩
private def block := Agent.cta homeCta
private def lane (i : Nat) := Agent.thread homeCta 0 i
private def signal : Addr := ⟨.global 0, "flag", 1⟩
private def initialMem : DistState :=
  { DistState.single default with
    numRanks := 4
    cell := fun p => .of .nat (if p = signal then 1 else 0) }
private theorem reserved : perCta.Valid initialMem globalCells ∅ where
  toSeparated := Frontend.RegionHandoff.perCta_separated
  fresh := by intro c p h; rcases h with rfl | rfl <;> simp [perCta,globalCells]
  zero := by intro c p h; rcases h with rfl | rfl <;> rfl
private def participants := k4.regionPrograms (roleArgs homeCta) 2 initialMem globalCells ∅ perCta
  reserved (by intros; exact ⟨rfl,rfl⟩)

/-- Take the actual public roster and use each role's source cursor, program
IDs and initial view to extract its complete emitted sequence. -/
private def program (a : Agent) : Option (List Group) := do
  let actors ← participants
  let args ← actors.find? (fun who => who.agent == a)
  cuts args k4.start (initialMem.view a) (if a = lane 1 then 3 else 2)
private def launch := lineLaunch program Protocol.Examples.writes
private def initialState := launch.initial initialMem

private def after (s : Config Nat) (a : Agent) (n : Nat) (e : Event) (m : DistState) : Config Nat :=
  {s with
    mem := m
    history := s.history ++ [segOf a, .issued a ⟨a,e,.noValue⟩]
    pc := Function.update s.pc a (some (.ready (n+1)))}

/-- The line launch's ordinary cuts have empty memory footprints. A projected
wait or bump uses the signed physical-word rules, including shared words. -/
private theorem turn {s : Config Nat} {a : Agent} {n : Nat} {e : Event} {mem v}
    (ready : s.pc a = some (.ready n))
    (emitted : (program a).bind (·[n]?) = some (⟨a,e,.noValue⟩, []))
    (own : a.within a) (accessible : e.AccessibleBy (fun _ => Bool.true) a)
    (quiet : Quiet s.history) (empty : s.pending = [])
    (fired : Fire launch ⟨s.mem, s.history ++ [segOf a], s.pending⟩ ⟨a,e,.noValue⟩ mem s.pending v) :
    Run launch s [.agent a,.agent a] (after s a n e mem) := by
  obtain ⟨gs,hgs,hx⟩ := Option.bind_eq_some_iff.mp emitted
  let x : Emission := ⟨a,e,.noValue⟩
  have opened := line_seg_step (script := program) (w := Protocol.Examples.writes) ready
  have atWord : (Function.update s.pc a ((lineNext ((program a).getD []) n).cursor)) a =
      some (.waiting x [] (fun _ => n+1)) := by simp [x,hgs,lineNext,hx,Next.cursor]
  have q := quiet_snoc (y := segOf a) quiet (by simp [segOf, Occurrence.event?])
  have group : FireGroup launch a ⟨s.mem, s.history ++ [segOf a], s.pending⟩ [x]
      ⟨mem, (s.history ++ [segOf a]) ++ [.issued a x], s.pending⟩ [v] :=
    .cons accessible (fun _ p _ _ => quiet_free q p)
      (by simp [PendingFence,empty]) fired (.nil _)
  have issued := line_fire_step (script := program) (w := Protocol.Examples.writes)
    (s := ⟨⟨s.mem,s.history ++ [segOf a],s.pending⟩,
      Function.update s.pc a ((lineNext ((program a).getD []) n).cursor)⟩)
    atWord (by simpa [x] using own) group
  convert Run.cons opened (.cons issued (.nil _)) using 1
  simp [after,x,Function.update_idem]

private def addState (s : Config Nat) (a : Agent) (pc : Nat) (p : Addr) (old : Nat) :=
  after s a pc (.bump ⟨.word p,.add,1,.atomic .gpu .release⟩) (s.mem.putCell p (.of .nat (old+1)))
private def waitState (s : Config Nat) (a : Agent) (pc : Nat) (p : Addr) (cmp : Cmp) (n : Nat) (m : Mode) :=
  after s a pc (.wait (.word p) cmp n m) s.mem

private def entry := perCta.entry homeCta
private def exitWord := perCta.exit homeCta
private def entryPublished := addState initialState block 0 entry 0
private def firstEntered := waitState entryPublished (lane 0) 0 entry .ge 1 (.atomic .gpu .acquire)
private def bothEntered := waitState firstEntered (lane 1) 0 entry .ge 1 (.atomic .gpu .acquire)
private def oneReturned := addState bothEntered (lane 0) 1 exitWord 0
private def peerReady := waitState oneReturned (lane 1) 1 signal .eq 1 (.shmem .acquire)
private def bothReturned := addState peerReady (lane 1) 2 exitWord 1
private def joined := waitState bothReturned block 1 exitWord .ge 2 (.atomic .gpu .acquire)

set_option maxRecDepth 16000
set_option maxHeartbeats 3000000
private theorem quietNext {s : Config Nat} {a n e m} (h : Quiet s.history) (ne : ∀ tr, e ≠ .initiate tr) :
    Quiet (after s a n e m).history := by
  apply quiet_append h
  simp [Quiet,segOf,Occurrence.event?]
  exact ne

private theorem quietInitial : Quiet initialState.history := by
  simp [Quiet,initialState,Launch.initial]

private theorem addRun {s : Config Nat} {a n p old}
    (ready : s.pc a = some (.ready n))
    (emitted : (program a).bind (·[n]?) =
      some (⟨a,.bump ⟨.word p,.add,1,.atomic .gpu .release⟩,.noValue⟩, []))
    (own : a.within a) (access : AccessibleAt (fun _ => Bool.true) a p)
    (quiet : Quiet s.history) (empty : s.pending = [])
    (read : (s.mem.cell p).readAs .nat = some old) :
    Run launch s [.agent a,.agent a] (addState s a n p old) := by
  apply turn ready emitted own _ quiet empty (Fire.bump _ _ old (fun _ => read))
  intro k d m hd
  simp [Event.accesses,Bump.accesses] at hd
  rcases hd with ⟨rfl,rfl,rfl⟩
  exact access

private theorem waitRun {s : Config Nat} {a n p cmp target mode old}
    (ready : s.pc a = some (.ready n))
    (emitted : (program a).bind (·[n]?) = some (⟨a,.wait (.word p) cmp target mode,.noValue⟩, []))
    (own : a.within a) (access : AccessibleAt (fun _ => Bool.true) a p)
    (quiet : Quiet s.history) (empty : s.pending = [])
    (read : (s.mem.cell p).readAs .nat = some old) (enabled : cmp.holds old target) :
    Run launch s [.agent a,.agent a] (waitState s a n p cmp target mode) := by
  apply turn ready emitted own _ quiet empty (Fire.wait _ _ _ _ _ old read enabled)
  intro k d m hd
  simp [Event.accesses] at hd
  rcases hd with ⟨rfl,rfl,rfl⟩; exact access

private theorem entryQuiet : Quiet entryPublished.history := quietNext quietInitial (by intro t h; cases h)
private theorem firstQuiet : Quiet firstEntered.history := quietNext entryQuiet (by intro t h; cases h)
private theorem bothQuiet : Quiet bothEntered.history := quietNext firstQuiet (by intro t h; cases h)
private theorem oneReturnedQuiet : Quiet oneReturned.history := quietNext bothQuiet (by intro t h; cases h)
private theorem peerQuiet : Quiet peerReady.history := quietNext oneReturnedQuiet (by intro t h; cases h)
private theorem bothReturnedQuiet : Quiet bothReturned.history := quietNext peerQuiet (by intro t h; cases h)

private def schedule : Schedule :=
  [block,lane 0,lane 1,lane 0,lane 1,lane 1,block].flatMap fun a => [.agent a,.agent a]

/-- On K4's actual projected event programs for rank 0/CTA 0, the CTA publishes
entry, both lanes pass entry, the source peer flag allows lane 1 to continue,
and both lanes increment exit before the CTA passes threshold two. The peer
flag starts at one; both private counters start at zero. The witness covers
this branch's emitted program and physical-word semantics. -/
theorem bothLanesJoin :
    Run launch initialState schedule joined ∧
    (initialMem.cell entry).readAs .nat = some 0 ∧
    (initialMem.cell exitWord).readAs .nat = some 0 ∧
    (oneReturned.mem.cell exitWord).readAs .nat = some 1 ∧
    (joined.mem.cell entry).readAs .nat = some 1 ∧
    (joined.mem.cell exitWord).readAs .nat = some 2 ∧
    joined.trace = [(block, Frontend.RegionHandoff.ctaEntry perCta homeCta),
      (lane 0, Frontend.RegionHandoff.threadEntry perCta homeCta 1),
      (lane 1, Frontend.RegionHandoff.threadEntry perCta homeCta 1),
      (lane 0, Frontend.RegionHandoff.threadExit perCta homeCta),
      (lane 1, .wait (.word signal) .eq 1 (.shmem .acquire)),
      (lane 1, Frontend.RegionHandoff.threadExit perCta homeCta),
      (block, Frontend.RegionHandoff.ctaExit perCta homeCta 1 2)] := by
  refine ⟨?_,rfl,rfl,rfl,rfl,rfl,rfl⟩
  have r1 : Run launch initialState [.agent block,.agent block] entryPublished := by
    apply addRun (old := 0) <;> first | exact quietInitial | rfl' | decide
  have r2 : Run launch entryPublished [.agent (lane 0),.agent (lane 0)] firstEntered := by
    apply waitRun (old := 1) <;> first | exact entryQuiet | rfl' | decide | simp [Cmp.holds]
  have r3 : Run launch firstEntered [.agent (lane 1),.agent (lane 1)] bothEntered := by
    apply waitRun (old := 1) <;> first | exact firstQuiet | rfl' | decide | simp [Cmp.holds]
  have r4 : Run launch bothEntered [.agent (lane 0),.agent (lane 0)] oneReturned := by
    apply addRun (old := 0) <;> first | exact bothQuiet | rfl' | decide
  have r5 : Run launch oneReturned [.agent (lane 1),.agent (lane 1)] peerReady := by
    apply waitRun (old := 1) <;> first | exact oneReturnedQuiet | rfl' | decide
  have r6 : Run launch peerReady [.agent (lane 1),.agent (lane 1)] bothReturned := by
    apply addRun (old := 1) <;> first | exact peerQuiet | rfl' | decide
  have r7 : Run launch bothReturned [.agent block,.agent block] joined := by
    apply waitRun (old := 2) <;> first | exact bothReturnedQuiet | rfl' | decide | simp [Cmp.holds]
  exact appendRuns' r1 (appendRuns' r2 (appendRuns' r3 (appendRuns' r4 (appendRuns' r5 (appendRuns' r6 r7)))))

/-- The CTA exit wait cannot fire after only the first lane has incremented
the exit word, as checked on the very intermediate state of this run. -/
theorem oneLaneCannotJoin : ¬ ∃ mem pending v, Fire launch oneReturned.toMachine
    ⟨block, Frontend.RegionHandoff.ctaExit perCta homeCta 1 2, .noValue⟩ mem pending v := by
  rintro ⟨_,_,_,fired⟩
  cases fired with
  | wait _ _ _ _ _ old read enabled =>
    have eq : some 1 = some old := read
    cases Option.some.inj eq
    exact (by decide : ¬ 2 ≤ 1) enabled

#axiomsClean bothLanesJoin
#axiomsClean oneLaneCannotJoin

end
end K4Run

end VeriTile.Tests.TritonDistRegions
