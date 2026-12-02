-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/common_ops.py:171-196; ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/03-inter-node-allgather.py:111-177
-- Licence: MIT
-- Changes: transcribed to Lean; K15 with K16 inlined twice with fresh argument bindings and signed rank subtraction inside each region, without its `tl.static_assert` on the flag dtype; K4 with the `symm_ptr` int8 cast written at each put as the NVSHMEM byte view
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Meta.StatementAudit
import VeriTile.Staging.Dist.TritonDistProgram
import tests.lean.dist.E2ReadsFromDetermined

/-! SIMT regions and thread branches in Triton-distributed kernels, part 1
(#699, steps 1–3): lane names and `tid` under thread agents, a whole kernel of
several SIMT regions (K15/K16), and thread-0 branches nested under
launch-determined branches (K4). Forks into regions of CTA kernels are #840. -/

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

private theorem k15LineSound (w : CellWrites) : SoundLaunch (lineLaunch k15Script w) := by
  apply line_sound
  · intro a gs hs g hg e he transfer
    rcases k15Script_cases hs with ⟨_, rfl⟩ | ⟨_, rfl⟩ <;> exact k15NoInit hg he transfer
  · intro a gs hs g hg
    rcases k15Script_cases hs with ⟨_, rfl⟩ | ⟨_, rfl⟩ <;> exact k15Group hg
  · intro a gs hs g hg e he
    rcases k15Script_cases hs with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> exact k15Actor hg he
  · intro a gs c hs hc
    rcases k15Script_cases hs with ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> cases hc <;> rfl

-- The roster determines the barrier's happens-before edges. It does not
-- change which machine steps run or which program owns an occurrence.
private theorem fireWithoutRoster {l : Launch Nat}
    {members : Counter → Option (List Agent)} {a : Agent} {s f : Machine}
    {es : List Emission} {results : List (Option MemCell)}
    (group : FireGroup { l with roster := members } a s es f results) :
    FireGroup l a s es f results := by
  induction group with
  | nil s => exact .nil s
  | cons access available ordered fire _ tail =>
    refine .cons access available ordered ?_ tail
    cases fire with
    | load a p mode => exact .load a p mode
    | store a p mode v => exact .store a p mode v
    | update a p mode f => exact .update a p mode f
    | fence a mode => exact .fence a mode
    | wait a c cmp n mode old read enabled => exact .wait a c cmp n mode old read enabled
    | bump a b old read => exact .bump a b old read
    | discardAdd a p n mode old read => exact .discardAdd a p n mode old read
    | initiate a transfer sizes => exact .initiate a transfer sizes

private theorem runWithoutRoster {l : Launch Nat} {members : Counter → Option (List Agent)}
    {s f : Config Nat} {sched : Schedule}
    (run : Run { l with roster := members } s sched f) : Run l s sched f := by
  induction run with
  | nil _ => exact .nil _
  | cons step _ rest =>
    refine .cons ?_ rest
    cases step with
    | segment pc code owner access done => exact .segment pc code owner access done
    | fire pc owners group => exact .fire pc owners (fireWithoutRoster group)
    | deliver out bound count ordered disjoint access free =>
      exact .deliver out bound count ordered disjoint access free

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

/-- The fixed-event K15 launch (tier-A decision 7) uses the groups projected
from the source, with the CTA's two lanes on its phase counter. -/
theorem k15LaunchSound (w : CellWrites) : SoundLaunch (k15EventLaunch w) where
  localNext := (k15LineSound w).localNext
  footprints := (k15LineSound w).footprints
  pidLength := (k15LineSound w).pidLength
  groups := (k15LineSound w).groups
  nestedPath := fun _ _ _ run => (k15LineSound w).nestedPath _ _ _ (runWithoutRoster run)
  uniqueThreadPath := fun _ _ _ run =>
    (k15LineSound w).uniqueThreadPath _ _ _ (runWithoutRoster run)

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
(#840): it has no projection yet. -/
theorem k4WaitingUnprojected : emissions (k4Args 0) 4 k4 = none := by rfl'

-- Decision 5: the thread-0 path is only for CTAs without thread programs.
/-- error: TritonDist: a tid(0) == 0 branch in a kernel with a SIMT region requires the region fork (#840) -/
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

-- A thread-zero signal alone requires no barrier.
example (p : RegionName) : Body := triton {
  lane = tid(0)
  if lane == 0 {
    libshmem_device.signal_op(p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
  }
  libshmem_device.putmem_signal_block(p, p, 8, p, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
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

#axiomsClean laneNames
#axiomsClean tidIsLane
#axiomsClean tidYUnprojected
#axiomsClean tidCtaUnprojected
#axiomsClean k15TwoRegions
#axiomsClean k15LaunchRoster
#axiomsClean k4IntraNode
#axiomsClean k4WaitingUnprojected
#axiomsClean k15LaunchSound

end VeriTile.Tests.TritonDistRegions
