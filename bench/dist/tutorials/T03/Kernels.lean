-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/03-inter-node-allgather.py:61-95,111-177
-- Licence: MIT
-- Changes: transcribed to Lean; complete K3 body verbatim and complete K4 body with the int8 pointer cast at T03:132 written at each NVSHMEM byte-view put operand. Typed `with_triton_signature` verbatim forms and their frontend diagnostics are checked in `SourceCases.lean.in`.
import VeriTile.Meta.StatementAudit
import VeriTile.Triton.DSL.CallSignature
import VeriTile.Dist.Frontend.TritonDist.Segments

/-! Typed launch signatures and elaborable distributed `Body` quotations for
Tutorial 03 (`all_gather_push_1d_kernel` K3 and `all_gather_push_2d_kernel` K4).

`check_sources.py` checks:
- complete verbatim K3 and K4 bodies plus their typed `CallSignature` contracts
  against `SourceCases.lean.in` using `scripts/bench/jit_correspondence.py`,
  together with the exact frontend diagnostics that currently reject the
  `with_triton_signature` forms (`forkBlock` treating `tl.region` declarations
  as CTA writes, and `T03:132` standalone `tl.cast(..., tl.pointer_type(tl.int8))`);
- AST equality of `all_gather_push_1d_kernel` below against the verbatim pinned
  K3 body, and of `all_gather_push_2d_kernel` below against the pinned K4 body
  with `T03:132` inlined at the four NVSHMEM put operands. -/

namespace VeriTile.Bench.T03
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist

/-- Typed call signature for K3 (`all_gather_push_1d_kernel`, `T03:62-63`).
The host allocates `symm_ag_buffer` as `torch.int8` (`T03:268`) and
`symm_signals` with `NVSHMEM_SIGNAL_DTYPE` (`torch.int64`, `T03:276-278`). -/
def push1dSignature : CallSignature where
  pointers := [("symm_ptr", .i8), ("symm_flag", .i64)]
  scalars := [("bytes_per_rank", .integer), ("rank", .integer), ("signal_value", .integer)]
  constexpr := ["WORLD_SIZE"]

/-- Typed call signature for K4 (`all_gather_push_2d_kernel`, `T03:112-120`). -/
def push2dSignature : CallSignature where
  pointers := [("symm_ptr", .i8), ("symm_flag", .i64)]
  scalars := [("bytes_per_rank", .integer), ("rank", .integer), ("signal_value", .integer)]
  constexpr := ["NNODES", "WORLD_SIZE"]

/-- K3 `all_gather_push_1d_kernel` (`T03:62-95`), complete verbatim body
elaborating as a distributed `Body` under implicit SIMT-region inference (#912). -/
def all_gather_push_1d_kernel
    (symm_ptr symm_flag : RegionName)
    (bytes_per_rank WORLD_SIZE rank signal_value : Nat) :
    Body := triton {
  pid = tl.program_id(0)
  thread_idx = tid(0)
  if pid == rank {
    peer = thread_idx
    if peer < WORLD_SIZE and peer != rank {
      libshmem_device.signal_wait_until(
        symm_flag + peer,
        libshmem_device.NVSHMEM_CMP_EQ,
        signal_value)
    }
    __syncthreads()
  } else {
    peer = pid
    segment = rank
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

/-- K4 `all_gather_push_2d_kernel` (`T03:112-177`), complete body with the
`symm_ptr = tl.cast(symm_ptr, tl.pointer_type(tl.int8))` rebinding at `T03:132`
inlined into each NVSHMEM byte-view operand so the body elaborates under #912. -/
def all_gather_push_2d_kernel
    (symm_ptr symm_flag : RegionName)
    (bytes_per_rank NNODES WORLD_SIZE rank signal_value : Nat) :
    Body := triton {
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

/-- Minimal concrete launch arguments for inspecting K3 and K4 CTA/lane cuts
on a 2-node × 2-rank (`WORLD_SIZE = 4`) geometry with 2-byte segments. -/
private def t03Args (rank pid : Nat) : LaunchArgs :=
  { agent := .cta ⟨rank, [pid]⟩
    numRanks := 4
    symmetric := fun _ => Bool.true
    waitReading := .eq
    order := fun _ _ => Equiv.refl _
    wholeCta := Bool.true
    threadCount := 4
    signalRegion := fun p => if p.region = "flag" then some (.nvshmem Bool.true) else none
    collectiveReady := fun _ => Bool.true
    byteRange := fun _ addr offset count =>
      some ((List.range count).map fun i => { addr with offset := addr.offset + offset.getD 0 + i }) }

private noncomputable def collectEvents (args : LaunchArgs) (pc : Cursor) (s : BlockState) :
    Nat → Option (List Dist.Event)
  | 0 => some []
  | fuel + 1 => do
    let cut ← pc.prepare args s
    match cut.next with
    | none => return []
    | some (group, rest) =>
      let events : List Dist.Event := group.head.event :: group.tail.map (·.event)
      let more ← collectEvents args (rest.resume group (List.replicate (group.tail.length + 1) none))
        cut.evaluated.state fuel
      return events ++ more

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1500000 in
/-- K3 sender CTA (`pid = 1` on `rank = 0`, 2-byte segments, `signal_value = 11`)
emits one blocking `putmem_signal_block` targeting rank 1, segment 0 (`bytes 0..1`)
and flag word 0. -/
theorem k3_sender_emits_put_signal :
    let body := all_gather_push_1d_kernel "buf" "flag" 2 4 0 11
    let st : BlockState := { (default : BlockState) with pids := DistState.programIds [1] }
    collectEvents (t03Args 0 1) body.start st 4 =
      some [.initiate ⟨[⟨.global 0, "buf", 0⟩, ⟨.global 0, "buf", 1⟩],
        [⟨.global 1, "buf", 0⟩, ⟨.global 1, "buf", 1⟩], Bool.false,
        some ⟨.word ⟨.global 1, "flag", 0⟩, .set, 11, .shmem .release⟩⟩] := by
  rfl'

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1500000 in
/-- K4 cross-node sender CTA (`pid = 2` on `rank = 0`, `NNODES = 2`, `WORLD_SIZE = 4`)
emits one non-blocking `putmem_signal_nbi_block` targeting rank 2, segment 0
(`bytes 0..1`) and flag word 0. -/
theorem k4_crossnode_emits_nbi_put_signal :
    let body := all_gather_push_2d_kernel "buf" "flag" 2 2 4 0 11
    let st : BlockState := { (default : BlockState) with pids := DistState.programIds [2] }
    collectEvents (t03Args 0 2) body.start st 4 =
      some [.initiate ⟨[⟨.global 0, "buf", 0⟩, ⟨.global 0, "buf", 1⟩],
        [⟨.global 2, "buf", 0⟩, ⟨.global 2, "buf", 1⟩], Bool.true,
        some ⟨.word ⟨.global 2, "flag", 0⟩, .set, 11, .shmem .release⟩⟩] := by
  rfl'

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1500000 in
/-- K4 intra-node relay CTA (`pid = 3` on `rank = 0`, `NNODES = 2`, `WORLD_SIZE = 4`)
emits thread 0's wait on `flag[2]`, the A13 CTA phase barrier pair, and the CTA's
blocking `putmem_signal_block` forwarding segment 2 (`bytes 4..5`) to rank 1. -/
theorem k4_intranode_relay_emits_wait_barrier_put :
    let c : Cta := ⟨0, [3]⟩
    let body := all_gather_push_2d_kernel "buf" "flag" 2 2 4 0 11
    let st : BlockState := { (default : BlockState) with pids := DistState.programIds [3] }
    collectEvents (t03Args 0 3) body.start st 6 =
      some [.wait (.word ⟨.global 0, "flag", 2⟩) .eq 11 (.shmem .acquire),
            .bump ⟨.phase c 0, .add, 1, .atomic .cta .release⟩,
            .wait (.phase c 0) .ge 1 (.atomic .cta .acquire),
            .initiate ⟨[⟨.global 0, "buf", 4⟩, ⟨.global 0, "buf", 5⟩],
              [⟨.global 1, "buf", 4⟩, ⟨.global 1, "buf", 5⟩], Bool.false,
              some ⟨.word ⟨.global 1, "flag", 2⟩, .set, 11, .shmem .release⟩⟩] := by
  rfl'

#axiomsClean k3_sender_emits_put_signal
#axiomsClean k4_crossnode_emits_nbi_put_signal
#axiomsClean k4_intranode_relay_emits_wait_barrier_put

end VeriTile.Bench.T03
