-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:69-311
-- Licence: MIT
-- Changes: compiled repaired D3 source slices (C1-C15 from all_to_all_vdev_2d_offset_inter_node_fixed.py), per-step agentProgramLocal cursor lowerings, and C1-C15 source-to-step map (#1534)
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.ForwardingNoIntraBar
import VeriTile.Dist.Frontend.TritonDist.DistProcedures
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Dist.Frontend.TritonExt.Profiler
import VeriTile.Dist.Frontend.TritonExt.Constexpr
import VeriTile.Dist.Frontend.TritonExt.Range
import VeriTile.Dist.Frontend.TritonExt.PointerOperands
import VeriTile.Staging.Dist.TritonDistProgram
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # D3 (`all_to_all_vdev_2d_offset_inter_node`) Compiled Repaired Source Slices & Cuts (`#1534`)

## Exact Frontend Probe Boundary on `main@2264c1954`

Probing the complete repaired entry `SourceCasesFixed.lean.in` through `lake env lean --stdin`
currently fails with the exact diagnostic:
```
<stdin>:45:26: error: distributed source requires stable actuals
```
at the first `single_block_prefix_sum_kernel_scan_scan` call (repaired L166 / pinned L155),
whose pointer actuals `rank_major_in_splits + nid * splits_per_node` and
`per_node_offsets + nid * splits_per_node` are offset sums (awaiting `#1476` step 2 for
whole-entry root elaboration, alongside CTA loops containing checked scan calls / `__syncthreads`
and M7 unspecified warp shuffles inside the scan helper).

## What Compiles Today from `all_to_all_vdev_2d_offset_inter_node_fixed.py`

Every communication, synchronization, zeroing, forwarding, waiting, and pull block of C1–C15
in `all_to_all_vdev_2d_offset_inter_node_fixed.py` **already elaborates cleanly** through the
real `triton_dist` frontend (`with_triton_signature ... in triton { ... }`) in isolation:

1. **Compiled repaired source slices (11 verbatim + 3 specialized; checked against
   `all_to_all_vdev_2d_offset_inter_node_fixed.py` by `check_sources.py` with 4 rejection controls):**
   - Verbatim slices (11):
     - `c8ZeroSlice` (C8, fixed L146–149): thread-0 `signal_op(..., 0, NVSHMEM_SIGNAL_SET, rank)` loops
       zeroing `signal_pad + 0..nnodes` and `fwd_signal + 0..local_world_size - 1` (zero plain stores).
     - `openPeBarSlice` (C8, fixed L150 and L154): `quiet()` + `barrier_all_block()`; the C8
       `__syncthreads()` and the local stage reset between them (L151–153, #1621) are left out.
     - `gr1Slice` (C1, fixed L189–191): `quiet()` + `barrier_on_this_grid(grid_barrier_signal, True)` + `membar(scope="gl")`.
     - `hop1PushTailSlice` (C2, fixed L238–248): `membar("gl")` + `quiet()` + `fence()` + `signal_op(per_node_data_signal + node_id, 1, NVSHMEM_SIGNAL_ADD, tgt_relay)`.
     - `c3MetaWaitSlice` (C3, fixed L253): `signal_wait_until(signal_pad, NVSHMEM_CMP_EQ, 2 * world_size)`.
     - `c4RelayWaitSlice` (C4, fixed L289–290): `for relay_src_node in range(nnodes): signal_wait_until(per_node_data_signal + relay_src_node, NVSHMEM_CMP_GE, num_pid - 1)`.
     - `c11FwdPutSlice` (C11, fixed L291–301): Hop-2 `putmem_nbi_block` loop from `transfer_buffer` to each same-node reader's `fwd_buffer`, loading `relay_splits`/`relay_offsets`.
     - `c11QuietSignalSlice` (C11, fixed L302–311): `quiet()` + `for fwd_local_rank in range(local_world_size): signal_op(fwd_signal + local_rank, 1, NVSHMEM_SIGNAL_SET, ...)`.
     - `gr2Slice` (C5, fixed L312–314): `quiet()` + `barrier_on_this_grid(grid_barrier_signal, True)` + `membar(scope="sys")`.
     - `c12C14WaitsSlice` (C12 + C14, fixed L318–320, with C6 peer poll deleted): `for fwd_relay in range(local_world_size): signal_wait_until(fwd_signal + fwd_relay, NVSHMEM_CMP_EQ, 1)` + `signal_wait_until(signal_pad, NVSHMEM_CMP_EQ, 2 * world_size)`.
     - `closeBarSlice` (C7, fixed L345–348): `quiet()` + `barrier_on_this_grid(grid_barrier_signal, True)` + `if pid == 0: barrier_all_block()`.
   - Specialized slices (3, checked via named substitutions in `check_sources.py`:
     `exchange_meta_signal -> signal_pad`, `range(pid - 1, splits_per_node, num_pid - 1) -> range(splits_per_node)`,
     and resolved `rank_in_row` ternaries):
     - `metaExchangeSlice` (fixed L196–214): warp `putmem_signal_nbi_warp` loop for `recv_splits` and `recv_offsets`.
     - `hop1PutSlice` (C10, fixed L216–237): Hop-1 `putmem_nbi_block` into `transfer_buffer` plus the two C10 descriptor puts (`relay_splits`, `relay_offsets`).
     - `c13PullSlice` (C13, fixed L322–341): own-rank `getmem_block` loop reading `fwd_buffer` on PE `rank` into local `output`.
   - Zero `barrier_all_intra_node_atomic_cas_block` anywhere (C15).
   - **Lowering coverage:** 11 of the 14 slices have kernel-checked `flatEvents` lowering lemmas
     (all 10 non-data-put verbatim slices via `verbatim_*_lowers` plus the specialized
     `metaExchangeSlice` via `verbatim_metaExchange_lowers`); the remaining 3 dynamic-load slices
     (`hop1PutSlice`, `c11FwdPutSlice`, `c13PullSlice`) elaborate through the front end without
     `flatEvents` lowering lemmas here.

2. **Primitive-body re-expression of `ForwardingNoIntraBar.fwdNoIntraBarLaunch` (§3, `metaStepCursor` / `pushStepCursor`):**
   Every one of the `59` `metaCta r` steps and `27` `pushCta r` steps of the abstract model
   `ForwardingNoIntraBar.fwdNoIntraBarLaunch` is re-expressed using single-call front-end primitive
   bodies (`stepSignalSet0Body`, `stepSignalAdd1Body`, `stepSignalWaitGe1Body`, `stepPutNbiBody`,
   `stepPutSignalNbiBody`, `stepQuietBody`, etc.) chosen by matching on `metaNoIntraStepKind` /
   `pushStepKind` with offsets computed in Lean from `Params`, and proved `Cursor.ReadFree`,
   `Cursor.ValidWork`, and matching `metaNoIntraRepStep` / `pushRepStep` via `agentProgramLocal`.
   **Important:** No theorem here connects the 14 compiled source slices (or `verbatim_*_lowers`)
   to `metaStepCursor` / `pushStepCursor` or to `repairedSliceLaunch`. `repairStepMap` is a
   documentation table of strings and step indices (`#guard length == 17` and C15-empty).

3. **Explicit divergences and scope limits (`#1534` acceptance sentence 1 remains open):**
   - The launch's primitive step bodies differ from the compiled source slices in four ways:
     (a) forward signal is `ADD 1` / wait `GE 1` in the launch vs. `SET 1` / `EQ 1` in the source
         (`verbatim_c11QuietSignal_lowers`, `verbatim_c12C14Waits_lowers`);
     (b) metadata signal is 8 split per-sender words waited `GE 1` in the launch vs. one
         `exchange_meta_signal` counter waited `EQ 2 * world_size` in the source;
     (c) signal/staging regions `meta_signal`, `relay_signal`, `fwd_signal`, `recv_splits`,
         `recv_offsets` in the launch do not exist in the source (which uses a single `signal_pad`
         with offsets);
     (d) metadata put is block-level `putmem_signal_nbi_block` in the launch vs. warp-level
         `putmem_signal_nbi_warp` in the source.
   - This work is model-level evidence (not the lowered repaired entry); `#1534` acceptance sentence 1
     (deriving the launch from the lowered repaired source bodies, and whole-entry elaboration of
     `SourceCasesFixed.lean.in` pending `#1476` step 2) remains open.
   - Local metadata scans (`buildMetaSeg`, `computeOutMetaSeg`) and local copy segments
     (`readMetaForPushSeg`, `localCopySeg`) remain abstract segments because the scan helper's
     warp shuffles are unspecified under M7 and `#1476` step 2 is pending.
-/

namespace VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceCuts
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.Constexpr
open VeriTile.Dist.Frontend.TritonExt.Range
open VeriTile.Dist.Frontend.TritonExt.PointerElementAlias
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingNoIntraBar
open private Shmem.lowerCopy Shmem.localCell Shmem.delivered Shmem.isBlock Shmem.remoteWord from VeriTile.Dist.Frontend.TritonDist.Shmem
open private prepareLocal enterDist from VeriTile.Staging.Dist.TritonDistProgram
open private noAtomicStmt visitWork visitNodes visitNode visitSite lowerSite lowerShmem stepPrefixCode stepPrefixStmt Prefix.run bytesAt scalarAddress operandAddress operandValue operandNat nvSignalOperand readOperand pointerAddr scalarNat CallSite.checkedReading CallSite.operandType operandName SignalStorage.agrees from VeriTile.Dist.Frontend.TritonDist.Segments

set_option maxRecDepth 24000
set_option maxHeartbeats 60000000
set_option linter.unusedVariables false

/-! ### Local kernel-checked `rfl` tactic (matching `RingConsumerCuts.ring_kernel_rfl`) -/

section tactics
open Lean Meta Elab Tactic

/-- Kernel-checked `Eq.refl` for `Cursor.prepare` / `projectFlat` reductions. -/
elab "d3_kernel_rfl" : tactic => liftMetaFinishingTactic fun g => do
  let g ← g.cleanup
  let (xs, g') ← g.revert (clearAuxDeclsInsteadOfRevert := Bool.true) (← g.getDecl).lctx.getFVarIds
  g'.withContext do
    let ty ← instantiateMVars (← g'.getType)
    let pf ← forallTelescope ty fun ys body => do
      let some (_, lhs, _) := body.eq? | throwError "d3_kernel_rfl: the goal is not an equality"
      mkLambdaFVars ys (← mkEqRefl lhs)
    let lvls := (collectLevelParams {} ty).params.toList
    let c ← withOptions (Elab.async.set · Bool.false) <| mkAuxLemma lvls ty pf
    g'.assign (mkConst c (lvls.map mkLevelParam))
  let _ := xs

end tactics

/-! ## 1. Verbatim Compiled Repaired Source Slices (`all_to_all_vdev_2d_offset_inter_node_fixed.py`) -/

def sigPadOnlySig : CallSignature where
  pointers := [("signal_pad", .i64)]
  constexpr := ["local_world_size"]

def emptySliceSig : CallSignature where
  pointers := []

def gridBarSliceSig : CallSignature where
  pointers := [("grid_barrier_signal", .i64)]

def c3WaitSliceSig : CallSignature where
  pointers := [("signal_pad", .i64)]

def c2TailSliceSig : CallSignature where
  pointers := [("signal_pad", .i64)]
  scalars := [("tgt_relay", .integer)]
  constexpr := ["local_world_size"]

def metaExSliceSig : CallSignature where
  pointers := [("in_splits_offsets", .i32), ("trans_in_splits_offsets", .i32),
               ("recv_splits_offsets", .i32), ("signal_pad", .i64)]
  scalars := [("warp_id", .integer)]
  constexpr := ["num_expert_per_rank", "num_warps"]

def hop1PutSliceSig : CallSignature where
  pointers := [("in_splits", .i32), ("trans_in_splits_offsets", .i32),
               ("relay_splits", .i32), ("input", .bf16), ("transfer_buffer", .bf16)]
  constexpr := ["max_num_token", "token_len_elem", "local_world_size", "num_expert_per_rank"]

def c11FwdPutSliceSig : CallSignature where
  pointers := [("relay_splits", .i32), ("transfer_buffer", .bf16)]
  constexpr := ["max_num_token", "token_len_elem", "local_world_size", "num_expert_per_rank"]

def c13PullSliceSig : CallSignature where
  pointers := [("recv_splits_offsets", .i32), ("out_splits", .i32),
               ("output", .bf16), ("transfer_buffer", .bf16)]
  constexpr := ["max_num_token", "token_len_elem", "local_world_size", "num_expert_per_rank"]

/-- C8 verbatim slice (`all_to_all_vdev_2d_offset_inter_node_fixed.py:147-150`):
thread 0 zeroes `signal_pad + 0..nnodes` and `fwd_signal + 0..local_world_size - 1`
strictly via NVSHMEM `signal_op(..., 0, NVSHMEM_SIGNAL_SET, rank)` (zero plain stores). -/
def c8ZeroSlice (signal_pad : RegionName) (local_world_size : Nat) : Body :=
  with_triton_signature sigPadOnlySig in triton {
    rank = dl.rank()
    world_size = dl.num_ranks()
    nnodes = world_size // local_world_size
    fwd_signal = signal_pad + 1 + nnodes + local_world_size
    for zero_word in range(1 + nnodes):
        libshmem_device.signal_op(signal_pad + zero_word, 0, libshmem_device.NVSHMEM_SIGNAL_SET, rank)
    for zero_word in range(local_world_size):
        libshmem_device.signal_op(fwd_signal + zero_word, 0, libshmem_device.NVSHMEM_SIGNAL_SET, rank)
  }

/-- C8 opening `quiet()` + PE barrier verbatim slice (`fixed.py:150, 154`; the C8
`__syncthreads()` and the local stage reset at L151-153 are left out, #1621). -/
def openPeBarSlice : Body :=
  with_triton_signature emptySliceSig in triton {
    libshmem_device.quiet()
    libshmem_device.barrier_all_block()
  }

/-- C1 `quiet()` + GR1 cooperative grid barrier + `membar(scope="gl")` (`fixed.py:190-192`). -/
def gr1Slice (grid_barrier_signal : RegionName) : Body :=
  with_triton_signature gridBarSliceSig in triton {
    libshmem_device.quiet()
    barrier_on_this_grid(grid_barrier_signal, True)
    membar(scope="gl")
  }

/-- Metadata exchange `putmem_signal_nbi_warp` loop (`fixed.py:197-215`). -/
def metaExchangeSlice
    (in_splits_offsets trans_in_splits_offsets recv_splits_offsets signal_pad : RegionName)
    (num_expert_per_rank num_warps : Nat) : Body :=
  with_triton_signature metaExSliceSig in triton {
    rank = dl.rank()
    world_size = dl.num_ranks()
    nsplits = world_size * num_expert_per_rank
    splits_elem_size = tl.constexpr(in_splits_offsets.dtype.element_ty.primitive_bitwidth) // 8
    per_node_offsets = trans_in_splits_offsets + nsplits
    recv_offsets = recv_splits_offsets + nsplits
    for tgt_rank in range(warp_id, world_size, num_warps):
        libshmem_device.putmem_signal_nbi_warp(
            recv_splits_offsets + rank * num_expert_per_rank,
            in_splits_offsets + tgt_rank * num_expert_per_rank,
            num_expert_per_rank * splits_elem_size,
            signal_pad,
            1,
            libshmem_device.NVSHMEM_SIGNAL_ADD,
            tgt_rank,
        )
        libshmem_device.putmem_signal_nbi_warp(
            recv_offsets + rank * num_expert_per_rank,
            per_node_offsets + tgt_rank * num_expert_per_rank,
            num_expert_per_rank * splits_elem_size,
            signal_pad,
            1,
            libshmem_device.NVSHMEM_SIGNAL_ADD,
            tgt_rank,
        )
  }

/-- Hop-1 data put + C10 descriptor puts (`fixed.py:217-238`, `rank_in_row = True`,
specialized to 2 CTAs/PE where `pid = 1, num_pid = 2` gives `range(splits_per_node)`). -/
def hop1PutSlice
    (in_splits trans_in_splits_offsets relay_splits input transfer_buffer : RegionName)
    (max_num_token token_len_elem local_world_size num_expert_per_rank : Nat) : Body :=
  with_triton_signature hop1PutSliceSig in triton {
    rank = dl.rank()
    world_size = dl.num_ranks()
    node_id = rank // local_world_size
    local_rank = rank % local_world_size
    nnodes = world_size // local_world_size
    nsplits = world_size * num_expert_per_rank
    splits_per_node = num_expert_per_rank * local_world_size
    data_elem_size = tl.constexpr(input.dtype.element_ty.primitive_bitwidth) // 8
    splits_elem_size = tl.constexpr(in_splits.dtype.element_ty.primitive_bitwidth) // 8
    token_len_bytes_i64 = tl.cast(token_len_elem * data_elem_size, tl.int64)
    token_len_elem_i64 = tl.cast(token_len_elem, tl.int64)
    in_offsets = in_splits + nsplits
    relay_offsets = relay_splits + nsplits
    per_node_offsets = trans_in_splits_offsets + nsplits
    for tgt_node_offset in range(nnodes):
        tgt_node = (node_id + tgt_node_offset) % nnodes
        tgt_relay = local_rank + tgt_node * local_world_size
        for idx in range(splits_per_node):
            tgt_local_rank = idx // num_expert_per_rank
            eid = idx % num_expert_per_rank
            tgt_rank = tgt_local_rank + tgt_node * local_world_size
            split_id = tgt_rank * num_expert_per_rank + eid
            split_val = ld(in_splits + split_id)
            offset_val = ld(in_offsets + split_id)
            per_node_off_val = ld(per_node_offsets + tgt_rank * num_expert_per_rank + eid)
            libshmem_device.putmem_nbi_block(
                transfer_buffer +
                tl.cast(node_id * max_num_token + per_node_off_val, tl.int64) * token_len_elem_i64,
                input + tl.cast(offset_val, tl.int64) * token_len_elem_i64,
                tl.cast(split_val, tl.int64) * token_len_bytes_i64,
                tgt_relay,
            )
            libshmem_device.putmem_nbi_block(relay_splits + node_id * splits_per_node + idx, in_splits + split_id, splits_elem_size, tgt_relay)
            libshmem_device.putmem_nbi_block(relay_offsets + node_id * splits_per_node + idx,
                                             per_node_offsets + tgt_rank * num_expert_per_rank + eid,
                                             splits_elem_size, tgt_relay)
  }

/-- C2 push-tail verbatim slice (`fixed.py:239-249`): `membar("gl")`, `quiet()`, `fence()`,
and `signal_op(per_node_data_signal + node_id, 1, NVSHMEM_SIGNAL_ADD, tgt_relay)`. -/
def hop1PushTailSlice (signal_pad : RegionName) (local_world_size : Nat) : Body :=
  with_triton_signature c2TailSliceSig in triton {
    rank = dl.rank()
    node_id = rank // local_world_size
    per_node_data_signal = signal_pad + 1
    membar(scope="gl")
    libshmem_device.quiet()
    libshmem_device.fence()
    libshmem_device.signal_op(
        per_node_data_signal + node_id,
        1,
        libshmem_device.NVSHMEM_SIGNAL_ADD,
        tgt_relay,
    )
  }

/-- C3 SHMEM-family metadata wait verbatim slice (`fixed.py:254`). -/
def c3MetaWaitSlice (signal_pad : RegionName) : Body :=
  with_triton_signature c3WaitSliceSig in triton {
    world_size = dl.num_ranks()
    libshmem_device.signal_wait_until(signal_pad, libshmem_device.NVSHMEM_CMP_EQ, 2 * world_size)
  }

/-- C4 relay own-rank signal wait loop verbatim slice (`fixed.py:289-290`). -/
def c4RelayWaitSlice (signal_pad : RegionName) (local_world_size : Nat) : Body :=
  with_triton_signature sigPadOnlySig in triton {
    num_pid = tl.num_programs(0)
    world_size = dl.num_ranks()
    nnodes = world_size // local_world_size
    per_node_data_signal = signal_pad + 1
    for relay_src_node in range(nnodes):
        libshmem_device.signal_wait_until(per_node_data_signal + relay_src_node, libshmem_device.NVSHMEM_CMP_GE, num_pid - 1)
  }

/-- C11 Hop-2 forwarding put loop verbatim slice (`fixed.py:291-301`, reading
`relay_splits`/`relay_offsets` and putting from own `transfer_buffer` to reader's `fwd_buffer`). -/
def c11FwdPutSlice
    (relay_splits transfer_buffer : RegionName)
    (max_num_token token_len_elem local_world_size num_expert_per_rank : Nat) : Body :=
  with_triton_signature c11FwdPutSliceSig in triton {
    rank = dl.rank()
    world_size = dl.num_ranks()
    node_id = rank // local_world_size
    local_rank = rank % local_world_size
    nnodes = world_size // local_world_size
    nsplits = world_size * num_expert_per_rank
    splits_per_node = num_expert_per_rank * local_world_size
    data_elem_size = tl.constexpr(transfer_buffer.dtype.element_ty.primitive_bitwidth) // 8
    token_len_bytes_i64 = tl.cast(token_len_elem * data_elem_size, tl.int64)
    token_len_elem_i64 = tl.cast(token_len_elem, tl.int64)
    relay_offsets = relay_splits + nsplits
    fwd_buffer = transfer_buffer + tl.cast((nnodes + 1) * max_num_token, tl.int64) * token_len_elem_i64
    for fwd_src_node in range(nnodes):
        for fwd_idx in range(splits_per_node):
            fwd_split = ld(relay_splits + fwd_src_node * splits_per_node + fwd_idx)
            fwd_off = ld(relay_offsets + fwd_src_node * splits_per_node + fwd_idx)
            libshmem_device.putmem_nbi_block(
                fwd_buffer +
                tl.cast((local_rank * nnodes + fwd_src_node) * max_num_token + fwd_off, tl.int64) * token_len_elem_i64,
                transfer_buffer + tl.cast(fwd_src_node * max_num_token + fwd_off, tl.int64) * token_len_elem_i64,
                tl.cast(fwd_split, tl.int64) * token_len_bytes_i64,
                fwd_idx // num_expert_per_rank + node_id * local_world_size,
            )
  }

/-- C11 Hop-2 `quiet()` + `fwd_signal` `NVSHMEM_SIGNAL_SET 1` loop (`fixed.py:302-311`,
with C15 deleting the L272 intra-node CAS barrier). -/
def c11QuietSignalSlice (signal_pad : RegionName) (local_world_size : Nat) : Body :=
  with_triton_signature sigPadOnlySig in triton {
    rank = dl.rank()
    world_size = dl.num_ranks()
    node_id = rank // local_world_size
    local_rank = rank % local_world_size
    nnodes = world_size // local_world_size
    fwd_signal = signal_pad + 1 + nnodes + local_world_size
    libshmem_device.quiet()
    for fwd_local_rank in range(local_world_size):
        libshmem_device.signal_op(
            fwd_signal + local_rank,
            1,
            libshmem_device.NVSHMEM_SIGNAL_SET,
            fwd_local_rank + node_id * local_world_size,
        )
  }

/-- C5 `quiet()` + GR2 cooperative grid barrier + `membar(scope="sys")` (`fixed.py:312-314`). -/
def gr2Slice (grid_barrier_signal : RegionName) : Body :=
  with_triton_signature gridBarSliceSig in triton {
    libshmem_device.quiet()
    barrier_on_this_grid(grid_barrier_signal, True)
    membar(scope="sys")
  }

/-- C12 own-rank forward-signal waits + C14 own-rank metadata-signal wait (`fixed.py:318-320`,
with C6 peer-word poll deleted). -/
def c12C14WaitsSlice (signal_pad : RegionName) (local_world_size : Nat) : Body :=
  with_triton_signature sigPadOnlySig in triton {
    world_size = dl.num_ranks()
    nnodes = world_size // local_world_size
    fwd_signal = signal_pad + 1 + nnodes + local_world_size
    for fwd_relay in range(local_world_size):
        libshmem_device.signal_wait_until(fwd_signal + fwd_relay, libshmem_device.NVSHMEM_CMP_EQ, 1)
    libshmem_device.signal_wait_until(signal_pad, libshmem_device.NVSHMEM_CMP_EQ, 2 * world_size)
  }

/-- C13 own-rank `getmem_block` pull loop (`fixed.py:322-341`, `rank_in_row = True`):
every `getmem_block` reads from rank `rank`'s own `fwd_buffer` into `output`. -/
def c13PullSlice
    (recv_splits_offsets out_splits output transfer_buffer : RegionName)
    (max_num_token token_len_elem local_world_size num_expert_per_rank : Nat) : Body :=
  with_triton_signature c13PullSliceSig in triton {
    pid = tl.program_id(0)
    num_pid = tl.num_programs(0)
    rank = dl.rank()
    world_size = dl.num_ranks()
    node_id = rank // local_world_size
    nnodes = world_size // local_world_size
    nsplits = world_size * num_expert_per_rank
    splits_per_node = num_expert_per_rank * local_world_size
    data_elem_size = tl.constexpr(output.dtype.element_ty.primitive_bitwidth) // 8
    token_len_bytes_i64 = tl.cast(token_len_elem * data_elem_size, tl.int64)
    token_len_elem_i64 = tl.cast(token_len_elem, tl.int64)
    out_source_offset = out_splits + nsplits
    recv_offsets = recv_splits_offsets + nsplits
    fwd_buffer = transfer_buffer + tl.cast((nnodes + 1) * max_num_token, tl.int64) * token_len_elem_i64
    for src_node_offset in range(nnodes):
        src_node = (node_id + src_node_offset) % nnodes
        for idx in range(pid, splits_per_node, num_pid):
            tgt_local_rank = idx // num_expert_per_rank
            eid = idx % num_expert_per_rank
            tgt_rank = tgt_local_rank + src_node * local_world_size
            split_id = eid * world_size + tgt_rank
            store_offset_val = ld(out_source_offset + split_id)
            split_val = ld(out_splits + split_id)
            per_node_off_val = ld(recv_offsets + tgt_rank * num_expert_per_rank + eid)
            libshmem_device.getmem_block(
                output + tl.cast(store_offset_val, tl.int64) * token_len_elem_i64,
                fwd_buffer + tl.cast((tgt_local_rank * nnodes + src_node) * max_num_token + per_node_off_val,
                                     tl.int64) * token_len_elem_i64,
                tl.cast(split_val, tl.int64) * token_len_bytes_i64,
                rank,
            )
  }

/-- C7 `quiet()` + GR3 cooperative grid barrier + closing `if pid == 0: barrier_all_block()`
(`fixed.py:345-348`). -/
def closeBarSlice (grid_barrier_signal : RegionName) : Body :=
  with_triton_signature gridBarSliceSig in triton {
    pid = tl.program_id(0)
    libshmem_device.quiet()
    barrier_on_this_grid(grid_barrier_signal, True)
    if pid == 0:
        libshmem_device.barrier_all_block()
  }

/-! ### Kernel-checked `projectFlat` lowering proofs for the verbatim repaired slices -/

/-- `LaunchArgs` for lowering the verbatim repaired slices on the 2-node × 2-local-rank,
2-CTA/PE geometry (`teamKey = 0` → `peBar = .rendezvous 1`;
`cooperativeGrid = some (2 * r + 2, 2)` → `gridBar r = .rendezvous (4 * (r + 1))`). -/
def verbatimSliceArgs (r : Fin 4) (pid : Nat) : LaunchArgs where
  agent := .cta ⟨r.val, [pid]⟩
  numRanks := 4
  symmetric := fun name =>
    name == "signal_pad" || name == "transfer_buffer" || name == "recv_splits_offsets" ||
    name == "in_splits_offsets" || name == "trans_in_splits_offsets" || name == "per_node_offsets"
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.true
  collectiveReady := fun _ => Bool.true
  teamKey := 0
  cooperativeGrid := some (2 * r.val + 2, 2)
  signalRegion := fun addr =>
    if addr.region == "signal_pad" then some (.nvshmem Bool.true)
    else if addr.region == "grid_barrier_signal" then some .int64
    else none

/-- Minimal 2-CTA block state (`pids 0 = pid`, `numPids 0 = 2`). -/
def verbatimBlock (pid : Nat) (tgtRelay : Int := 0) : BlockState :=
  let s : BlockState :=
    { (default : BlockState) with
      pids := DistState.programIds [pid]
      numPids := fun ax => if ax = 0 then 2 else 1 }
  s.setReg "tgt_relay" .int [] (Tile.scalar tgtRelay)

/-- Event list extracted from `projectFlat` on a compiled slice. -/
noncomputable def flatEvents (args : LaunchArgs) (cuts : Nat) (b : Body) (st : BlockState) :
    Option (List Event) :=
  (projectFlat args cuts b.start st).map fun items =>
    items.filterMap fun
      | .inr e => some e.event
      | .inl _ => none

/-- Verbatim `c8ZeroSlice` lowers on every rank `r : Fin 4` to the 5 own-rank `.shmem .release`
`SET 0` bumps (`signal_pad[0..2]` and `fwd_signal[0..1] = signal_pad[5..6]`) with zero plain stores. -/
theorem verbatim_c8Zero_lowers (r : Fin 4) :
    flatEvents (verbatimSliceArgs r 0) 10 (c8ZeroSlice "signal_pad" 2) (verbatimBlock 0) =
      some [
        .bump ⟨.word ⟨.global r.val, "signal_pad", 0⟩, .set, 0, .shmem .release⟩,
        .bump ⟨.word ⟨.global r.val, "signal_pad", 1⟩, .set, 0, .shmem .release⟩,
        .bump ⟨.word ⟨.global r.val, "signal_pad", 2⟩, .set, 0, .shmem .release⟩,
        .bump ⟨.word ⟨.global r.val, "signal_pad", 5⟩, .set, 0, .shmem .release⟩,
        .bump ⟨.word ⟨.global r.val, "signal_pad", 6⟩, .set, 0, .shmem .release⟩
      ] := by
  rcases r with ⟨r, hr⟩; interval_cases r <;> d3_kernel_rfl

/-- Verbatim `openPeBarSlice` lowers on every rank `r : Fin 4` to C8 `quiet()` followed by
`peBar = .rendezvous 1` arrival and wait (`≥ 4`). -/
theorem verbatim_openPeBar_lowers (r : Fin 4) :
    flatEvents (verbatimSliceArgs r 0) 6 openPeBarSlice (verbatimBlock 0) =
      some [
        .wait (.delivered (metaCta r)) .ge 0 (.shmem .acquire),
        .bump ⟨peBar, .add, 1, .shmem .release⟩,
        .wait peBar .ge 4 (.shmem .acquire)
      ] := by
  rcases r with ⟨r, hr⟩; interval_cases r <;> d3_kernel_rfl

/-- Verbatim `gr1Slice` lowers on both CTAs of every rank `r : Fin 4` to C1 `quiet()`,
`gridBar r = .rendezvous (4 * (r + 1))` arrival/wait (`≥ 2`), and plain `membar("gl")`. -/
theorem verbatim_gr1_lowers (r : Fin 4) (pid : Fin 2) :
    flatEvents (verbatimSliceArgs r pid.val) 6 (gr1Slice "grid_barrier_signal") (verbatimBlock pid.val) =
      some [
        .wait (.delivered (.cta ⟨r.val, [pid.val]⟩)) .ge 0 (.shmem .acquire),
        .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩,
        .wait (gridBar r) .ge 2 (.atomic .gpu .acquire),
        .fence .plain
      ] := by
  rcases r with ⟨r, hr⟩; rcases pid with ⟨p, hp⟩
  interval_cases r <;> interval_cases p <;> d3_kernel_rfl

/-- Element-wise 4-byte `int32` byteRange for `metaExchangeSlice` (`splits_elem_size = 4`). -/
def verbatimInt32ByteRange : BlockState → Addr → Option Nat → Nat → Option (List Addr) :=
  fun _ base _ bytes =>
    some ((List.range (bytes / 4)).map fun i => { base with offset := base.offset + i })

/-- Warp-level `LaunchArgs` (`warp_id = 0`, `num_warps = 1`) for lowering `metaExchangeSlice`
(`putmem_signal_nbi_warp`) on rank `r`. -/
def verbatimWarpArgs (r : Fin 4) : LaunchArgs :=
  { verbatimSliceArgs r 0 with
    agent := .group ⟨r.val, [0]⟩ 0
    byteRange := verbatimInt32ByteRange }

/-- Minimal block state for `metaExchangeSlice` (`pid = 0`, `warp_id = 0`). -/
def verbatimWarpBlock : BlockState :=
  (verbatimBlock 0).setReg "warp_id" .int [] (Tile.scalar 0)

/-- Single `putmem_signal_nbi_warp` `.initiate` event produced by `metaExchangeSlice`. -/
def verbatimMetaExchangeEvent (r d : Fin 4) (dstOff : Nat) (srcReg : RegionName) (srcOff : Nat) :
    Event :=
  .initiate ⟨[⟨.global r.val, srcReg, srcOff⟩], [⟨.global d.val, "recv_splits_offsets", dstOff⟩],
    Bool.true, some ⟨.word ⟨.global d.val, "signal_pad", 0⟩, .add, 1, .shmem .release⟩⟩

/-- Verbatim `metaExchangeSlice` lowers on every rank `r : Fin 4` (with `num_expert_per_rank = 1`,
`num_warps = 1`, `warp_id = 0`) to the 8 `putmem_signal_nbi_warp` `.initiate` events targeting
`recv_splits_offsets[r]` and `recv_splits_offsets[4 + r]` on each peer `d : Fin 4`, each
signalling `signal_pad[0]` (`exchange_meta_signal`) with `NVSHMEM_SIGNAL_ADD 1`.

Note: the 3 remaining slices (`hop1PutSlice`, `c11FwdPutSlice`, `c13PullSlice`) read dynamic
transfer counts/offsets via `ld(...)`, so `flatEvents` (which evaluates on a memory-free
`BlockState`) returns `none` without extending the frontend (`#1621`/`#1608`). -/
theorem verbatim_metaExchange_lowers (r : Fin 4) :
    flatEvents (verbatimWarpArgs r) 20
      (metaExchangeSlice "in_splits_offsets" "trans_in_splits_offsets" "recv_splits_offsets"
        "signal_pad" 1 1)
      verbatimWarpBlock =
    some [
      verbatimMetaExchangeEvent r 0 r.val "in_splits_offsets" 0,
      verbatimMetaExchangeEvent r 0 (4 + r.val) "trans_in_splits_offsets" 4,
      verbatimMetaExchangeEvent r 1 r.val "in_splits_offsets" 1,
      verbatimMetaExchangeEvent r 1 (4 + r.val) "trans_in_splits_offsets" 5,
      verbatimMetaExchangeEvent r 2 r.val "in_splits_offsets" 2,
      verbatimMetaExchangeEvent r 2 (4 + r.val) "trans_in_splits_offsets" 6,
      verbatimMetaExchangeEvent r 3 r.val "in_splits_offsets" 3,
      verbatimMetaExchangeEvent r 3 (4 + r.val) "trans_in_splits_offsets" 7
    ] := by
  rcases r with ⟨r, hr⟩; interval_cases r <;> d3_kernel_rfl

/-- Verbatim `hop1PushTailSlice` lowers on every pushing CTA `pushCta r` and target node `tn`
to `membar("gl")`, C2 `quiet()`, `fence()`, and `signal_op ADD 1` on `relayOf r tn`'s
`per_node_data_signal + nodeOf r` word (`signal_pad[1 + nodeOf r]`). -/
theorem verbatim_hop1PushTail_lowers (r : Fin 4) (tn : Fin 2) :
    flatEvents (verbatimSliceArgs r 1) 6 (hop1PushTailSlice "signal_pad" 2)
        (verbatimBlock 1 (relayOf r tn).val) =
      some [
        .fence .plain,
        .wait (.delivered (pushCta r)) .ge 0 (.shmem .acquire),
        .fence (.shmem .release),
        .bump ⟨.word ⟨.global (relayOf r tn).val, "signal_pad", 1 + (nodeOf r).val⟩,
          .add, 1, .shmem .release⟩
      ] := by
  rcases r with ⟨r, hr⟩; rcases tn with ⟨t, ht⟩
  interval_cases r <;> interval_cases t <;> d3_kernel_rfl

/-- Verbatim `c3MetaWaitSlice` lowers on every `metaCta r` to a `.shmem .acquire` `EQ 8` wait
on `signal_pad[0]` (`2 * world_size = 8`). -/
theorem verbatim_c3MetaWait_lowers (r : Fin 4) :
    flatEvents (verbatimSliceArgs r 0) 4 (c3MetaWaitSlice "signal_pad") (verbatimBlock 0) =
      some [
        .wait (.word ⟨.global r.val, "signal_pad", 0⟩) .eq 8 (.shmem .acquire)
      ] := by
  rcases r with ⟨r, hr⟩; interval_cases r <;> d3_kernel_rfl

/-- Verbatim `c4RelayWaitSlice` lowers on every `metaCta r` to the two own-rank `.shmem .acquire`
`GE 1` (`num_pid - 1 = 1`) waits on `signal_pad[1]` and `signal_pad[2]`. -/
theorem verbatim_c4RelayWait_lowers (r : Fin 4) :
    flatEvents (verbatimSliceArgs r 0) 6 (c4RelayWaitSlice "signal_pad" 2) (verbatimBlock 0) =
      some [
        .wait (.word ⟨.global r.val, "signal_pad", 1⟩) .ge 1 (.shmem .acquire),
        .wait (.word ⟨.global r.val, "signal_pad", 2⟩) .ge 1 (.shmem .acquire)
      ] := by
  rcases r with ⟨r, hr⟩; interval_cases r <;> d3_kernel_rfl

/-- Verbatim `c11QuietSignalSlice` lowers on every `metaCta r` to Hop-2 `quiet()` followed by
the two `NVSHMEM_SIGNAL_SET 1` signals to both same-node readers' `fwd_signal + local_rank`
(`signal_pad[5 + localRankOf r]`). Zero `intraBar` events (C15). -/
theorem verbatim_c11QuietSignal_lowers (r : Fin 4) :
    flatEvents (verbatimSliceArgs r 0) 6 (c11QuietSignalSlice "signal_pad" 2) (verbatimBlock 0) =
      some [
        .wait (.delivered (metaCta r)) .ge 0 (.shmem .acquire),
        .bump ⟨.word ⟨.global (rankOf (nodeOf r) 0).val, "signal_pad", 5 + (localRankOf r).val⟩,
          .set, 1, .shmem .release⟩,
        .bump ⟨.word ⟨.global (rankOf (nodeOf r) 1).val, "signal_pad", 5 + (localRankOf r).val⟩,
          .set, 1, .shmem .release⟩
      ] := by
  rcases r with ⟨r, hr⟩; interval_cases r <;> d3_kernel_rfl

/-- Verbatim `gr2Slice` lowers on both CTAs of every rank `r : Fin 4` to C5 `quiet()`,
`gridBar r` arrival/wait (`≥ 2`), and plain `membar("sys")` (W2). -/
theorem verbatim_gr2_lowers (r : Fin 4) (pid : Fin 2) :
    flatEvents (verbatimSliceArgs r pid.val) 6 (gr2Slice "grid_barrier_signal") (verbatimBlock pid.val) =
      some [
        .wait (.delivered (.cta ⟨r.val, [pid.val]⟩)) .ge 0 (.shmem .acquire),
        .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩,
        .wait (gridBar r) .ge 2 (.atomic .gpu .acquire),
        .fence .plain
      ] := by
  rcases r with ⟨r, hr⟩; rcases pid with ⟨p, hp⟩
  interval_cases r <;> interval_cases p <;> d3_kernel_rfl

/-- Verbatim `c12C14WaitsSlice` lowers on BOTH `metaCta r` and `pushCta r` to the two C12
own-rank `fwd_signal` `EQ 1` waits (`signal_pad[5]`, `signal_pad[6]`) followed by the C14
own-rank `exchange_meta_signal` `EQ 8` wait (`signal_pad[0]`). -/
theorem verbatim_c12C14Waits_lowers (r : Fin 4) (pid : Fin 2) :
    flatEvents (verbatimSliceArgs r pid.val) 6 (c12C14WaitsSlice "signal_pad" 2) (verbatimBlock pid.val) =
      some [
        .wait (.word ⟨.global r.val, "signal_pad", 5⟩) .eq 1 (.shmem .acquire),
        .wait (.word ⟨.global r.val, "signal_pad", 6⟩) .eq 1 (.shmem .acquire),
        .wait (.word ⟨.global r.val, "signal_pad", 0⟩) .eq 8 (.shmem .acquire)
      ] := by
  rcases r with ⟨r, hr⟩; rcases pid with ⟨p, hp⟩
  interval_cases r <;> interval_cases p <;> d3_kernel_rfl

/-- Verbatim `closeBarSlice` lowers on `metaCta r` to C7 `quiet()`, GR3 `gridBar r`, and
closing `peBar`, and on `pushCta r` to C7 `quiet()` and GR3 `gridBar r` alone. -/
theorem verbatim_closeBar_lowers (r : Fin 4) :
    flatEvents (verbatimSliceArgs r 0) 8 (closeBarSlice "grid_barrier_signal") (verbatimBlock 0) =
      some [
        .wait (.delivered (metaCta r)) .ge 0 (.shmem .acquire),
        .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩,
        .wait (gridBar r) .ge 2 (.atomic .gpu .acquire),
        .bump ⟨peBar, .add, 1, .shmem .release⟩,
        .wait peBar .ge 4 (.shmem .acquire)
      ] ∧
    flatEvents (verbatimSliceArgs r 1) 8 (closeBarSlice "grid_barrier_signal") (verbatimBlock 1) =
      some [
        .wait (.delivered (pushCta r)) .ge 0 (.shmem .acquire),
        .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩,
        .wait (gridBar r) .ge 2 (.atomic .gpu .acquire)
      ] := by
  rcases r with ⟨r, hr⟩; interval_cases r <;> constructor <;> d3_kernel_rfl

/-! ## 2. Complete C1–C15 / H1–H2 Source-to-Step Map (`all_to_all_vdev_2d_offset_inter_node_fixed.py` → `fwdNoIntraBarLaunch`) -/

/-- Enumeration of every repair block in `all_to_all_vdev_2d_offset_inter_node_fixed.py`
(`REPAIRS` in `check_sources.py`). -/
inductive RepairId where
  | C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 | C9 | C10 | C11 | C12 | C13 | C14 | C15 | H1 | H2
  deriving DecidableEq, Repr

/-- Exact correspondence entry linking each repair block `RepairId` to its repaired source lines,
compiled slice in this module, and exact step indices in `ForwardingNoIntraBar.fwdNoIntraBarLaunch`
(`metaCta`: `Fin 59`, `pushCta`: `Fin 27`). -/
structure RepairStepEntry where
  id : RepairId
  fixedLines : String
  compiledSlice : String
  metaSteps : List Nat
  pushSteps : List Nat

def repairStepMap : List RepairStepEntry := [
  ⟨.C1,  "fixed.py:190-192", "gr1Slice",            [14, 15], [0, 1]⟩,
  ⟨.C2,  "fixed.py:239-249", "hop1PushTailSlice",   [], [4, 5, 6, 9, 10, 11]⟩,
  ⟨.C3,  "fixed.py:254",     "c3MetaWaitSlice",     [24, 25, 26, 27, 28, 29, 30, 31], []⟩,
  ⟨.C4,  "fixed.py:289-290", "c4RelayWaitSlice",    [32, 33], []⟩,
  ⟨.C5,  "fixed.py:312-314", "gr2Slice",            [42, 43], [12, 13]⟩,
  ⟨.C6,  "fixed.py:318-341", "c12C14WaitsSlice (peer poll deleted)", [44, 45], [14, 15]⟩,
  ⟨.C7,  "fixed.py:345-348", "closeBarSlice",       [54, 55, 56, 57, 58], [24, 25, 26]⟩,
  ⟨.C8,  "fixed.py:147-154", "c8ZeroSlice + openPeBarSlice", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13], []⟩,
  ⟨.C9,  "fixed.py:131-140", "hop1PutSlice + c11FwdPutSlice + c12C14WaitsSlice", [34, 35, 38, 39, 44, 45], [2, 3, 7, 8, 14, 15]⟩,
  ⟨.C10, "fixed.py:235-238", "hop1PutSlice",        [], [2, 3, 7, 8]⟩,
  ⟨.C11, "fixed.py:291-311", "c11FwdPutSlice + c11QuietSignalSlice", [34, 35, 36, 37, 38, 39, 40, 41], []⟩,
  ⟨.C12, "fixed.py:318-319", "c12C14WaitsSlice",    [44, 45], [14, 15]⟩,
  ⟨.C13, "fixed.py:322-341", "c13PullSlice",        [54], [24]⟩,
  ⟨.C14, "fixed.py:320",     "c12C14WaitsSlice",    [46, 47, 48, 49, 50, 51, 52, 53], [16, 17, 18, 19, 20, 21, 22, 23]⟩,
  ⟨.C15, "fixed.py:311-314", "c11QuietSignalSlice + gr2Slice (zero intraBar)", [], []⟩,
  ⟨.H1,  "fixed.py:398,407,476", "D3HostLaunch.splitMetaBound", [], []⟩,
  ⟨.H2,  "fixed.py:418-421,491", "D3HostLaunch.dataMetaBound",  [], []⟩
]

#guard repairStepMap.length == 17
#guard (repairStepMap.filter fun e => e.id == .C15).all fun e => e.metaSteps.isEmpty && e.pushSteps.isEmpty

/-! ## 3. Per-Step Compiled `triton_dist` Slice Primitives for `repairedSliceLaunch` (`agentProgramLocal`)

Each primitive below is a genuine compiled `triton_dist` `Body` (`with_triton_signature ... in triton { ... }`)
whose `Cursor` is `Cursor.ReadFree` and `Cursor.ValidWork`, so `agentProgramLocal` produces
both an unconditional `FootprintSound` segment (`reads = ∅`, `writes = ∅`) and a memory-independent
(`NextLocal`) event emission matching `ForwardingNoIntraBar.fwdNoIntraBarLaunch` step for step. -/

def stepSigSig : CallSignature where
  pointers := [("sig", .i64)]
  constexpr := ["off", "dst"]

def stepWaitSig : CallSignature where
  pointers := [("sig", .i64)]
  constexpr := ["off"]

def stepPutSig : CallSignature where
  pointers := [("dst_buf", .bf16), ("src_buf", .bf16)]
  constexpr := ["dst_off", "src_off", "nbytes", "pe"]

def stepPutSigSig : CallSignature where
  pointers := [("dst_buf", .bf16), ("src_buf", .bf16), ("sig", .i64)]
  constexpr := ["dst_off", "src_off", "nbytes", "sig_off", "pe"]

/-- Compiled C8 `signal_op SET 0` step (`fixed.py:148, 150`). -/
def stepSignalSet0Body (sig : RegionName) (off dst : Nat) : Body :=
  with_triton_signature stepSigSig in triton {
    libshmem_device.signal_op(sig + off, 0, libshmem_device.NVSHMEM_SIGNAL_SET, dst)
  }

/-- Compiled C2/C11 `signal_op ADD 1` step (`fixed.py:244, 306`). -/
def stepSignalAdd1Body (sig : RegionName) (off dst : Nat) : Body :=
  with_triton_signature stepSigSig in triton {
    libshmem_device.signal_op(sig + off, 1, libshmem_device.NVSHMEM_SIGNAL_ADD, dst)
  }

/-- Compiled C3/C4/C12/C14 `signal_wait_until(..., NVSHMEM_CMP_GE, 1)` step. -/
def stepSignalWaitGe1Body (sig : RegionName) (off : Nat) : Body :=
  with_triton_signature stepWaitSig in triton {
    libshmem_device.signal_wait_until(sig + off, libshmem_device.NVSHMEM_CMP_GE, 1)
  }

/-- Compiled `barrier_all_block()` body (opening & closing PE barrier, `fixed.py:154, 348`). -/
def stepPeBarBody : Body :=
  with_triton_signature emptySliceSig in triton {
    libshmem_device.barrier_all_block()
  }

/-- Compiled `barrier_on_this_grid(grid_barrier_signal, True)` body (GR1/GR2/GR3, `fixed.py:191, 313, 346`). -/
def stepGridBarBody (grid_barrier_signal : RegionName) : Body :=
  with_triton_signature gridBarSliceSig in triton {
    barrier_on_this_grid(grid_barrier_signal, True)
  }

/-- Compiled `quiet()` body (C2/C11/C7, `fixed.py:240, 302, 345`). -/
def stepQuietBody : Body :=
  with_triton_signature emptySliceSig in triton {
    libshmem_device.quiet()
  }

/-- Compiled `fence()` body (Hop-1 push tail, `fixed.py:242`). -/
def stepFenceBody : Body :=
  with_triton_signature emptySliceSig in triton {
    libshmem_device.fence()
  }

/-- Compiled `membar(scope="gl")` no-op body (emits `.fence .plain`; used by the dropped-wait
negative control `repairedSliceDropRelayLaunch`). -/
def stepPlainMembarBody : Body :=
  with_triton_signature emptySliceSig in triton {
    membar(scope="gl")
  }

/-- Compiled `putmem_nbi_block` body (Hop-1 `dataPut`, Hop-2 `fwdPut`). -/
def stepPutNbiBody (dst_buf src_buf : RegionName) (dst_off src_off nbytes pe : Nat) : Body :=
  with_triton_signature stepPutSig in triton {
    libshmem_device.putmem_nbi_block(dst_buf + dst_off, src_buf + src_off, nbytes, pe)
  }

/-- Compiled `putmem_signal_nbi_block` body (CTA-level metadata `splitPut`/`offsetPut`). -/
def stepPutSignalNbiBody (dst_buf src_buf sig : RegionName)
    (dst_off src_off nbytes sig_off pe : Nat) : Body :=
  with_triton_signature stepPutSigSig in triton {
    libshmem_device.putmem_signal_nbi_block(
      dst_buf + dst_off, src_buf + src_off, nbytes,
      sig + sig_off, 1, libshmem_device.NVSHMEM_SIGNAL_ADD, pe)
  }

/-! ### `Cursor.ValidWork` & `peBarWaitCursor` / `gridBarWaitCursor` resume proofs -/

theorem stepSignalSet0_validWork (a : Agent) (sig : RegionName) (off dst : Nat) :
    (stepSignalSet0Body sig off dst).start.ValidWork a := Body.start_validWork a rfl
theorem stepSignalAdd1_validWork (a : Agent) (sig : RegionName) (off dst : Nat) :
    (stepSignalAdd1Body sig off dst).start.ValidWork a := Body.start_validWork a rfl
theorem stepSignalWaitGe1_validWork (a : Agent) (sig : RegionName) (off : Nat) :
    (stepSignalWaitGe1Body sig off).start.ValidWork a := Body.start_validWork a rfl
theorem stepPeBar_validWork (a : Agent) : stepPeBarBody.start.ValidWork a :=
  Body.start_validWork a rfl
theorem stepGridBar_validWork (a : Agent) (gb : RegionName) :
    (stepGridBarBody gb).start.ValidWork a := Body.start_validWork a rfl
theorem stepQuiet_validWork (a : Agent) : stepQuietBody.start.ValidWork a :=
  Body.start_validWork a rfl
theorem stepFence_validWork (a : Agent) : stepFenceBody.start.ValidWork a :=
  Body.start_validWork a rfl
theorem stepPlainMembar_validWork (a : Agent) : stepPlainMembarBody.start.ValidWork a :=
  Body.start_validWork a rfl
theorem stepPutNbi_validWork (a : Agent) (dst_buf src_buf : RegionName) (dst_off src_off nbytes pe : Nat) :
    (stepPutNbiBody dst_buf src_buf dst_off src_off nbytes pe).start.ValidWork a :=
  Body.start_validWork a rfl
theorem stepPutSignalNbi_validWork (a : Agent) (dst_buf src_buf sig : RegionName)
    (dst_off src_off nbytes sig_off pe : Nat) :
    (stepPutSignalNbiBody dst_buf src_buf sig dst_off src_off nbytes sig_off pe).start.ValidWork a :=
  Body.start_validWork a rfl

/-! ### Exact `Cursor` + `LaunchArgs` for every step of `metaCta r` (59 steps) and `pushCta r` (27 steps) -/

/-- Exact byte-range resolver for `repairedSliceLaunch` (memory-independent: ignores `BlockState`
so `ByteRangeRespects ∅` holds unconditionally!). Maps `(base, _, nbytes)` to the contiguous
list of `nbytes` cells starting at `base`. -/
def d3ByteRange (_ : BlockState) (base : Addr) (_ : Option Nat) (bytes : Nat) : Option (List Addr) :=
  some ((List.range bytes).map fun k => { base with offset := base.offset + k })

/-- `LaunchArgs` for `repairedSliceLaunch` on CTA `a` (`metaCta r` or `pushCta r`), matching
`ForwardingNoIntraBar.fwdNoIntraBarLaunch`'s exact symmetric regions, `peBar = .rendezvous 1`,
`gridBar r = .rendezvous (4 * (r + 1))`, and NVSHMEM signal regions. -/
def d3SliceArgs (r : Fin 4) (pid : Nat) : LaunchArgs where
  agent := .cta ⟨r.val, [pid]⟩
  numRanks := 4
  symmetric := isSymm
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.true
  byteRange := d3ByteRange
  collectiveReady := fun _ => Bool.true
  teamKey := 0
  cooperativeGrid := some (2 * r.val + 2, 2)
  signalRegion := fun addr =>
    if addr.region == "meta_signal" || addr.region == "relay_signal" || addr.region == "fwd_signal" then
      some (.nvshmem Bool.true)
    else if addr.region == "grid_barrier_signal" then some .int64
    else none

theorem d3SliceArgs_byteRange (r : Fin 4) (pid : Nat) (Q : Set BlockCell) :
    (d3SliceArgs r pid).ByteRangeRespects Q := by
  intro _ _ _ _ _ _; rfl

/-- Wait-phase cursor obtained by resuming after the `.bump` cut of `stepPeBarBody` at `teamPhase = ph`. -/
def peBarWaitCursor (ph : Nat) : Cursor :=
  { work := [.emit ⟨.mk (.wait peBar .ge ((ph + 1) * 4) (.shmem .acquire)) none, [], none⟩, .code []],
    teamPhase := ph + 1 }

/-- Wait-phase cursor obtained by resuming after the `.bump` cut of `stepGridBarBody` at `gridPhase = ph`. -/
def gridBarWaitCursor (r : Fin 4) (ph : Nat) : Cursor :=
  { work := [.emit ⟨.mk (.wait (gridBar r) .ge ((ph + 1) * 2) (.atomic .gpu .acquire)) none, [], none⟩, .code []],
    gridPhase := ph + 1 }

theorem peBarWaitCursor_from_resume (r : Fin 4) (ph : Nat) (st : BlockState) :
    ((( { stepPeBarBody.start with teamPhase := ph } ).prepare (d3SliceArgs r 0) st).bind (·.next)).map
      (fun (p : SiteGroup × Cursor) => p.2.resume p.1 []) = some (peBarWaitCursor ph) := by
  rcases r with ⟨r, hr⟩; interval_cases r <;> d3_kernel_rfl

theorem gridBarWaitCursor_from_resume (r : Fin 4) (pid : Fin 2) (ph : Nat) (st : BlockState) :
    ((( { (stepGridBarBody "grid_barrier_signal").start with gridPhase := ph } ).prepare
      (d3SliceArgs r pid.val) st).bind (·.next)).map
      (fun (p : SiteGroup × Cursor) => p.2.resume p.1 []) = some (gridBarWaitCursor r ph) := by
  rcases r with ⟨r, hr⟩; rcases pid with ⟨p, hp⟩
  interval_cases r <;> interval_cases p <;> d3_kernel_rfl

theorem peBarWaitCursor_validWork (a : Agent) (ph : Nat) : (peBarWaitCursor ph).ValidWork a := by
  intro w hw
  simp only [peBarWaitCursor, List.mem_cons, List.not_mem_nil, or_false] at hw
  rcases hw with rfl | rfl
  · exact ⟨Or.inl rfl, trivial, fun _ h => nomatch h⟩
  · rfl

theorem gridBarWaitCursor_validWork (a : Agent) (r : Fin 4) (ph : Nat) :
    (gridBarWaitCursor r ph).ValidWork a := by
  intro w hw
  simp only [gridBarWaitCursor, List.mem_cons, List.not_mem_nil, or_false] at hw
  rcases hw with rfl | rfl
  · exact ⟨Or.inl rfl, trivial, fun _ h => nomatch h⟩
  · rfl

/-- Compiled `triton_dist` `Cursor` for step `s : Fin 59` of `metaCta r` in launch `l`
(`dropRelay = false` is the repaired launch; `dropRelay = true` drops the C4 relay-signal waits
at steps 32 and 33, replacing them with `stepPlainMembarBody`). -/
def metaStepCursor (dropRelay : Bool) (p : Params) (r : Fin 4) (l : Nat) (s : Fin 59) : Cursor :=
  match metaNoIntraStepKind s with
  | .c8Zero idx =>
    let q := sigCellOf r idx
    (stepSignalSet0Body q.region q.offset r.val).start
  | .peOpenBump => { stepPeBarBody.start with teamPhase := 2 * l }
  | .peOpenWait => peBarWaitCursor (2 * l)
  | .buildMetaGr1Bump => { (stepGridBarBody "grid_barrier_signal").start with gridPhase := 3 * l }
  | .gr1Wait => gridBarWaitCursor r (3 * l)
  | .metaPut d k =>
    if k = 0 then
      (stepPutSignalNbiBody "recv_splits" "in_splits" "meta_signal"
        (l * 4 + r.val) d.val 1 (r.val * 2) d.val).start
    else
      (stepPutSignalNbiBody "recv_offsets" "per_node_offsets" "meta_signal"
        (l * 4 + r.val) d.val 1 (r.val * 2 + 1) d.val).start
  | .metaWait src k =>
    (stepSignalWaitGe1Body "meta_signal" (src.val * 2 + k.val)).start
  | .computeOutRelayWait0 =>
    if dropRelay then stepPlainMembarBody.start
    else (stepSignalWaitGe1Body "relay_signal" 0).start
  | .relayWait1 =>
    if dropRelay then stepPlainMembarBody.start
    else (stepSignalWaitGe1Body "relay_signal" 1).start
  | .fwdPut sn dLr =>
    let s0 := rankOf sn (localRankOf r)
    let d := rankOf (nodeOf r) dLr
    let srcOff := ((l * 2 + sn.val) * p.maxNumToken + p.perNodeOffset s0 d) * p.H
    let dstOff := ((l * 4 + s0.val) * p.maxNumToken) * p.H
    (stepPutNbiBody "fwd_buffer" "transfer_buffer" dstOff srcOff (p.count s0 d * p.H) d.val).start
  | .fwdQuiet dLr =>
    { stepQuietBody.start with deliveredCount := 4 * l + (if dLr = 0 then 2 else 4) }
  | .fwdSig dLr =>
    let d := rankOf (nodeOf r) dLr
    (stepSignalAdd1Body "fwd_signal" (localRankOf r).val d.val).start
  | .intraBarBump => stepPlainMembarBody.start -- unreachable in Fin 59
  | .intraBarWait => stepPlainMembarBody.start -- unreachable in Fin 59
  | .gr2Bump => { (stepGridBarBody "grid_barrier_signal").start with gridPhase := 3 * l + 1 }
  | .gr2Wait => gridBarWaitCursor r (3 * l + 1)
  | .fwdWait srcLr => (stepSignalWaitGe1Body "fwd_signal" srcLr.val).start
  | .c14MetaWait src k => (stepSignalWaitGe1Body "meta_signal" (src.val * 2 + k.val)).start
  | .localCopy0C7Quiet => { stepQuietBody.start with deliveredCount := 4 * l + 4 }
  | .gr3Bump => { (stepGridBarBody "grid_barrier_signal").start with gridPhase := 3 * l + 2 }
  | .gr3Wait => gridBarWaitCursor r (3 * l + 2)
  | .peCloseBump => { stepPeBarBody.start with teamPhase := 2 * l + 1 }
  | .peCloseWait => peBarWaitCursor (2 * l + 1)

/-- Compiled `triton_dist` `Cursor` for step `s : Fin 27` of `pushCta r` in launch `l`. -/
def pushStepCursor (p : Params) (r : Fin 4) (l : Nat) (s : Fin 27) : Cursor :=
  match pushStepKind s with
  | .gr1Bump => { (stepGridBarBody "grid_barrier_signal").start with gridPhase := 3 * l }
  | .gr1Wait => gridBarWaitCursor r (3 * l)
  | .dataPut tn dLr =>
    let d := rankOf tn dLr
    let rl := relayOf r tn
    let srcOff := p.sendOffset r d * p.H
    let dstOff := ((l * 2 + (nodeOf r).val) * p.maxNumToken + p.perNodeOffset r d) * p.H
    (stepPutNbiBody "transfer_buffer" "input" dstOff srcOff (p.count r d * p.H) rl.val).start
  | .fence _ => stepFenceBody.start
  | .hop1Quiet tn =>
    { stepQuietBody.start with deliveredCount := 4 * l + (if tn = 0 then 2 else 4) }
  | .relaySig tn =>
    (stepSignalAdd1Body "relay_signal" (nodeOf r).val (relayOf r tn).val).start
  | .gr2Bump => { (stepGridBarBody "grid_barrier_signal").start with gridPhase := 3 * l + 1 }
  | .gr2Wait => gridBarWaitCursor r (3 * l + 1)
  | .fwdWait srcLr => (stepSignalWaitGe1Body "fwd_signal" srcLr.val).start
  | .c14MetaWait src k => (stepSignalWaitGe1Body "meta_signal" (src.val * 2 + k.val)).start
  | .localCopy1C7Quiet => { stepQuietBody.start with deliveredCount := 4 * l + 4 }
  | .gr3Bump => { (stepGridBarBody "grid_barrier_signal").start with gridPhase := 3 * l + 2 }
  | .gr3Wait => gridBarWaitCursor r (3 * l + 2)

theorem metaStepCursor_validWork (dropRelay : Bool) (p : Params) (r : Fin 4) (l : Nat) (s : Fin 59) :
    (metaStepCursor dropRelay p r l s).ValidWork (metaCta r) := by
  unfold metaStepCursor
  cases metaNoIntraStepKind s with
  | c8Zero idx => exact stepSignalSet0_validWork _ _ _ _
  | peOpenBump => exact stepPeBar_validWork _
  | peOpenWait => exact peBarWaitCursor_validWork _ _
  | buildMetaGr1Bump => exact stepGridBar_validWork _ _
  | gr1Wait => exact gridBarWaitCursor_validWork _ _ _
  | metaPut d k =>
    dsimp only; split_ifs
    · exact stepPutSignalNbi_validWork _ _ _ _ _ _ _ _ _
    · exact stepPutSignalNbi_validWork _ _ _ _ _ _ _ _ _
  | metaWait src k => exact stepSignalWaitGe1_validWork _ _ _
  | computeOutRelayWait0 =>
    dsimp only; split_ifs
    · exact stepPlainMembar_validWork _
    · exact stepSignalWaitGe1_validWork _ _ _
  | relayWait1 =>
    dsimp only; split_ifs
    · exact stepPlainMembar_validWork _
    · exact stepSignalWaitGe1_validWork _ _ _
  | fwdPut sn dLr => exact stepPutNbi_validWork _ _ _ _ _ _ _
  | fwdQuiet dLr => exact stepQuiet_validWork _
  | fwdSig dLr => exact stepSignalAdd1_validWork _ _ _ _
  | intraBarBump => exact stepPlainMembar_validWork _
  | intraBarWait => exact stepPlainMembar_validWork _
  | gr2Bump => exact stepGridBar_validWork _ _
  | gr2Wait => exact gridBarWaitCursor_validWork _ _ _
  | fwdWait srcLr => exact stepSignalWaitGe1_validWork _ _ _
  | c14MetaWait src k => exact stepSignalWaitGe1_validWork _ _ _
  | localCopy0C7Quiet => exact stepQuiet_validWork _
  | gr3Bump => exact stepGridBar_validWork _ _
  | gr3Wait => exact gridBarWaitCursor_validWork _ _ _
  | peCloseBump => exact stepPeBar_validWork _
  | peCloseWait => exact peBarWaitCursor_validWork _ _

theorem pushStepCursor_validWork (p : Params) (r : Fin 4) (l : Nat) (s : Fin 27) :
    (pushStepCursor p r l s).ValidWork (pushCta r) := by
  unfold pushStepCursor
  cases pushStepKind s with
  | gr1Bump => exact stepGridBar_validWork _ _
  | gr1Wait => exact gridBarWaitCursor_validWork _ _ _
  | dataPut tn dLr => exact stepPutNbi_validWork _ _ _ _ _ _ _
  | fence _ => exact stepFence_validWork _
  | hop1Quiet tn => exact stepQuiet_validWork _
  | relaySig tn => exact stepSignalAdd1_validWork _ _ _ _
  | gr2Bump => exact stepGridBar_validWork _ _
  | gr2Wait => exact gridBarWaitCursor_validWork _ _ _
  | fwdWait srcLr => exact stepSignalWaitGe1_validWork _ _ _
  | c14MetaWait src k => exact stepSignalWaitGe1_validWork _ _ _
  | localCopy1C7Quiet => exact stepQuiet_validWork _
  | gr3Bump => exact stepGridBar_validWork _ _
  | gr3Wait => exact gridBarWaitCursor_validWork _ _ _

/-! ### Exact `agentProgramLocal` Emission Correspondence (`metaStepCursor` / `pushStepCursor` ↔ `ForwardingNoIntraBar`) -/

/-- Extract the emitted `(head, tail)` group of a `Next` transition (ignoring continuation). -/
def headEmitOf {P : Type} : Next P → Option (Emission × List Emission)
  | .finish => none
  | .emitGroup h t _ => some (h, t)

theorem eq_emitGroup_of_headEmitOf {P : Type} {n : Next P} {h : Emission}
    (heq : headEmitOf n = some (h, [])) : ∃ k, n = .emitGroup h [] k := by
  cases n with
  | finish => simp [headEmitOf] at heq
  | emitGroup h' t' k =>
    simp only [headEmitOf, Option.some.injEq, Prod.mk.injEq] at heq
    obtain ⟨rfl, rfl⟩ := heq
    exact ⟨k, rfl⟩

private theorem evalOp_ptrBase_add {dt : TileDType} (reg : Region dt) (off : Nat) (st : BlockState) :
    evalOp (.ptrAdd .nil (.ptrBase reg) (.constNat off)) st =
      some (Tile.scalar (Region.cast reg, off)) := by
  simp only [evalOp, Bind.bind, Option.bind, Tile.ptrAdd, Tile.scalar, Broadcast.leftIndex,
    Broadcast.rightIndex, Nat.zero_add]

private theorem evalOp_constNat' (n : Nat) (st : BlockState) :
    evalOp (.constNat n) st = some (Tile.scalar n) := by
  simp only [evalOp]

private theorem mapM_symmAt_range (reg : RegionName) (baseOff n : Nat) (r dst : Fin 4)
    (hsym : isSymm reg = Bool.true) :
    ((List.range n).map fun k => (⟨.global r.val, reg, baseOff + k⟩ : Addr)).mapM
      (fun addr => symmAt isSymm addr dst.val) =
      some ((List.range n).map fun k => (⟨.global dst.val, reg, baseOff + k⟩ : Addr)) := by
  have aux : ∀ ks : List Nat,
      (ks.map fun k => (⟨.global r.val, reg, baseOff + k⟩ : Addr)).mapM
        (fun addr => symmAt isSymm addr dst.val) =
        some (ks.map fun k => (⟨.global dst.val, reg, baseOff + k⟩ : Addr)) := by
    intro ks
    induction ks with
    | nil => rfl
    | cons k rest ih =>
      rw [List.map_cons, List.mapM_cons, ih]
      simp [symmAt, hsym]
  exact aux (List.range n)

private theorem all_local_range (r : Fin 4) (pid : Nat) (reg : RegionName) (baseOff n : Nat) :
    ((List.range n).map fun k => (⟨.global r.val, reg, baseOff + k⟩ : Addr)).all
      (Shmem.localCell (.cta ⟨r.val, [pid]⟩)) = Bool.true := by
  have aux : ∀ ks : List Nat,
      (ks.map fun k => (⟨.global r.val, reg, baseOff + k⟩ : Addr)).all
        (Shmem.localCell (.cta ⟨r.val, [pid]⟩)) = Bool.true := by
    intro ks
    induction ks with
    | nil => rfl
    | cons k rest ih => simp [List.all_cons, Shmem.localCell, Agent.rankOf, ih]
  exact aux (List.range n)

private theorem visitWork_code_site (args : LaunchArgs) (code : List Stmt) (site : CallSite)
    (p : Prefix) (pc : Cursor) (p' : Prefix) (next : Cursor) (evt : SiteGroup) (more : List Work)
    (hrun : Prefix.run p code = some p')
    (hsite : lowerSite args pc p'.state site = some (next, .emit evt :: more)) :
    visitWork args [.code [.code code, .site site]] p pc =
      some ⟨p', some (evt, { next with work := more ++ [.code []] })⟩ := by
  rw [visitWork.eq_def]; dsimp only
  rw [visitNodes.eq_def]; dsimp only
  rw [visitNode.eq_def]; dsimp only
  rw [hrun]; dsimp only [Bind.bind, Option.bind, Pure.pure]
  rw [visitNodes.eq_def]; dsimp only
  rw [visitNode.eq_def]; dsimp only
  rw [hsite]; dsimp only [Bind.bind, Option.bind, Pure.pure]
  rw [visitSite]; simp only [List.append_nil]

private theorem scalarAddress_of_ptr {st : BlockState} {site : CallSite} {r : Fin 4} {pid : Nat}
    {src : Lean.Syntax} {reg : RegionName} {off : Nat}
    (hplain : ViewName.address (.cta ⟨r.val, [pid]⟩) reg off = ⟨.global r.val, reg, off⟩)
    (hshape : ((CallSite.operandType site src).map (·.shape.isEmpty)) = some Bool.true)
    (hval : operandValue st site src 0 = some (MemCell.of .ptr (reg, off))) :
    scalarAddress st site (d3SliceArgs r pid) src = some ⟨.global r.val, reg, off⟩ := by
  unfold scalarAddress operandAddress
  cases ht : CallSite.operandType site src with
  | none => simp [ht] at hshape
  | some rr =>
    simp only [ht, Option.map_some, Option.some.injEq] at hshape
    have hacc : AccessibleAt isSymm (.cta ⟨r.val, [pid]⟩) ⟨.global r.val, reg, off⟩ :=
      ⟨trivial, Or.inl rfl⟩
    simp only [Bind.bind, Option.bind, Pure.pure, guard, hshape, ↓reduceIte, hval,
      pointerAddr, MemCell.of, MemCell.readAs, d3SliceArgs, ↓reduceDIte, cast_eq, hplain, hacc]

private theorem bytesAt_of_ptr {st : BlockState} {site : CallSite} {r : Fin 4} {pid : Nat}
    {src : Lean.Syntax} {reg : RegionName} {off nbytes : Nat}
    (hplain : ViewName.address (.cta ⟨r.val, [pid]⟩) reg off = ⟨.global r.val, reg, off⟩)
    (hkind : src.isOfKind `VeriTile.Dist.Frontend.TritonDist.shmemByteView = Bool.false)
    (hshape : ((CallSite.operandType site src).map (·.shape.isEmpty)) = some Bool.true)
    (hval : operandValue st site src 0 = some (MemCell.of .ptr (reg, off))) :
    bytesAt st site (d3SliceArgs r pid) src nbytes =
      some ((List.range nbytes).map fun i => ⟨.global r.val, reg, off + i⟩) := by
  unfold bytesAt
  rw [show src.isOfKind _ = Bool.false from hkind]
  simp only [Bool.false_eq_true, ↓reduceIte, Bind.bind, Option.bind]
  rw [scalarAddress_of_ptr hplain hshape hval]
  rfl

private theorem lowerCopy_put_nbi (ctx : Shmem.Context) (r pe : Fin 4) (pid : Nat)
    (dst_buf src_buf : RegionName) (dst_off src_off nbytes : Nat)
    (dstStx srcStx bytesStx peStx : Lean.Syntax)
    (hiss : ctx.issuer = .cta ⟨r.val, [pid]⟩)
    (hpeC : ctx.peCount = 4)
    (hsymF : ctx.symmetric = isSymm)
    (hready : ctx.collectiveReady (.copy (.put Bool.true) dstStx srcStx bytesStx peStx) = Bool.true)
    (hpe : ctx.evalNat peStx = some pe.val)
    (hbytes : ctx.evalNat bytesStx = some nbytes)
    (hdst : ctx.evalByteRange dstStx nbytes =
      some ((List.range nbytes).map fun i => ⟨.global r.val, dst_buf, dst_off + i⟩))
    (hsrc : ctx.evalByteRange srcStx nbytes =
      some ((List.range nbytes).map fun i => ⟨.global r.val, src_buf, src_off + i⟩))
    (hsym : isSymm dst_buf = Bool.true) :
    Shmem.Call.lower ctx (.copy (.put Bool.true) dstStx srcStx bytesStx peStx) =
      some (.transfer ⟨.cta ⟨r.val, [pid]⟩,
        ⟨(List.range nbytes).map fun i => ⟨.global r.val, src_buf, src_off + i⟩,
         (List.range nbytes).map fun i => ⟨.global pe.val, dst_buf, dst_off + i⟩,
         Bool.true, some (Shmem.delivered (.cta ⟨r.val, [pid]⟩))⟩, Bool.false⟩) := by
  simp only [Shmem.Call.lower, Shmem.lowerCopy, hiss, hpeC, hsymF, Shmem.isBlock, hready,
    hpe, hbytes, hdst, hsrc, pe.isLt, List.length_map, List.length_range,
    all_local_range, mapM_symmAt_range _ _ _ _ _ hsym,
    guard, ↓reduceIte, Bool.false_eq_true, Bind.bind, Option.bind, Pure.pure, Option.map,
    Bool.and_true]

private theorem lowerCopy_put_sig_nbi (ctx : Shmem.Context) (r pe : Fin 4)
    (dst_buf src_buf : RegionName) (dst_off src_off sig_off : Nat)
    (dstStx srcStx bytesStx sigStx valStx peStx : Lean.Syntax)
    (hiss : ctx.issuer = .cta ⟨r.val, [0]⟩)
    (hpeC : ctx.peCount = 4)
    (hsymF : ctx.symmetric = isSymm)
    (hready : ctx.collectiveReady
      (.copy (.signalBlock Bool.true sigStx valStx .add) dstStx srcStx bytesStx peStx) = Bool.true)
    (hpe : ctx.evalNat peStx = some pe.val)
    (hbytes : ctx.evalNat bytesStx = some 1)
    (hdst : ctx.evalByteRange dstStx 1 = some [⟨.global r.val, dst_buf, dst_off⟩])
    (hsrc : ctx.evalByteRange srcStx 1 = some [⟨.global r.val, src_buf, src_off⟩])
    (hsig : ctx.evalSignalWord sigStx = some ⟨.global r.val, "meta_signal", sig_off⟩)
    (hsigReg : ctx.signalRegion ⟨.global pe.val, "meta_signal", sig_off⟩ = some (.nvshmem Bool.true))
    (hval : (ctx.evalSignalValue.getD ctx.evalNat) valStx = some 1)
    (hsym : isSymm dst_buf = Bool.true) :
    Shmem.Call.lower ctx (.copy (.signalBlock Bool.true sigStx valStx .add) dstStx srcStx bytesStx peStx) =
      some (.transfer ⟨.cta ⟨r.val, [0]⟩,
        ⟨[⟨.global r.val, src_buf, src_off⟩],
         [⟨.global pe.val, dst_buf, dst_off⟩],
         Bool.true, some ⟨.word ⟨.global pe.val, "meta_signal", sig_off⟩, .add, 1, .shmem .release⟩⟩,
        Bool.false⟩) := by
  have hm : isSymm "meta_signal" = Bool.true := rfl
  simp only [Shmem.Call.lower, Shmem.lowerCopy, Shmem.remoteWord, hiss, hpeC, hsymF, Shmem.isBlock,
    hready, hpe, hbytes, hdst, hsrc, hsig, hsigReg, hval, pe.isLt, Shmem.localCell, Agent.rankOf,
    symmAt, hsym, hm,
    List.length, List.all, List.mapM, List.mapM.loop, List.reverse, List.reverseAux,
    guard, ↓reduceIte, Bool.false_eq_true, Bind.bind, Option.bind, Pure.pure, Option.map,
    Bool.and_true, beq_self_eq_true]

private def stepPutNbiCode (dst_buf src_buf : RegionName) (dst_off src_off nbytes pe : Nat) :
    List Stmt :=
  [.assign .ptr [] "__triton_dist_site0_arg0" (.ptrAdd .nil (.ptrBase dst_buf) (.constNat dst_off)),
   .assign .ptr [] "__triton_dist_site0_arg1" (.ptrAdd .nil (.ptrBase src_buf) (.constNat src_off)),
   .assign .nat [] "__triton_dist_site0_arg2" (.constNat nbytes),
   .assign .nat [] "__triton_dist_site0_arg3" (.constNat pe)]

private def stepPutSignalNbiCode (dst_buf src_buf sig : RegionName)
    (dst_off src_off nbytes sig_off pe : Nat) : List Stmt :=
  [.assign .ptr [] "__triton_dist_site0_arg0" (.ptrAdd .nil (.ptrBase dst_buf) (.constNat dst_off)),
   .assign .ptr [] "__triton_dist_site0_arg1" (.ptrAdd .nil (.ptrBase src_buf) (.constNat src_off)),
   .assign .nat [] "__triton_dist_site0_arg2" (.constNat nbytes),
   .assign .ptr [] "__triton_dist_site0_arg3" (.ptrAdd .nil (.ptrBase sig) (.constNat sig_off)),
   .assign .nat [] "__triton_dist_site0_arg4" (.constNat 1),
   .assign .nat [] "__triton_dist_site0_arg5" (.constNat pe)]

private theorem stepPutNbi_prepare (r : Fin 4) (pid : Nat) (dst_buf src_buf : RegionName)
    (dst_off src_off nbytes : Nat) (pe : Fin 4)
    (hsym : isSymm dst_buf = Bool.true)
    (hplain_dst : ViewName.address (.cta ⟨r.val, [pid]⟩) dst_buf dst_off = ⟨.global r.val, dst_buf, dst_off⟩)
    (hplain_src : ViewName.address (.cta ⟨r.val, [pid]⟩) src_buf src_off = ⟨.global r.val, src_buf, src_off⟩)
    (σ : DistState) :
    ∃ p' rest,
      prepareLocal (d3SliceArgs r pid)
        (stepPutNbiBody dst_buf src_buf dst_off src_off nbytes pe.val).start σ =
      some ⟨p', some ({ head := .mk (.initiate
        ⟨(List.range nbytes).map fun i => ⟨.global r.val, src_buf, src_off + i⟩,
         (List.range nbytes).map fun i => ⟨.global pe.val, dst_buf, dst_off + i⟩,
         Bool.true,
         some ⟨.delivered (.cta ⟨r.val, [pid]⟩), .add, 1, .shmem .release⟩⟩) none }, rest)⟩ ∧
      p'.code = stepPutNbiCode dst_buf src_buf dst_off src_off nbytes pe.val := by
  unfold prepareLocal d3SliceArgs
  dsimp only [Body.start, Body.wholeSimt, stepPutNbiBody, cutNodes, cutNode, noAtomicStmts, noAtomicStmt,
    Cursor.prepare, Cursor.enter, Agent.cta?, Agent.rankOf, Option.isSome]
  simp only [r.isLt, decide_true, Bool.not_false, Bool.true_or, Bool.and_true, guard, ↓reduceIte,
    Bind.bind, Option.bind, Pure.pure, List.append_nil, List.nil_append, List.cons_append]
  rw [visitWork_code_site (hrun := by
        simp only [Prefix.run, noAtomicStmts, noAtomicStmt, guard, ↓reduceIte, Bind.bind,
          Option.bind, Pure.pure, stepPrefixCode, stepPrefixStmt, evalOp_ptrBase_add,
          evalOp_constNat', List.nil_append, Bool.and_true]
        rfl)
      (hsite := by
        dsimp only [lowerSite, lowerShmem]
        rw [lowerCopy_put_nbi (r := r) (pe := pe) (pid := pid)
          (dst_buf := dst_buf) (src_buf := src_buf)
          (dst_off := dst_off) (src_off := src_off) (nbytes := nbytes)]
        · rfl
        · rfl
        · rfl
        · rfl
        · rfl
        · d3_kernel_rfl
        · d3_kernel_rfl
        · dsimp only
          apply bytesAt_of_ptr hplain_dst
          · rfl
          · rfl
          · d3_kernel_rfl
        · dsimp only
          apply bytesAt_of_ptr hplain_src
          · rfl
          · rfl
          · d3_kernel_rfl
        · exact hsym)]
  exact ⟨_, _, rfl, rfl⟩

private theorem stepPutSignalNbi_prepare (r : Fin 4) (dst_buf src_buf : RegionName)
    (dst_off src_off sig_off : Nat) (pe : Fin 4)
    (hsym : isSymm dst_buf = Bool.true)
    (hplain_dst : ViewName.address (.cta ⟨r.val, [0]⟩) dst_buf dst_off = ⟨.global r.val, dst_buf, dst_off⟩)
    (hplain_src : ViewName.address (.cta ⟨r.val, [0]⟩) src_buf src_off = ⟨.global r.val, src_buf, src_off⟩)
    (hdst_ne : dst_buf ≠ "meta_signal") (hsrc_ne : src_buf ≠ "meta_signal") (σ : DistState) :
    ∃ p' rest,
      prepareLocal (d3SliceArgs r 0)
        (stepPutSignalNbiBody dst_buf src_buf "meta_signal" dst_off src_off 1 sig_off pe.val).start σ =
      some ⟨p', some ({ head := .mk (.initiate
        ⟨[⟨.global r.val, src_buf, src_off⟩],
         [⟨.global pe.val, dst_buf, dst_off⟩],
         Bool.true,
         some ⟨.word ⟨.global pe.val, "meta_signal", sig_off⟩, .add, 1, .shmem .release⟩⟩) none }, rest)⟩ ∧
      p'.code = stepPutSignalNbiCode dst_buf src_buf "meta_signal" dst_off src_off 1 sig_off pe.val := by
  have hplain_sig : ViewName.address (.cta ⟨r.val, [0]⟩) "meta_signal" sig_off =
      ⟨.global r.val, "meta_signal", sig_off⟩ := rfl
  unfold prepareLocal d3SliceArgs
  dsimp only [Body.start, Body.wholeSimt, stepPutSignalNbiBody, cutNodes, cutNode, noAtomicStmts, noAtomicStmt,
    Cursor.prepare, Cursor.enter, Agent.cta?, Agent.rankOf, Option.isSome]
  simp only [r.isLt, decide_true, Bool.not_false, Bool.true_or, Bool.and_true, guard, ↓reduceIte,
    Bind.bind, Option.bind, Pure.pure, List.append_nil, List.nil_append, List.cons_append]
  rw [visitWork_code_site (hrun := by
        simp only [Prefix.run, noAtomicStmts, noAtomicStmt, guard, ↓reduceIte, Bind.bind,
          Option.bind, Pure.pure, stepPrefixCode, stepPrefixStmt, evalOp_ptrBase_add,
          evalOp_constNat', List.nil_append, Bool.and_true]
        rfl)
      (hsite := by
        dsimp only [lowerSite, lowerShmem]
        rw [lowerCopy_put_sig_nbi _ r pe dst_buf src_buf dst_off src_off sig_off _ _ _ _ _ _
          rfl rfl rfl rfl
          (by d3_kernel_rfl)
          (by d3_kernel_rfl)
          (by simpa [List.range, List.range.loop] using
            (bytesAt_of_ptr (r := r) (pid := 0) (reg := dst_buf) (off := dst_off) (nbytes := 1)
              hplain_dst rfl rfl (by d3_kernel_rfl)))
          (by simpa [List.range, List.range.loop] using
            (bytesAt_of_ptr (r := r) (pid := 0) (reg := src_buf) (off := src_off) (nbytes := 1)
              hplain_src rfl rfl (by d3_kernel_rfl)))
          (scalarAddress_of_ptr hplain_sig rfl (by d3_kernel_rfl))
          (by simp [CallSite.checkedReading, SignalStorage.agrees, hdst_ne, hsrc_ne])
          (by d3_kernel_rfl)
          hsym]
        rfl)]
  exact ⟨_, _, rfl, rfl⟩

private theorem stepPutNbi_next_eq (r : Fin 4) (pid : Nat) (dst_buf src_buf : RegionName)
    (dst_off src_off nbytes : Nat) (pe : Fin 4) (hsym : isSymm dst_buf = Bool.true)
    (hplain_dst : ViewName.address (.cta ⟨r.val, [pid]⟩) dst_buf dst_off = ⟨.global r.val, dst_buf, dst_off⟩)
    (hplain_src : ViewName.address (.cta ⟨r.val, [pid]⟩) src_buf src_off = ⟨.global r.val, src_buf, src_off⟩)
    (σ : DistState) :
    ∃ k, (agentProgramLocal (d3SliceArgs r pid)).next
        (stepPutNbiBody dst_buf src_buf dst_off src_off nbytes pe.val).start σ =
      .emitGroup
        ⟨.cta ⟨r.val, [pid]⟩,
         .initiate ⟨(List.range nbytes).map fun i => ⟨.global r.val, src_buf, src_off + i⟩,
                    (List.range nbytes).map fun i => ⟨.global pe.val, dst_buf, dst_off + i⟩,
                    Bool.true,
                    some ⟨.delivered (.cta ⟨r.val, [pid]⟩), .add, 1, .shmem .release⟩⟩,
         .noValue⟩ [] k := by
  obtain ⟨p', rest, hprep, _⟩ :=
    stepPutNbi_prepare r pid dst_buf src_buf dst_off src_off nbytes pe hsym hplain_dst hplain_src σ
  dsimp only [agentProgramLocal]
  rw [hprep]
  exact ⟨_, rfl⟩

private theorem stepPutSignalNbi_next_eq (r : Fin 4) (dst_buf src_buf : RegionName)
    (dst_off src_off sig_off : Nat) (pe : Fin 4) (hsym : isSymm dst_buf = Bool.true)
    (hplain_dst : ViewName.address (.cta ⟨r.val, [0]⟩) dst_buf dst_off = ⟨.global r.val, dst_buf, dst_off⟩)
    (hplain_src : ViewName.address (.cta ⟨r.val, [0]⟩) src_buf src_off = ⟨.global r.val, src_buf, src_off⟩)
    (hdst_ne : dst_buf ≠ "meta_signal") (hsrc_ne : src_buf ≠ "meta_signal") (σ : DistState) :
    ∃ k, (agentProgramLocal (d3SliceArgs r 0)).next
        (stepPutSignalNbiBody dst_buf src_buf "meta_signal" dst_off src_off 1 sig_off pe.val).start σ =
      .emitGroup
        ⟨metaCta r,
         .initiate ⟨[⟨.global r.val, src_buf, src_off⟩],
                    [⟨.global pe.val, dst_buf, dst_off⟩],
                    Bool.true,
                    some ⟨.word ⟨.global pe.val, "meta_signal", sig_off⟩, .add, 1, .shmem .release⟩⟩,
         .noValue⟩ [] k := by
  obtain ⟨p', rest, hprep, _⟩ :=
    stepPutSignalNbi_prepare r dst_buf src_buf dst_off src_off sig_off pe hsym hplain_dst hplain_src
      hdst_ne hsrc_ne σ
  dsimp only [agentProgramLocal]
  rw [hprep]
  exact ⟨_, rfl⟩

/-! ### Exact `agentProgramLocal` emission match for all 59 `metaCta` and 27 `pushCta` steps -/

/-- Exact emission agreement between `agentProgramLocal (d3SliceArgs r 0)` at `metaStepCursor`
and `ForwardingNoIntraBar.metaNoIntraRepStep` / `metaNoIntraDropRelayStep` for every `r : Fin 4`,
every launch `l : Nat`, every step `s : Fin 59`, and EVERY `σ : DistState`! -/
theorem metaStepCursor_next_eq (dropRelay : Bool) (p : Params) (r : Fin 4) (l : Nat) (s : Fin 59)
    (σ : DistState) :
    ∃ k, (agentProgramLocal (d3SliceArgs r 0)).next (metaStepCursor dropRelay p r l s) σ =
      .emitGroup
        (if dropRelay then metaNoIntraDropRelayStep .repaired p r l s
         else metaNoIntraRepStep p r l s).emit [] k := by
  have hne := metaNoIntraStepKind_ne_intraBar s
  unfold metaStepCursor metaNoIntraDropRelayStep metaNoIntraStepKind metaNoIntraRepStep
    metaNoIntraStep metaFlagStep
  generalize hk : metaStepKind (embedNoIntra s) = kind at hne ⊢
  cases kind with
  | intraBarBump => exact absurd rfl hne.1
  | intraBarWait => exact absurd rfl hne.2
  | c8Zero idx =>
    apply eq_emitGroup_of_headEmitOf
    rcases r with ⟨rv, hrv⟩; rcases idx with ⟨iv, hiv⟩
    cases dropRelay <;> interval_cases rv <;> interval_cases iv <;> d3_kernel_rfl
  | peOpenBump =>
    apply eq_emitGroup_of_headEmitOf
    rcases r with ⟨rv, hrv⟩; cases dropRelay <;> interval_cases rv <;> d3_kernel_rfl
  | peOpenWait =>
    apply eq_emitGroup_of_headEmitOf
    rcases r with ⟨rv, hrv⟩; cases dropRelay <;> interval_cases rv <;> d3_kernel_rfl
  | buildMetaGr1Bump =>
    apply eq_emitGroup_of_headEmitOf
    rcases r with ⟨rv, hrv⟩; cases dropRelay <;> interval_cases rv <;> d3_kernel_rfl
  | gr1Wait =>
    apply eq_emitGroup_of_headEmitOf
    rcases r with ⟨rv, hrv⟩; cases dropRelay <;> interval_cases rv <;> d3_kernel_rfl
  | metaPut d k =>
    rcases k with ⟨kv, hkv⟩
    interval_cases kv
    · have h := stepPutSignalNbi_next_eq r "recv_splits" "in_splits" (l * 4 + r.val) d.val (r.val * 2) d
        rfl rfl rfl (by decide) (by decide) σ
      cases dropRelay <;> simpa [mkStep, splitPut, inSplitsCell, recvSplitsCell, metaSigCell] using h
    · have h := stepPutSignalNbi_next_eq r "recv_offsets" "per_node_offsets" (l * 4 + r.val) d.val (r.val * 2 + 1) d
        rfl rfl rfl (by decide) (by decide) σ
      cases dropRelay <;> simpa [mkStep, offsetPut, perNodeOffCell, recvOffsetsCell, metaSigCell] using h
  | metaWait src k =>
    apply eq_emitGroup_of_headEmitOf
    rcases r with ⟨rv, hrv⟩; rcases src with ⟨sv, hsv⟩; rcases k with ⟨kv, hkv⟩
    cases dropRelay <;> interval_cases rv <;> interval_cases sv <;> interval_cases kv <;>
      d3_kernel_rfl
  | computeOutRelayWait0 =>
    apply eq_emitGroup_of_headEmitOf
    rcases r with ⟨rv, hrv⟩; cases dropRelay <;> interval_cases rv <;> d3_kernel_rfl
  | relayWait1 =>
    apply eq_emitGroup_of_headEmitOf
    rcases r with ⟨rv, hrv⟩; cases dropRelay <;> interval_cases rv <;> d3_kernel_rfl
  | fwdPut sn dLr =>
    have hrl : relayOf (rankOf sn (localRankOf r)) (nodeOf r) = r := by
      fin_cases r <;> fin_cases sn <;> decide
    have hnd : nodeOf (rankOf (nodeOf r) dLr) = nodeOf r := by
      fin_cases r <;> fin_cases dLr <;> decide
    have hns : nodeOf (rankOf sn (localRankOf r)) = sn := by
      fin_cases r <;> fin_cases sn <;> decide
    have h := stepPutNbi_next_eq r 0 "fwd_buffer" "transfer_buffer"
      (((l * 4 + (rankOf sn (localRankOf r)).val) * p.maxNumToken) * p.H)
      (((l * 2 + sn.val) * p.maxNumToken + p.perNodeOffset (rankOf sn (localRankOf r)) (rankOf (nodeOf r) dLr)) * p.H)
      (p.count (rankOf sn (localRankOf r)) (rankOf (nodeOf r) dLr) * p.H)
      (rankOf (nodeOf r) dLr) rfl rfl rfl σ
    have hsrc : (fun i => (⟨.global r.val, "transfer_buffer",
        ((l * 2 + sn.val) * p.maxNumToken + p.perNodeOffset (rankOf sn (localRankOf r)) (rankOf (nodeOf r) dLr)) * p.H + i⟩ : Addr)) =
        p.relayDataCell l (rankOf sn (localRankOf r)) (rankOf (nodeOf r) dLr) := by
      funext i; simp [Params.relayDataCell, relayCell, hnd, hrl, hns]
    have hdst : (fun i => (⟨.global (rankOf (nodeOf r) dLr).val, "fwd_buffer",
        (l * 4 + (rankOf sn (localRankOf r)).val) * p.maxNumToken * p.H + i⟩ : Addr)) =
        p.recvDataCell l (rankOf sn (localRankOf r)) (rankOf (nodeOf r) dLr) := by
      funext i; simp [Params.recvDataCell, recvCell]
    cases dropRelay <;>
      simpa [mkStep, metaCta, fwdPut, hsrc, hdst, hnd, hrl] using h
  | fwdQuiet dLr =>
    apply eq_emitGroup_of_headEmitOf
    rcases r with ⟨rv, hrv⟩; rcases dLr with ⟨dlv, hdlv⟩
    cases dropRelay <;> interval_cases rv <;> interval_cases dlv <;> d3_kernel_rfl
  | fwdSig dLr =>
    apply eq_emitGroup_of_headEmitOf
    rcases r with ⟨rv, hrv⟩; rcases dLr with ⟨dlv, hdlv⟩
    cases dropRelay <;> interval_cases rv <;> interval_cases dlv <;> d3_kernel_rfl
  | gr2Bump =>
    apply eq_emitGroup_of_headEmitOf
    rcases r with ⟨rv, hrv⟩; cases dropRelay <;> interval_cases rv <;> d3_kernel_rfl
  | gr2Wait =>
    apply eq_emitGroup_of_headEmitOf
    rcases r with ⟨rv, hrv⟩; cases dropRelay <;> interval_cases rv <;> d3_kernel_rfl
  | fwdWait srcLr =>
    apply eq_emitGroup_of_headEmitOf
    rcases r with ⟨rv, hrv⟩; rcases srcLr with ⟨lv, hlv⟩
    cases dropRelay <;> interval_cases rv <;> interval_cases lv <;> d3_kernel_rfl
  | c14MetaWait src k =>
    apply eq_emitGroup_of_headEmitOf
    rcases r with ⟨rv, hrv⟩; rcases src with ⟨sv, hsv⟩; rcases k with ⟨kv, hkv⟩
    cases dropRelay <;> interval_cases rv <;> interval_cases sv <;> interval_cases kv <;>
      d3_kernel_rfl
  | localCopy0C7Quiet =>
    apply eq_emitGroup_of_headEmitOf
    rcases r with ⟨rv, hrv⟩; cases dropRelay <;> interval_cases rv <;> d3_kernel_rfl
  | gr3Bump =>
    apply eq_emitGroup_of_headEmitOf
    rcases r with ⟨rv, hrv⟩; cases dropRelay <;> interval_cases rv <;> d3_kernel_rfl
  | gr3Wait =>
    apply eq_emitGroup_of_headEmitOf
    rcases r with ⟨rv, hrv⟩; cases dropRelay <;> interval_cases rv <;> d3_kernel_rfl
  | peCloseBump =>
    apply eq_emitGroup_of_headEmitOf
    rcases r with ⟨rv, hrv⟩; cases dropRelay <;> interval_cases rv <;> d3_kernel_rfl
  | peCloseWait =>
    apply eq_emitGroup_of_headEmitOf
    rcases r with ⟨rv, hrv⟩; cases dropRelay <;> interval_cases rv <;> d3_kernel_rfl

/-- Exact emission agreement between `agentProgramLocal (d3SliceArgs r 1)` at `pushStepCursor`
and `ForwardingModel.pushRepStep` for every `r : Fin 4`, every launch `l : Nat`, every step
`s : Fin 27`, and EVERY `σ : DistState`! -/
theorem pushStepCursor_next_eq (p : Params) (r : Fin 4) (l : Nat) (s : Fin 27) (σ : DistState) :
    ∃ k, (agentProgramLocal (d3SliceArgs r 1)).next (pushStepCursor p r l s) σ =
      .emitGroup (pushRepStep p r l s).emit [] k := by
  unfold pushStepCursor pushRepStep pushFlagStep
  generalize hk : pushStepKind s = kind
  cases kind with
  | gr1Bump =>
    apply eq_emitGroup_of_headEmitOf
    rcases r with ⟨rv, hrv⟩; interval_cases rv <;> d3_kernel_rfl
  | gr1Wait =>
    apply eq_emitGroup_of_headEmitOf
    rcases r with ⟨rv, hrv⟩; interval_cases rv <;> d3_kernel_rfl
  | dataPut tn dLr =>
    have hnd : nodeOf (rankOf tn dLr) = tn := by
      fin_cases tn <;> fin_cases dLr <;> decide
    have h := stepPutNbi_next_eq r 1 "transfer_buffer" "input"
      (((l * 2 + (nodeOf r).val) * p.maxNumToken + p.perNodeOffset r (rankOf tn dLr)) * p.H)
      (p.sendOffset r (rankOf tn dLr) * p.H)
      (p.count r (rankOf tn dLr) * p.H)
      (relayOf r tn) rfl rfl rfl σ
    have hsrc : (fun i => (⟨.global r.val, "input", p.sendOffset r (rankOf tn dLr) * p.H + i⟩ : Addr)) =
        p.sendDataCell r (rankOf tn dLr) := by
      funext i; simp [Params.sendDataCell, inputCell]
    have hdst : (fun i => (⟨.global (relayOf r tn).val, "transfer_buffer",
        ((l * 2 + (nodeOf r).val) * p.maxNumToken + p.perNodeOffset r (rankOf tn dLr)) * p.H + i⟩ : Addr)) =
        p.relayDataCell l r (rankOf tn dLr) := by
      funext i; simp [Params.relayDataCell, relayCell, hnd]
    simpa [mkStep, pushCta, dataPut, hsrc, hdst] using h
  | fence _ =>
    apply eq_emitGroup_of_headEmitOf
    rcases r with ⟨rv, hrv⟩; interval_cases rv <;> d3_kernel_rfl
  | hop1Quiet tn =>
    apply eq_emitGroup_of_headEmitOf
    rcases r with ⟨rv, hrv⟩; rcases tn with ⟨tv, htv⟩
    interval_cases rv <;> interval_cases tv <;> d3_kernel_rfl
  | relaySig tn =>
    apply eq_emitGroup_of_headEmitOf
    rcases r with ⟨rv, hrv⟩; rcases tn with ⟨tv, htv⟩
    interval_cases rv <;> interval_cases tv <;> d3_kernel_rfl
  | gr2Bump =>
    apply eq_emitGroup_of_headEmitOf
    rcases r with ⟨rv, hrv⟩; interval_cases rv <;> d3_kernel_rfl
  | gr2Wait =>
    apply eq_emitGroup_of_headEmitOf
    rcases r with ⟨rv, hrv⟩; interval_cases rv <;> d3_kernel_rfl
  | fwdWait srcLr =>
    apply eq_emitGroup_of_headEmitOf
    rcases r with ⟨rv, hrv⟩; rcases srcLr with ⟨lv, hlv⟩
    interval_cases rv <;> interval_cases lv <;> d3_kernel_rfl
  | c14MetaWait src k =>
    apply eq_emitGroup_of_headEmitOf
    rcases r with ⟨rv, hrv⟩; rcases src with ⟨sv, hsv⟩; rcases k with ⟨kv, hkv⟩
    interval_cases rv <;> interval_cases sv <;> interval_cases kv <;> d3_kernel_rfl
  | localCopy1C7Quiet =>
    apply eq_emitGroup_of_headEmitOf
    rcases r with ⟨rv, hrv⟩; interval_cases rv <;> d3_kernel_rfl
  | gr3Bump =>
    apply eq_emitGroup_of_headEmitOf
    rcases r with ⟨rv, hrv⟩; interval_cases rv <;> d3_kernel_rfl
  | gr3Wait =>
    apply eq_emitGroup_of_headEmitOf
    rcases r with ⟨rv, hrv⟩; interval_cases rv <;> d3_kernel_rfl

/-! ### Pure-Register Segment Proofs for `agentProgramLocal` at every `metaStepCursor` / `pushStepCursor` -/

/-- Pure register-only expression (never reads memory, never fails evaluation). -/
inductive IsPureRegOp : {dt : TileDType} → {sh : TileShape} → Op dt sh → Prop where
  | constNat (n : Nat) : IsPureRegOp (.constNat n)
  | constBool (b : Bool) : IsPureRegOp (.constBool b)
  | constInt (n : Int) : IsPureRegOp (.constInt n)
  | ptrBase {dt : TileDType} (reg : Region dt) : IsPureRegOp (.ptrBase reg)
  | ptrAdd {a b out : TileShape} (bc : Broadcast a b out) {p : Op .ptr a} {o : Op .nat b}
      (hp : IsPureRegOp p) (ho : IsPureRegOp o) : IsPureRegOp (.ptrAdd bc p o)

/-- Pure register-only statement list (`Stmt.assign` of `IsPureRegOp` expressions only). -/
inductive IsPureRegCode : List Stmt → Prop where
  | nil : IsPureRegCode []
  | assign {dt : TileDType} {sh : TileShape} (name : RegName) {op : Op dt sh}
      {rest : List Stmt} (hop : IsPureRegOp op) (hrest : IsPureRegCode rest) :
      IsPureRegCode (.assign dt sh name op :: rest)

private theorem isPureRegOp_eval_and_reads {dt : TileDType} {sh : TileShape} {op : Op dt sh}
    (h : IsPureRegOp op) (s : BlockState) :
    (∃ v, evalOp op s = some v) ∧ opReads op s = ∅ := by
  induction h with
  | constNat n => exact ⟨⟨Tile.scalar n, by simp only [evalOp]⟩, by simp only [opReads]⟩
  | constBool b => exact ⟨⟨Tile.scalar b, by simp only [evalOp]⟩, by simp only [opReads]⟩
  | constInt n => exact ⟨⟨Tile.scalar n, by simp only [evalOp]⟩, by simp only [opReads]⟩
  | ptrBase reg => exact ⟨⟨Tile.scalar (Region.cast reg, 0), by simp only [evalOp]⟩, by simp only [opReads]⟩
  | ptrAdd bc _ _ ihp iho =>
    obtain ⟨⟨vp, hvp⟩, hrp⟩ := ihp
    obtain ⟨⟨vo, hvo⟩, hro⟩ := iho
    exact ⟨⟨Tile.ptrAdd bc vp vo, by simp only [evalOp, hvp, hvo, Bind.bind, Option.bind]⟩,
      by simp only [opReads, hrp, hro, Set.union_empty]⟩

private theorem isPureRegCode_step_and_foot {code : List Stmt} (h : IsPureRegCode code)
    (s : BlockState) :
    (∃ s', stepStmts code s = some s') ∧ stmtsFoot code s = (∅, ∅) := by
  induction h generalizing s with
  | nil => exact ⟨⟨s, by simp⟩, by simp [stmtsFoot]⟩
  | @assign dt sh name op rest hop hrest ih =>
    obtain ⟨⟨v, hv⟩, hr⟩ := isPureRegOp_eval_and_reads hop s
    have hstep1 : stepStmt (.assign dt sh name op) s = some (s.setReg name dt sh v) := by
      simp [stepStmt, hv]
    obtain ⟨⟨s', hs'⟩, hfoot⟩ := ih (s.setReg name dt sh v)
    refine ⟨⟨s', by simp [stepStmts, hstep1, hs']⟩, ?_⟩
    rw [stmtsFoot]
    simp [stmtFoot, hr, hstep1, hfoot, Foot.seq]

/-- Summary of a pure-register `agentProgramLocal` segment: `FootprintSound`, empty reads/writes,
and total `run` preserving `σ.cell` and `σ.numRanks` for every `σ : DistState`. -/
structure PureRegSeg (a : Agent) (seg : Segment) : Prop where
  agent_eq : seg.agent = a
  sound : seg.FootprintSound
  reads_empty : ∀ σ, seg.reads σ = ∅
  writes_empty : ∀ σ, seg.writes σ = ∅
  run_preserves : ∀ σ, ∃ σ', seg.run σ = some σ' ∧ σ'.cell = σ.cell ∧ σ'.numRanks = σ.numRanks

private theorem pureRegSeg_of_prepare_code {args : LaunchArgs} {c : Cta} {pc : Cursor}
    {code : List Stmt}
    (ha : args.agent = .cta c)
    (hret : pc.returned = none)
    (hprep : ∀ σ, (prepareLocal args pc σ).map (·.evaluated.code) = some code)
    (hpure : IsPureRegCode code) :
    PureRegSeg (.cta c) ((agentProgramLocal args).segment pc) := by
  have heq : (agentProgramLocal args).segment pc = Segment.ofStmts (.cta c) code := by
    have hseg : (agentProgramLocal args).segment pc =
      { agent := .cta c
        run := (Segment.ofStmts (.cta c) code).run
        reads := (Segment.ofStmts (.cta c) code).reads
        writes := (Segment.ofStmts (.cta c) code).writes } := by
      dsimp only [agentProgramLocal]
      have hrun : (fun σ => do
            let cut ← prepareLocal args pc σ
            let start ← enterDist args pc σ
            (Segment.ofStmts args.agent cut.evaluated.code).run start) =
          (Segment.ofStmts (.cta c) code).run := by
        funext σ
        have hp := hprep σ
        cases h : prepareLocal args pc σ with
        | none => simp [h] at hp
        | some cut =>
          simp only [h, Option.map_some, Option.some.injEq] at hp
          simp only [Bind.bind, Option.bind, enterDist, hret, Option.isNone_none, ↓reduceIte,
            Pure.pure, hp, ha]
      have hreads : (fun σ => match prepareLocal args pc σ, enterDist args pc σ with
            | some cut, some start => (Segment.ofStmts args.agent cut.evaluated.code).reads start
            | _, _ => ∅) = (Segment.ofStmts (.cta c) code).reads := by
        funext σ
        have hp := hprep σ
        cases h : prepareLocal args pc σ with
        | none => simp [h] at hp
        | some cut =>
          simp only [h, Option.map_some, Option.some.injEq] at hp
          simp only [enterDist, hret, Option.isNone_none, ↓reduceIte, Pure.pure, hp, ha]
      have hwrites : (fun σ => match prepareLocal args pc σ, enterDist args pc σ with
            | some cut, some start => (Segment.ofStmts args.agent cut.evaluated.code).writes start
            | _, _ => ∅) = (Segment.ofStmts (.cta c) code).writes := by
        funext σ
        have hp := hprep σ
        cases h : prepareLocal args pc σ with
        | none => simp [h] at hp
        | some cut =>
          simp only [h, Option.map_some, Option.some.injEq] at hp
          simp only [enterDist, hret, Option.isNone_none, ↓reduceIte, Pure.pure, hp, ha]
      have hmk : ∀ {a₁ a₂ r₁ r₂ rd₁ rd₂ wr₁ wr₂},
          a₁ = a₂ → r₁ = r₂ → rd₁ = rd₂ → wr₁ = wr₂ →
          Segment.mk a₁ r₁ rd₁ wr₁ = Segment.mk a₂ r₂ rd₂ wr₂ := by
        rintro _ _ _ _ _ _ _ _ rfl rfl rfl rfl; rfl
      exact hmk ha hrun hreads hwrites
    exact hseg
  rw [heq]
  have hsound : (Segment.ofStmts (.cta c) code).FootprintSound :=
    Segment.ofStmts_footprintSound_of_cta rfl code
  have hreads : ∀ σ, (Segment.ofStmts (.cta c) code).reads σ = ∅ := by
    intro σ
    have hft := (isPureRegCode_step_and_foot hpure (σ.view (.cta c))).2
    ext p; simp [Segment.ofStmts, hft]
  have hwrites : ∀ σ, (Segment.ofStmts (.cta c) code).writes σ = ∅ := by
    intro σ
    have hft := (isPureRegCode_step_and_foot hpure (σ.view (.cta c))).2
    ext p; simp [Segment.ofStmts, hft]
  refine ⟨rfl, hsound, hreads, hwrites, fun σ => ?_⟩
  obtain ⟨s', hs'⟩ := (isPureRegCode_step_and_foot hpure (σ.view (.cta c))).1
  have hrun : (Segment.ofStmts (.cta c) code).run σ = some (σ.setView (.cta c) s') := by
    simp [Segment.ofStmts, hs']
  refine ⟨σ.setView (.cta c) s', hrun, ?_, rfl⟩
  funext p
  exact hsound.frame σ (σ.setView (.cta c) s') hrun p (by simp [hwrites σ])

/-- Every compiled `metaStepCursor` segment of `agentProgramLocal (d3SliceArgs r 0)` is a
`PureRegSeg`: unconditionally `FootprintSound`, `reads = ∅`, `writes = ∅`, and total `run`
preserving `σ.cell` and `σ.numRanks`. -/
theorem metaStepCursor_seg_pure (dropRelay : Bool) (p : Params) (r : Fin 4) (l : Nat) (s : Fin 59) :
    PureRegSeg (metaCta r)
      ((agentProgramLocal (d3SliceArgs r 0)).segment (metaStepCursor dropRelay p r l s)) := by
  have hne := metaNoIntraStepKind_ne_intraBar s
  unfold metaStepCursor metaNoIntraStepKind
  generalize hk : metaStepKind (embedNoIntra s) = kind at hne ⊢
  cases kind with
  | intraBarBump => exact absurd rfl hne.1
  | intraBarWait => exact absurd rfl hne.2
  | c8Zero idx =>
    refine pureRegSeg_of_prepare_code rfl rfl (code :=
      [.assign .ptr [] "__triton_dist_site0_arg0"
          (.ptrAdd .nil (.ptrBase (sigCellOf r idx).region) (.constNat (sigCellOf r idx).offset)),
       .assign .nat [] "__triton_dist_site0_arg1" (.constNat 0),
       .assign .nat [] "__triton_dist_site0_arg2" (.constNat r.val)])
      (fun σ => by
        rcases r with ⟨rv, hrv⟩; rcases idx with ⟨iv, hiv⟩
        interval_cases rv <;> interval_cases iv <;> d3_kernel_rfl)
      (.assign _ (.ptrAdd _ (.ptrBase _) (.constNat _))
        (.assign _ (.constNat _) (.assign _ (.constNat _) .nil)))
  | peOpenBump =>
    refine pureRegSeg_of_prepare_code rfl rfl (code := [])
      (fun σ => by rcases r with ⟨rv, hrv⟩; interval_cases rv <;> d3_kernel_rfl) .nil
  | peOpenWait =>
    refine pureRegSeg_of_prepare_code rfl rfl (code := [])
      (fun σ => by rcases r with ⟨rv, hrv⟩; interval_cases rv <;> d3_kernel_rfl) .nil
  | buildMetaGr1Bump =>
    refine pureRegSeg_of_prepare_code rfl rfl (code :=
      [.assign .ptr [] "__triton_dist_site0_arg0"
          (.ptrAdd .nil (.ptrBase ({ name := "grid_barrier_signal" } : RegionName)) (.constNat 0)),
       .assign .bool [] "__triton_dist_site0_arg1" (.constBool Bool.true)])
      (fun σ => by rcases r with ⟨rv, hrv⟩; interval_cases rv <;> d3_kernel_rfl)
      (.assign _ (.ptrAdd _ (.ptrBase _) (.constNat _)) (.assign _ (.constBool _) .nil))
  | gr1Wait =>
    refine pureRegSeg_of_prepare_code rfl rfl (code := [])
      (fun σ => by rcases r with ⟨rv, hrv⟩; interval_cases rv <;> d3_kernel_rfl) .nil
  | metaPut d k =>
    rcases k with ⟨kv, hkv⟩
    interval_cases kv
    · refine pureRegSeg_of_prepare_code rfl rfl
        (code := stepPutSignalNbiCode "recv_splits" "in_splits" "meta_signal" (l * 4 + r.val) d.val 1 (r.val * 2) d.val)
        (fun σ => by
          obtain ⟨p', rest, hprep, hcode⟩ :=
            stepPutSignalNbi_prepare r "recv_splits" "in_splits" (l * 4 + r.val) d.val (r.val * 2) d
              rfl rfl rfl (by decide) (by decide) σ
          simp [hprep, hcode])
        (.assign _ (.ptrAdd _ (.ptrBase _) (.constNat _))
          (.assign _ (.ptrAdd _ (.ptrBase _) (.constNat _))
            (.assign _ (.constNat _)
              (.assign _ (.ptrAdd _ (.ptrBase _) (.constNat _))
                (.assign _ (.constNat _) (.assign _ (.constNat _) .nil))))))
    · refine pureRegSeg_of_prepare_code rfl rfl
        (code := stepPutSignalNbiCode "recv_offsets" "per_node_offsets" "meta_signal" (l * 4 + r.val) d.val 1 (r.val * 2 + 1) d.val)
        (fun σ => by
          obtain ⟨p', rest, hprep, hcode⟩ :=
            stepPutSignalNbi_prepare r "recv_offsets" "per_node_offsets" (l * 4 + r.val) d.val (r.val * 2 + 1) d
              rfl rfl rfl (by decide) (by decide) σ
          simp [hprep, hcode])
        (.assign _ (.ptrAdd _ (.ptrBase _) (.constNat _))
          (.assign _ (.ptrAdd _ (.ptrBase _) (.constNat _))
            (.assign _ (.constNat _)
              (.assign _ (.ptrAdd _ (.ptrBase _) (.constNat _))
                (.assign _ (.constNat _) (.assign _ (.constNat _) .nil))))))
  | metaWait src k =>
    refine pureRegSeg_of_prepare_code rfl rfl (code :=
      [.assign .ptr [] "__triton_dist_site0_arg0"
          (.ptrAdd .nil (.ptrBase ({ name := "meta_signal" } : RegionName)) (.constNat (src.val * 2 + k.val))),
       .assign .nat [] "__triton_dist_site0_arg1" (.constNat 1)])
      (fun σ => by
        rcases r with ⟨rv, hrv⟩; rcases src with ⟨sv, hsv⟩; rcases k with ⟨kv, hkv⟩
        interval_cases rv <;> interval_cases sv <;> interval_cases kv <;> d3_kernel_rfl)
      (.assign _ (.ptrAdd _ (.ptrBase _) (.constNat _)) (.assign _ (.constNat _) .nil))
  | computeOutRelayWait0 =>
    cases dropRelay
    · refine pureRegSeg_of_prepare_code rfl rfl (code :=
        [.assign .ptr [] "__triton_dist_site0_arg0"
            (.ptrAdd .nil (.ptrBase ({ name := "relay_signal" } : RegionName)) (.constNat 0)),
         .assign .nat [] "__triton_dist_site0_arg1" (.constNat 1)])
        (fun σ => by rcases r with ⟨rv, hrv⟩; interval_cases rv <;> d3_kernel_rfl)
        (.assign _ (.ptrAdd _ (.ptrBase _) (.constNat _)) (.assign _ (.constNat _) .nil))
    · refine pureRegSeg_of_prepare_code rfl rfl (code := [])
        (fun σ => by rcases r with ⟨rv, hrv⟩; interval_cases rv <;> d3_kernel_rfl) .nil
  | relayWait1 =>
    cases dropRelay
    · refine pureRegSeg_of_prepare_code rfl rfl (code :=
        [.assign .ptr [] "__triton_dist_site0_arg0"
            (.ptrAdd .nil (.ptrBase ({ name := "relay_signal" } : RegionName)) (.constNat 1)),
         .assign .nat [] "__triton_dist_site0_arg1" (.constNat 1)])
        (fun σ => by rcases r with ⟨rv, hrv⟩; interval_cases rv <;> d3_kernel_rfl)
        (.assign _ (.ptrAdd _ (.ptrBase _) (.constNat _)) (.assign _ (.constNat _) .nil))
    · refine pureRegSeg_of_prepare_code rfl rfl (code := [])
        (fun σ => by rcases r with ⟨rv, hrv⟩; interval_cases rv <;> d3_kernel_rfl) .nil
  | fwdPut sn dLr =>
    refine pureRegSeg_of_prepare_code rfl rfl
      (code := stepPutNbiCode "fwd_buffer" "transfer_buffer"
        (((l * 4 + (rankOf sn (localRankOf r)).val) * p.maxNumToken) * p.H)
        (((l * 2 + sn.val) * p.maxNumToken + p.perNodeOffset (rankOf sn (localRankOf r)) (rankOf (nodeOf r) dLr)) * p.H)
        (p.count (rankOf sn (localRankOf r)) (rankOf (nodeOf r) dLr) * p.H)
        (rankOf (nodeOf r) dLr).val)
      (fun σ => by
        obtain ⟨p', rest, hprep, hcode⟩ :=
          stepPutNbi_prepare r 0 "fwd_buffer" "transfer_buffer"
            (((l * 4 + (rankOf sn (localRankOf r)).val) * p.maxNumToken) * p.H)
            (((l * 2 + sn.val) * p.maxNumToken + p.perNodeOffset (rankOf sn (localRankOf r)) (rankOf (nodeOf r) dLr)) * p.H)
            (p.count (rankOf sn (localRankOf r)) (rankOf (nodeOf r) dLr) * p.H)
            (rankOf (nodeOf r) dLr) rfl rfl rfl σ
        simp [hprep, hcode])
      (.assign _ (.ptrAdd _ (.ptrBase _) (.constNat _))
        (.assign _ (.ptrAdd _ (.ptrBase _) (.constNat _))
          (.assign _ (.constNat _) (.assign _ (.constNat _) .nil))))
  | fwdQuiet dLr =>
    refine pureRegSeg_of_prepare_code rfl rfl (code := [])
      (fun σ => by rcases r with ⟨rv, hrv⟩; rcases dLr with ⟨dlv, hdlv⟩; interval_cases rv <;> interval_cases dlv <;> d3_kernel_rfl) .nil
  | fwdSig dLr =>
    refine pureRegSeg_of_prepare_code rfl rfl (code :=
      [.assign .ptr [] "__triton_dist_site0_arg0"
          (.ptrAdd .nil (.ptrBase ({ name := "fwd_signal" } : RegionName)) (.constNat (localRankOf r).val)),
       .assign .nat [] "__triton_dist_site0_arg1" (.constNat 1),
       .assign .nat [] "__triton_dist_site0_arg2" (.constNat (rankOf (nodeOf r) dLr).val)])
      (fun σ => by rcases r with ⟨rv, hrv⟩; rcases dLr with ⟨dlv, hdlv⟩; interval_cases rv <;> interval_cases dlv <;> d3_kernel_rfl)
      (.assign _ (.ptrAdd _ (.ptrBase _) (.constNat _))
        (.assign _ (.constNat _) (.assign _ (.constNat _) .nil)))
  | gr2Bump =>
    refine pureRegSeg_of_prepare_code rfl rfl (code :=
      [.assign .ptr [] "__triton_dist_site0_arg0"
          (.ptrAdd .nil (.ptrBase ({ name := "grid_barrier_signal" } : RegionName)) (.constNat 0)),
       .assign .bool [] "__triton_dist_site0_arg1" (.constBool Bool.true)])
      (fun σ => by rcases r with ⟨rv, hrv⟩; interval_cases rv <;> d3_kernel_rfl)
      (.assign _ (.ptrAdd _ (.ptrBase _) (.constNat _)) (.assign _ (.constBool _) .nil))
  | gr2Wait =>
    refine pureRegSeg_of_prepare_code rfl rfl (code := [])
      (fun σ => by rcases r with ⟨rv, hrv⟩; interval_cases rv <;> d3_kernel_rfl) .nil
  | fwdWait srcLr =>
    refine pureRegSeg_of_prepare_code rfl rfl (code :=
      [.assign .ptr [] "__triton_dist_site0_arg0"
          (.ptrAdd .nil (.ptrBase ({ name := "fwd_signal" } : RegionName)) (.constNat srcLr.val)),
       .assign .nat [] "__triton_dist_site0_arg1" (.constNat 1)])
      (fun σ => by rcases r with ⟨rv, hrv⟩; rcases srcLr with ⟨lv, hlv⟩; interval_cases rv <;> interval_cases lv <;> d3_kernel_rfl)
      (.assign _ (.ptrAdd _ (.ptrBase _) (.constNat _)) (.assign _ (.constNat _) .nil))
  | c14MetaWait src k =>
    refine pureRegSeg_of_prepare_code rfl rfl (code :=
      [.assign .ptr [] "__triton_dist_site0_arg0"
          (.ptrAdd .nil (.ptrBase ({ name := "meta_signal" } : RegionName)) (.constNat (src.val * 2 + k.val))),
       .assign .nat [] "__triton_dist_site0_arg1" (.constNat 1)])
      (fun σ => by
        rcases r with ⟨rv, hrv⟩; rcases src with ⟨sv, hsv⟩; rcases k with ⟨kv, hkv⟩
        interval_cases rv <;> interval_cases sv <;> interval_cases kv <;> d3_kernel_rfl)
      (.assign _ (.ptrAdd _ (.ptrBase _) (.constNat _)) (.assign _ (.constNat _) .nil))
  | localCopy0C7Quiet =>
    refine pureRegSeg_of_prepare_code rfl rfl (code := [])
      (fun σ => by rcases r with ⟨rv, hrv⟩; interval_cases rv <;> d3_kernel_rfl) .nil
  | gr3Bump =>
    refine pureRegSeg_of_prepare_code rfl rfl (code :=
      [.assign .ptr [] "__triton_dist_site0_arg0"
          (.ptrAdd .nil (.ptrBase ({ name := "grid_barrier_signal" } : RegionName)) (.constNat 0)),
       .assign .bool [] "__triton_dist_site0_arg1" (.constBool Bool.true)])
      (fun σ => by rcases r with ⟨rv, hrv⟩; interval_cases rv <;> d3_kernel_rfl)
      (.assign _ (.ptrAdd _ (.ptrBase _) (.constNat _)) (.assign _ (.constBool _) .nil))
  | gr3Wait =>
    refine pureRegSeg_of_prepare_code rfl rfl (code := [])
      (fun σ => by rcases r with ⟨rv, hrv⟩; interval_cases rv <;> d3_kernel_rfl) .nil
  | peCloseBump =>
    refine pureRegSeg_of_prepare_code rfl rfl (code := [])
      (fun σ => by rcases r with ⟨rv, hrv⟩; interval_cases rv <;> d3_kernel_rfl) .nil
  | peCloseWait =>
    refine pureRegSeg_of_prepare_code rfl rfl (code := [])
      (fun σ => by rcases r with ⟨rv, hrv⟩; interval_cases rv <;> d3_kernel_rfl) .nil

/-- Every compiled `pushStepCursor` segment of `agentProgramLocal (d3SliceArgs r 1)` is a
`PureRegSeg`: unconditionally `FootprintSound`, `reads = ∅`, `writes = ∅`, and total `run`
preserving `σ.cell` and `σ.numRanks`. -/
theorem pushStepCursor_seg_pure (p : Params) (r : Fin 4) (l : Nat) (s : Fin 27) :
    PureRegSeg (pushCta r)
      ((agentProgramLocal (d3SliceArgs r 1)).segment (pushStepCursor p r l s)) := by
  unfold pushStepCursor
  generalize hk : pushStepKind s = kind
  cases kind with
  | gr1Bump =>
    refine pureRegSeg_of_prepare_code rfl rfl (code :=
      [.assign .ptr [] "__triton_dist_site0_arg0"
          (.ptrAdd .nil (.ptrBase ({ name := "grid_barrier_signal" } : RegionName)) (.constNat 0)),
       .assign .bool [] "__triton_dist_site0_arg1" (.constBool Bool.true)])
      (fun σ => by rcases r with ⟨rv, hrv⟩; interval_cases rv <;> d3_kernel_rfl)
      (.assign _ (.ptrAdd _ (.ptrBase _) (.constNat _)) (.assign _ (.constBool _) .nil))
  | gr1Wait =>
    refine pureRegSeg_of_prepare_code rfl rfl (code := [])
      (fun σ => by rcases r with ⟨rv, hrv⟩; interval_cases rv <;> d3_kernel_rfl) .nil
  | dataPut tn dLr =>
    refine pureRegSeg_of_prepare_code rfl rfl
      (code := stepPutNbiCode "transfer_buffer" "input"
        (((l * 2 + (nodeOf r).val) * p.maxNumToken + p.perNodeOffset r (rankOf tn dLr)) * p.H)
        (p.sendOffset r (rankOf tn dLr) * p.H)
        (p.count r (rankOf tn dLr) * p.H)
        (relayOf r tn).val)
      (fun σ => by
        obtain ⟨p', rest, hprep, hcode⟩ :=
          stepPutNbi_prepare r 1 "transfer_buffer" "input"
            (((l * 2 + (nodeOf r).val) * p.maxNumToken + p.perNodeOffset r (rankOf tn dLr)) * p.H)
            (p.sendOffset r (rankOf tn dLr) * p.H)
            (p.count r (rankOf tn dLr) * p.H)
            (relayOf r tn) rfl rfl rfl σ
        simp [hprep, hcode])
      (.assign _ (.ptrAdd _ (.ptrBase _) (.constNat _))
        (.assign _ (.ptrAdd _ (.ptrBase _) (.constNat _))
          (.assign _ (.constNat _) (.assign _ (.constNat _) .nil))))
  | fence _ =>
    refine pureRegSeg_of_prepare_code rfl rfl (code := [])
      (fun σ => by rcases r with ⟨rv, hrv⟩; interval_cases rv <;> d3_kernel_rfl) .nil
  | hop1Quiet tn =>
    refine pureRegSeg_of_prepare_code rfl rfl (code := [])
      (fun σ => by rcases r with ⟨rv, hrv⟩; rcases tn with ⟨tv, htv⟩; interval_cases rv <;> interval_cases tv <;> d3_kernel_rfl) .nil
  | relaySig tn =>
    refine pureRegSeg_of_prepare_code rfl rfl (code :=
      [.assign .ptr [] "__triton_dist_site0_arg0"
          (.ptrAdd .nil (.ptrBase ({ name := "relay_signal" } : RegionName)) (.constNat (nodeOf r).val)),
       .assign .nat [] "__triton_dist_site0_arg1" (.constNat 1),
       .assign .nat [] "__triton_dist_site0_arg2" (.constNat (relayOf r tn).val)])
      (fun σ => by rcases r with ⟨rv, hrv⟩; rcases tn with ⟨tv, htv⟩; interval_cases rv <;> interval_cases tv <;> d3_kernel_rfl)
      (.assign _ (.ptrAdd _ (.ptrBase _) (.constNat _))
        (.assign _ (.constNat _) (.assign _ (.constNat _) .nil)))
  | gr2Bump =>
    refine pureRegSeg_of_prepare_code rfl rfl (code :=
      [.assign .ptr [] "__triton_dist_site0_arg0"
          (.ptrAdd .nil (.ptrBase ({ name := "grid_barrier_signal" } : RegionName)) (.constNat 0)),
       .assign .bool [] "__triton_dist_site0_arg1" (.constBool Bool.true)])
      (fun σ => by rcases r with ⟨rv, hrv⟩; interval_cases rv <;> d3_kernel_rfl)
      (.assign _ (.ptrAdd _ (.ptrBase _) (.constNat _)) (.assign _ (.constBool _) .nil))
  | gr2Wait =>
    refine pureRegSeg_of_prepare_code rfl rfl (code := [])
      (fun σ => by rcases r with ⟨rv, hrv⟩; interval_cases rv <;> d3_kernel_rfl) .nil
  | fwdWait srcLr =>
    refine pureRegSeg_of_prepare_code rfl rfl (code :=
      [.assign .ptr [] "__triton_dist_site0_arg0"
          (.ptrAdd .nil (.ptrBase ({ name := "fwd_signal" } : RegionName)) (.constNat srcLr.val)),
       .assign .nat [] "__triton_dist_site0_arg1" (.constNat 1)])
      (fun σ => by rcases r with ⟨rv, hrv⟩; rcases srcLr with ⟨lv, hlv⟩; interval_cases rv <;> interval_cases lv <;> d3_kernel_rfl)
      (.assign _ (.ptrAdd _ (.ptrBase _) (.constNat _)) (.assign _ (.constNat _) .nil))
  | c14MetaWait src k =>
    refine pureRegSeg_of_prepare_code rfl rfl (code :=
      [.assign .ptr [] "__triton_dist_site0_arg0"
          (.ptrAdd .nil (.ptrBase ({ name := "meta_signal" } : RegionName)) (.constNat (src.val * 2 + k.val))),
       .assign .nat [] "__triton_dist_site0_arg1" (.constNat 1)])
      (fun σ => by
        rcases r with ⟨rv, hrv⟩; rcases src with ⟨sv, hsv⟩; rcases k with ⟨kv, hkv⟩
        interval_cases rv <;> interval_cases sv <;> interval_cases kv <;> d3_kernel_rfl)
      (.assign _ (.ptrAdd _ (.ptrBase _) (.constNat _)) (.assign _ (.constNat _) .nil))
  | localCopy1C7Quiet =>
    refine pureRegSeg_of_prepare_code rfl rfl (code := [])
      (fun σ => by rcases r with ⟨rv, hrv⟩; interval_cases rv <;> d3_kernel_rfl) .nil
  | gr3Bump =>
    refine pureRegSeg_of_prepare_code rfl rfl (code :=
      [.assign .ptr [] "__triton_dist_site0_arg0"
          (.ptrAdd .nil (.ptrBase ({ name := "grid_barrier_signal" } : RegionName)) (.constNat 0)),
       .assign .bool [] "__triton_dist_site0_arg1" (.constBool Bool.true)])
      (fun σ => by rcases r with ⟨rv, hrv⟩; interval_cases rv <;> d3_kernel_rfl)
      (.assign _ (.ptrAdd _ (.ptrBase _) (.constNat _)) (.assign _ (.constBool _) .nil))
  | gr3Wait =>
    refine pureRegSeg_of_prepare_code rfl rfl (code := [])
      (fun σ => by rcases r with ⟨rv, hrv⟩; interval_cases rv <;> d3_kernel_rfl) .nil

#axiomsClean verbatim_c8Zero_lowers
#axiomsClean verbatim_openPeBar_lowers
#axiomsClean verbatim_gr1_lowers
#axiomsClean verbatim_metaExchange_lowers
#axiomsClean verbatim_hop1PushTail_lowers
#axiomsClean verbatim_c3MetaWait_lowers
#axiomsClean verbatim_c4RelayWait_lowers
#axiomsClean verbatim_c11QuietSignal_lowers
#axiomsClean verbatim_gr2_lowers
#axiomsClean verbatim_c12C14Waits_lowers
#axiomsClean verbatim_closeBar_lowers
#axiomsClean peBarWaitCursor_from_resume
#axiomsClean gridBarWaitCursor_from_resume
#axiomsClean metaStepCursor_validWork
#axiomsClean pushStepCursor_validWork
#axiomsClean metaStepCursor_next_eq
#axiomsClean pushStepCursor_next_eq
#axiomsClean metaStepCursor_seg_pure
#axiomsClean pushStepCursor_seg_pure

#print_trust_assumptions verbatim_c8Zero_lowers
#print_trust_assumptions verbatim_metaExchange_lowers
#print_trust_assumptions verbatim_c4RelayWait_lowers
#print_trust_assumptions verbatim_c11QuietSignal_lowers
#print_trust_assumptions verbatim_c12C14Waits_lowers
#print_trust_assumptions metaStepCursor_next_eq
#print_trust_assumptions pushStepCursor_next_eq
#print_trust_assumptions metaStepCursor_seg_pure
#print_trust_assumptions pushStepCursor_seg_pure

end VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceCuts
