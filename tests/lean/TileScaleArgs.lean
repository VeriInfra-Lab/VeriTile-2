import VeriTile.TileLang.Scale.Args
import VeriTile.TileLang.Scale.ThreadLaunch
import VeriTile.TileLang.Scale.CursorLoop
import VeriTile.TileLang.Scale.Scoped
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.TileLang.DSL.Syntax
import bench.nanogpt.allreduce.tilescale.Kernels
import bench.tilelang.deepep_v1.intranode.References.GetDispatchLayout
import bench.tilelang.deepep_v1.intranode.References.NotifyDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedNotifyDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.DispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedNotifyCombinePatched
import bench.tilelang.deepep_v1.intranode.References.CombinePatched
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Concrete witnesses, pinned TileScale AST tests (including `one_shot` / `two_shot`
allreduce and 2D indexed `T.address_of` + peer mapping), negative rejection controls,
and axiom/trust-assumption audits for sub-step 2.2 (`VeriTile.TileLang.Scale.Args`). -/
namespace VeriTile.Tests.TileScaleArgs
open Lean VeriTile.Dist VeriTile.Dist.Primitive VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.TileLang.Ops
open VeriTile.Triton (MemCell RegionName RoundingModel TileDType)
open VeriTile.Bench.NanoGPT.AllReduceTileScale

private def state2 : DistState :=
  { DistState.single default with numRanks := 2 }

/-! ## 1. Real pinned `oneShotProgram` & `twoShotProgram` witnesses (#221 / sub-step 2.7 setup) -/

private def oneShotSpec : Except String Program :=
  oneShotProgram.bind [(`N, .integer 16), (`block_N, .integer 4), (`threads, .integer 32)]

private def oneShotArgs : Except String ScaleArgs := do
  let p ← oneShotSpec
  ScaleArgs.ofSpecializedKernel p 1 2 [2] [5, 0, 0] isSymm (support := supportConservative)

private def oneShotFrame : Except String Expr.Frame := do
  let a ← oneShotArgs
  a.toExecFrame state2

-- Extract the exact `mcast_buf[bx * 4 : (bx + 1) * 4]` and `result[bx * 4 : (bx + 1) * 4]`
-- AST operands directly from the specialized `oneShotProgram`.
private def oneShotMcastSliceExpr : Except String Value := do
  let p ← oneShotSpec
  let (`T.multimem_ld_reduce, [.pos v, _, _]) := (programInvokes p).headD (`none, []) | throw "missing multimem_ld_reduce"
  return v

private def oneShotResultSliceExpr : Except String Value := do
  let p ← oneShotSpec
  let [_, (`T.copy, [_, .pos v])] := programInvokes p | throw "missing T.copy"
  return v

#guard match oneShotArgs with
  | .ok a => a.valid && a.grid == [4] && a.binders == [`bx] &&
      a.threads == [32, 1, 1] && a.cta == ⟨1, [2]⟩ &&
      a.linearThreadIdx == 5 && a.warpIdx == 0 && a.laneIdx == 5
  | .error _ => Bool.false

#guard match oneShotArgs, oneShotFrame, oneShotMcastSliceExpr with
  | .ok a, .ok f, .ok v =>
    match evalRegionOperand a f v with
    | .ok r => r.base == mcastAddr 1 8 && r.extents == [4] && r.dtype == .bf16
    | .error _ => Bool.false
  | _, _, _ => Bool.false

#guard match oneShotArgs, oneShotFrame, oneShotResultSliceExpr with
  | .ok a, .ok f, .ok v =>
    match evalRegionOperand a f v with
    | .ok r => r.base == resultAddr 1 8 && r.extents == [4] && r.dtype == .bf16
    | .error _ => Bool.false
  | _, _, _ => Bool.false

-- All-peer replica mapping for `oneShotProgram`'s `mcast_buf` slice element `j = 2` (offset 10),
-- lowering via `Scale.Mem.lowerMultimem (.ldReduce .add)` to exact W1 replica loads.
#guard match oneShotArgs, oneShotFrame, oneShotMcastSliceExpr with
  | .ok a, .ok f, .ok v =>
    match evalRegionOperand a f v with
    | .ok r =>
      let cell := r.addrAt [2]
      match a.multimemArgs cell with
      | .ok pArgs =>
        pArgs.cells == [mcastAddr 0 10, mcastAddr 1 10] &&
        match Mem.lowerMultimem (.ldReduce .add) pArgs with
        | some (.lanes [[.access .load p0 .plain], [.access .load p1 .plain]]) =>
          p0 == mcastAddr 0 10 && p1 == mcastAddr 1 10
        | _ => Bool.false
      | .error _ => Bool.false
    | .error _ => Bool.false
  | _, _, _ => Bool.false

-- Negative control on `oneShotProgram`: `result` is rank-private (`isSymm resultReg = false`),
-- so peer mapping `result` to rank 0 MUST be rejected.
#guard match oneShotArgs, oneShotFrame, oneShotResultSliceExpr with
  | .ok a, .ok f, .ok v =>
    match evalRegionOperand a f v with
    | .ok r => (mapPeerRegion a r 0).toOption.isNone
    | .error _ => Bool.false
  | _, _, _ => Bool.false

-- Specialized `twoShotProgram` witness: evaluates `T.get_rank()` and `offset = local_rank * (16 // 2) + bx * 4`.
private def twoShotSpec : Except String Program :=
  twoShotProgram.bind [(`N, .integer 16), (`num_ranks, .integer 2),
    (`block_N, .integer 4), (`threads, .integer 32)]

private def twoShotArgs : Except String ScaleArgs := do
  let p ← twoShotSpec
  ScaleArgs.ofSpecializedKernel p 1 2 [1] [0, 0, 0] isSymm (support := supportConservative)

private def twoShotOffsetExpr : Value :=
  .binary .add
    (.binary .mul (.call `T.get_rank []) (.binary .floorDiv (.integer 16) (.integer 2)))
    (.binary .mul (.ident `bx) (.integer 4))

#guard match twoShotArgs with
  | .ok a =>
    match a.toExecFrame state2 with
    | .ok f =>
      match evalScaleExpr a f (.call `T.get_rank []), evalScaleInt a f twoShotOffsetExpr with
      | .ok (.integer 1), .ok 12 => Bool.true
      | _, _ => Bool.false
    | .error _ => Bool.false
  | .error _ => Bool.false

/-! ## 2. Admitted 2D TileScale kernel: strict `ofProgram`, 3D thread block, `address_of`, peer mapping -/

private def peerPut2DProgram : Program := tilescale {
  @tilelang.jit def peer_put_2d(
    X: T.Tensor((2, 4), "int32"),
    G: T.Tensor((2, 4), "int32"),
    Ready: T.Tensor((2,), "int32")
  ): {
    Out = T.empty([2], T.int32);
    with T.Kernel(2, threads=(8, 4, 2)) as bx: {
      rank = T.get_rank();
      world = T.get_num_ranks();
      tx = T.get_thread_binding(0);
      ty = T.get_thread_binding(dim=1);
      nx = T.get_thread_extent(dim=0);
      T.put_block(T.address_of(X[1, 0]), T.address_of(G[rank, 0]), 4, dst_pe=1 - rank);
      T.st(Ready[rank], 1, scope="sys", sem="release", dst_pe=1 - rank);
      T.wait_eq(Ready[1 - rank], 1, scope="sys", semantics="acquire")
    };
    return Out
  }
}

#guard peerPut2DProgram.accepted

private def peerSymm : RegionName → Bool
  | ⟨"G"⟩ | ⟨"Ready"⟩ => Bool.true
  | _ => Bool.false

-- Linear thread index 37 in an (8, 4, 2) block decomposes to [5, 0, 1], warp 1, lane 5.
#guard (ScaleArgs.coordOfLinear [8, 4, 2] 37).toOption == some [5, 0, 1]

private def put2DArgs : Except String ScaleArgs :=
  ScaleArgs.ofProgram peerPut2DProgram 1 2 [1] [5, 0, 1] peerSymm (support := supportConservative)

private def put2DFrame : Except String Expr.Frame := do
  let a ← put2DArgs
  a.toExecFrame state2

-- Verify all rank, thread, block, warp, lane, and plural tuple queries on `put2DArgs`.
#guard match put2DArgs, put2DFrame with
  | .ok a, .ok f =>
    ((evalScaleInt a f (.call `T.get_rank [])).toOption == some 1) &&
    ((evalScaleInt a f (.call `T.get_num_ranks [])).toOption == some 2) &&
    ((evalScaleInt a f (.call `T.get_thread_binding [])).toOption == some 5) &&
    ((evalScaleInt a f (.call `T.get_thread_binding [.pos (.integer 0)])).toOption == some 5) &&
    ((evalScaleInt a f (.call `T.get_thread_binding [.keyword `dim (.integer 1)])).toOption == some 0) &&
    ((evalScaleInt a f (.call `T.get_thread_binding [.pos (.integer 2)])).toOption == some 1) &&
    ((evalScaleInt a f (.call `T.get_thread_extent [.keyword `dim (.integer 0)])).toOption == some 8) &&
    ((evalScaleInt a f (.call `T.get_thread_extent [.pos (.integer 2)])).toOption == some 2) &&
    ((evalScaleInt a f (.call `T.get_block_binding [.pos (.integer 0)])).toOption == some 1) &&
    ((evalScaleInt a f (.call `T.get_block_extent [.pos (.integer 0)])).toOption == some 2) &&
    ((evalScaleInt a f (.call `T.get_lane_idx [])).toOption == some 5) &&
    ((evalScaleInt a f (.call `T.get_warp_idx [])).toOption == some 1) &&
    ((evalScaleInt a f (.call `T.get_warp_idx_sync [])).toOption == some 1) &&
    ((evalTupleQuery a `T.get_thread_bindings []).toOption == some [5, 0, 1]) &&
    ((evalTupleQuery a `T.get_thread_extents []).toOption == some [8, 4, 2]) &&
    ((evalTupleQuery a `T.get_block_bindings []).toOption == some [1]) &&
    ((evalTupleQuery a `T.get_block_extents []).toOption == some [2])
  | _, _ => Bool.false

-- Verify 2D `T.address_of` with embedded `T.get_rank()` and row-major flat offset:
-- `G` has shape (2, 4), so `G[T.get_rank(), 2]` on rank 1 resolves to offset `1 * 4 + 2 = 6`.
private def addrGExpr : Value :=
  .call `T.address_of [.pos (.index `G [.atIndex (.call `T.get_rank []), .atIndex (.integer 2)])]

private def addrXRowExpr : Value :=
  .call `T.address_of [.pos (.index `X [.atIndex (.integer 1), .atIndex (.integer 0)])]

private def addrGRowExpr : Value :=
  .call `T.address_of [.pos (.index `G [.atIndex (.call `T.get_rank []), .atIndex (.integer 0)])]

#guard match put2DArgs, put2DFrame with
  | .ok a, .ok f =>
    (evalAddressOf a f addrGExpr).toOption == some ⟨.global 1, ⟨"G"⟩, 6⟩ &&
    (evalAddressOf a f addrGExpr >>= fun p => mapPeerAddr a p 0).toOption == some ⟨.global 0, ⟨"G"⟩, 6⟩ &&
    (evalAddressOf a f addrGExpr >>= fun p => mapPeerAddr a p 1).toOption == some ⟨.global 1, ⟨"G"⟩, 6⟩
  | _, _ => Bool.false

-- Verify contiguous 4-element `T.put_block` lowering via `evalAddressRange` + `putArgs` + `Scale.Comm`.
#guard match put2DArgs, put2DFrame with
  | .ok a, .ok f =>
    match evalAddressRange a f addrXRowExpr 4, evalAddressRange a f addrGRowExpr 4,
          evalPeerOperand a f (.binary .sub (.integer 1) (.call `T.get_rank [])) with
    | .ok srcCells, .ok dstCells, .ok peer =>
      match a.putArgs srcCells dstCells (some peer) with
      | .ok pArgs =>
        peer == 0 &&
        pArgs.src == [⟨.global 1, ⟨"X"⟩, 4⟩, ⟨.global 1, ⟨"X"⟩, 5⟩,
                      ⟨.global 1, ⟨"X"⟩, 6⟩, ⟨.global 1, ⟨"X"⟩, 7⟩] &&
        pArgs.dst == [⟨.global 0, ⟨"G"⟩, 4⟩, ⟨.global 0, ⟨"G"⟩, 5⟩,
                      ⟨.global 0, ⟨"G"⟩, 6⟩, ⟨.global 0, ⟨"G"⟩, 7⟩] &&
        (Rows.TileScale.«put_block».instantiate pArgs).isSome
      | .error _ => Bool.false
    | _, _, _ => Bool.false
  | _, _ => Bool.false

-- Verify local PE `dst_pe = -1` works on non-symmetric local buffer `X` without remapping.
#guard match put2DArgs, put2DFrame with
  | .ok a, .ok f =>
    match evalAddressOf a f addrXRowExpr with
    | .ok p =>
      (resolvePeAddr a p (some (-1))).toOption == some p &&
      (resolvePeAddr a p none).toOption == some p
    | .error _ => Bool.false
  | _, _ => Bool.false

-- Verify `T.st(Ready[rank], 1, scope="sys", sem="release", dst_pe=0)` and `T.wait_eq` lowering.
#guard match put2DArgs with
  | .ok a =>
    let localFlag : Addr := ⟨.global 1, ⟨"Ready"⟩, 1⟩
    let waitFlag : Addr := ⟨.global 1, ⟨"Ready"⟩, 0⟩
    match a.memArgs localFlag (some 0), a.waitArgs waitFlag 1 none with
    | .ok stArgs, .ok wArgs =>
      let stOk := match Mem.lower .tileScale71e7145 .st "sys" "release" stArgs with
        | some (.lanes [[.access .store dst (.atomic .sys .release)]]) =>
          dst == ⟨.global 0, ⟨"Ready"⟩, 1⟩
        | _ => Bool.false
      let waitOk := match Comm.lowerWait .eq "sys" "acquire" wArgs with
        | some (.events [.wait (.word dst) .eq 1 (.atomic .sys .acquire)]) =>
          dst == ⟨.global 1, ⟨"Ready"⟩, 0⟩
        | _ => Bool.false
      stOk && waitOk
    | _, _ => Bool.false
  | .error _ => Bool.false

/-! ## 3. Committed negative / rejection tests -/

-- Peer mapping negatives:
-- (a) out-of-range peer rank (`dstRank >= numRanks`),
-- (b) non-symmetric global buffer (`X`),
-- (c) `.shared` / `.fragment` / `.local` spaces,
-- (d) wrong local rank (`.global 0` on rank 1),
-- (e) invalid negative PE (`-2`).
#guard match put2DArgs with
  | .ok a =>
    let symmG : Addr := ⟨.global 1, ⟨"G"⟩, 0⟩
    let nonSymmX : Addr := ⟨.global 1, ⟨"X"⟩, 0⟩
    let sharedBuf : Addr := ⟨.shared a.cta, ⟨"G"⟩, 0⟩
    let fragBuf : Addr := ⟨.fragment a.cta, ⟨"G"⟩, 0⟩
    let localBuf : Addr := ⟨.local a.cta 0, ⟨"G"⟩, 0⟩
    let otherRank : Addr := ⟨.global 0, ⟨"G"⟩, 0⟩
    (mapPeerAddr a symmG 2).toOption.isNone &&
    (mapPeerAddr a symmG 99).toOption.isNone &&
    (mapPeerAddr a nonSymmX 0).toOption.isNone &&
    (mapPeerAddr a sharedBuf 0).toOption.isNone &&
    (mapPeerAddr a fragBuf 0).toOption.isNone &&
    (mapPeerAddr a localBuf 0).toOption.isNone &&
    (mapPeerAddr a otherRank 0).toOption.isNone &&
    (resolvePeAddr a symmG (some (-2))).toOption.isNone
  | .error _ => Bool.false

-- `address_of` negatives:
-- (a) out-of-bounds row (`G[2, 0]`),
-- (b) negative index (`G[-1, 0]`),
-- (c) rank mismatch (`G[0]` on 2D `G`),
-- (d) slice inside `address_of` (`G[0:1, 0]`),
-- (e) bare identifier (`T.address_of(G)`),
-- (f) non-buffer variable (`T.address_of(bx[0])`),
-- (g) contiguous range extending past buffer end (`count = 5` from offset `4` in 8-element `G`).
#guard match put2DArgs, put2DFrame with
  | .ok a, .ok f =>
    (evalAddressOf a f (.call `T.address_of [.pos (.index `G [.atIndex (.integer 2), .atIndex (.integer 0)])])).toOption.isNone &&
    (evalAddressOf a f (.call `T.address_of [.pos (.index `G [.atIndex (.neg (.integer 1)), .atIndex (.integer 0)])])).toOption.isNone &&
    (evalAddressOf a f (.call `T.address_of [.pos (.index `G [.atIndex (.integer 0)])])).toOption.isNone &&
    (evalAddressOf a f (.call `T.address_of [.pos (.index `G [.slice (some (.integer 0)) (some (.integer 1)), .atIndex (.integer 0)])])).toOption.isNone &&
    (evalAddressOf a f (.call `T.address_of [.pos (.ident `G)])).toOption.isNone &&
    (evalAddressOf a f (.call `T.address_of [.pos (.index `bx [.atIndex (.integer 0)])])).toOption.isNone &&
    (evalAddressRange a f addrGRowExpr 5).toOption.isNone
  | _, _ => Bool.false

-- Query & `ScaleArgs` validation negatives:
-- (a) invalid thread axis (`dim = 3`, `dim = -1`),
-- (b) extra argument to `T.get_rank(0)` and `T.get_lane_idx(0)`,
-- (c) `ScaleArgs.toExecFrame` rejects `DistState.numRanks` mismatch,
-- (d) `ScaleArgs.ofProgram` rejects out-of-range rank (`rank = 2` for `numRanks = 2`),
-- (e) `ScaleArgs.ofProgram` rejects out-of-range thread coordinate (`[8, 0, 0]` in `[8, 4, 2]`).
#guard match put2DArgs, put2DFrame with
  | .ok a, .ok f =>
    (evalScaleExpr a f (.call `T.get_thread_binding [.pos (.integer 3)])).toOption.isNone &&
    (evalScaleExpr a f (.call `T.get_thread_binding [.pos (.neg (.integer 1))])).toOption.isNone &&
    (evalScaleExpr a f (.call `T.get_rank [.pos (.integer 0)])).toOption.isNone &&
    (evalScaleExpr a f (.call `T.get_lane_idx [.pos (.integer 0)])).toOption.isNone &&
    (a.toExecFrame (DistState.single default)).toOption.isNone &&
    (ScaleArgs.ofProgram peerPut2DProgram 2 2 [0] [0, 0, 0] peerSymm (support := supportConservative)).toOption.isNone &&
    (ScaleArgs.ofProgram peerPut2DProgram 0 2 [0] [8, 0, 0] peerSymm (support := supportConservative)).toOption.isNone
  | _, _ => Bool.false

-- #2804 P11. A lowering name as a grid binder is refused with its own message, at every
-- position of a lowering name (`SyncCut.phaseName`, `BlocksCut.keyName`, `PutVecCut.cellName`);
-- the same launch with the ordinary binder `bx` is still admitted.
private def binderLaunch (b : Name) : Exec.Launch :=
  { grid := [4], binders := [b], tensors := [], allocs := [], body := [] }

private def binderArgs (b : Name) : Except String ScaleArgs :=
  ScaleArgs.fromLaunch (binderLaunch b) 0 1 ⟨0, [0]⟩ [32, 1, 1] [0, 0, 0] (fun _ => Bool.false)
    (support := supportConservative)

#guard (binderArgs `bx).toOption.isSome
#guard match binderArgs SyncCut.phaseName with
  | .error e => e == "grid binder uses a reserved internal name"
  | .ok _ => Bool.false
#guard (binderArgs (.str `x "#rendezvous_key")).toOption.isNone
#guard (binderArgs (.num (.str `x "#put_warp_cell") 0)).toOption.isNone
#guard match oneShotArgs with
  | .ok a => a.valid && !({ a with binders := [SyncCut.phaseName] }).valid
  | .error _ => Bool.false

example (threads : Agent → Option ScaleArgs)
    (hv : ∀ x : ScaleArgs, threads x.threadAgent = some x → x.valid = Bool.true) (x : ScaleArgs)
    (hx : threads x.threadAgent = some x) : SyncCut.phaseName ∉ x.binders :=
  noReservedBinder_of_valid hv x hx

-- Universally quantified proof witness of `mapPeerRegion_select_comm`.
example (a : ScaleArgs) (r r' : Expr.Region) (h : mapPeerRegion a r 0 = .ok r') :
    (r.select [.point 1, .range (some 0) (some 4)] >>= fun s => mapPeerRegion a s 0) =
      r'.select [.point 1, .range (some 0) (some 4)] :=
  mapPeerRegion_select_comm h [.point 1, .range (some 0) (some 4)]

/-! ## 4. Axiom and trust-assumption audits -/

#axiomsClean ScaleArgs.valid_iff
#axiomsClean ScaleArgs.not_mem_binders_of_reserved
#axiomsClean noReservedBinder_of_valid
#axiomsClean ScaleArgs.laneIdx_lt_warpSize
#axiomsClean ScaleArgs.warpIdx_mul_add_laneIdx
#axiomsClean ScaleArgs.linearThreadIdx_lt_prod
#axiomsClean ScaleArgs.coordOfLinear_spec
#axiomsClean ScaleArgs.toExecFrame_spec
#axiomsClean ScaleArgs.toExecFrame_lookup_binder
#axiomsClean ScaleArgs.toExecFrame_lookup_tensor
#axiomsClean ScaleArgs.ofProgramCore_valid
#axiomsClean ScaleArgs.fromLaunch_valid
#axiomsClean evalScaleExpr_eq_eval_of_pure
#axiomsClean eval_memory_indep
#axiomsClean evalScaleExpr_memory_indep
#axiomsClean evalScaleExpr_get_rank
#axiomsClean evalScaleExpr_get_num_ranks
#axiomsClean evalScaleExpr_get_thread_binding
#axiomsClean evalScaleExpr_get_thread_binding_default
#axiomsClean evalScaleExpr_get_thread_extent
#axiomsClean evalScaleExpr_get_block_binding
#axiomsClean evalScaleExpr_get_lane_idx
#axiomsClean evalScaleExpr_get_warp_idx
#axiomsClean evalQueryNat_invalid_thread_axis
#axiomsClean evalScaleExpr_get_rank_rejects_arg
#axiomsClean evalAddressOfWithRegion_spec
#axiomsClean offsetOf_denseAxes_lt
#axiomsClean offsetOf_denseAxes_inj
#axiomsClean addrAt_dense_inj
#axiomsClean evalAddressOf_rejects_ident
#axiomsClean evalAddressOf_rejects_slice
#axiomsClean evalAddressOf_rejects_nonBuffer
#axiomsClean denseCellRange_spec
#axiomsClean mapPeerAddr_eq_ok_iff
#axiomsClean mapPeerAddr_eq_symmAt
#axiomsClean mapPeerAddr_self
#axiomsClean mapPeerAddr_preserves
#axiomsClean mapPeerAddr_oob_err
#axiomsClean mapPeerAddr_nonSymm_err
#axiomsClean mapPeerAddr_nonGlobal_err
#axiomsClean mapPeerAddr_wrongLocalRank_err
#axiomsClean mapPeerRegion_eq_ok_iff
#axiomsClean mapPeerRegion_self
#axiomsClean mapPeerRegion_preserves
#axiomsClean mapPeerRegion_addrAt
#axiomsClean mapPeerRegion_addrs
#axiomsClean mapPeerRegion_select_comm
#axiomsClean resolvePeAddr_negOne
#axiomsClean resolvePeAddr_none
#axiomsClean resolvePeAddr_nonneg
#axiomsClean resolvePeAddr_invalid_neg
#axiomsClean mapAllPeersAddr_spec
#axiomsClean ScaleArgs.waitArgs_lowerWait
#axiomsClean ScaleArgs.putArgs_copy_lane
#axiomsClean ScaleArgs.memArgs_lower_st_sys_release
#axiomsClean ScaleArgs.memArgs_lower_ld_sys_acquire
#axiomsClean ScaleArgs.memArgs_lower_atomAdd_sys
#axiomsClean ScaleArgs.multimemArgs_lower

/--
info: Trust assumptions used by ScaleArgs.toExecFrame_lookup_binder:
  none
-/
#guard_msgs in #print_trust_assumptions ScaleArgs.toExecFrame_lookup_binder
/--
info: Trust assumptions used by ScaleArgs.toExecFrame_lookup_tensor:
  none
-/
#guard_msgs in #print_trust_assumptions ScaleArgs.toExecFrame_lookup_tensor
/--
info: Trust assumptions used by evalScaleExpr_eq_eval_of_pure:
  none
-/
#guard_msgs in #print_trust_assumptions evalScaleExpr_eq_eval_of_pure
/--
info: Trust assumptions used by evalScaleExpr_memory_indep:
  none
-/
#guard_msgs in #print_trust_assumptions evalScaleExpr_memory_indep
/--
info: Trust assumptions used by evalAddressOfWithRegion_spec:
  none
-/
#guard_msgs in #print_trust_assumptions evalAddressOfWithRegion_spec
/--
info: Trust assumptions used by addrAt_dense_inj:
  none
-/
#guard_msgs in #print_trust_assumptions addrAt_dense_inj
/--
info: Trust assumptions used by mapPeerAddr_eq_symmAt:
  none
-/
#guard_msgs in #print_trust_assumptions mapPeerAddr_eq_symmAt
/--
info: Trust assumptions used by mapPeerRegion_select_comm:
  none
-/
#guard_msgs in #print_trust_assumptions mapPeerRegion_select_comm
/--
info: Trust assumptions used by ScaleArgs.waitArgs_lowerWait:
  none
-/
#guard_msgs in #print_trust_assumptions ScaleArgs.waitArgs_lowerWait
/--
info: Trust assumptions used by ScaleArgs.putArgs_copy_lane:
  none
-/
#guard_msgs in #print_trust_assumptions ScaleArgs.putArgs_copy_lane
/--
info: Trust assumptions used by ScaleArgs.memArgs_lower_st_sys_release:
  none
-/
#guard_msgs in #print_trust_assumptions ScaleArgs.memArgs_lower_st_sys_release
/--
info: Trust assumptions used by ScaleArgs.multimemArgs_lower:
  none
-/
#guard_msgs in #print_trust_assumptions ScaleArgs.multimemArgs_lower

/-! ## #2804 P18: kernel-reducible storage labels in `ScaleArgs.execContext` -/

private def paramName : Parameter → Name
  | .required n => n
  | .optional n _ => n
  | .tensor n _ _ => n
  | .scalar n _ => n

private def programIdents (p : Program) : List Name :=
  let fromDef := match p.definition with
    | .direct pf => pf.name :: pf.params.map paramName ++ Params.statementsNames pf.body
    | .factory f _ pf _ =>
      f.name :: f.params.map paramName ++ Params.statementsNames f.body ++
      pf.name :: pf.params.map paramName ++ Params.statementsNames pf.body
  let fromAllocs := match p.threadBody with
    | .ok b => b.allocs.map Allocation.name ++ Params.statementsNames b.code
    | .error _ => []
  (fromDef ++ fromAllocs).eraseDups

private def deepEPPrograms : List Program :=
  [VeriTile.Bench.References.GetDispatchLayout.program,
   VeriTile.Bench.References.NotifyDispatchPatched.programP1,
   VeriTile.Bench.References.CachedNotifyDispatchPatched.program,
   VeriTile.Bench.References.DispatchPatched.programP1P2,
   VeriTile.Bench.References.CachedDispatchPatched.programP1,
   VeriTile.Bench.References.CachedNotifyCombinePatched.program,
   VeriTile.Bench.References.CombinePatched.programP1]

private def allDeepEPIdents : List Name :=
  (deepEPPrograms.flatMap programIdents).eraseDups

private def p18Dense (region : String) (shape : List Nat) : Expr.Scalar :=
  .region { base := ⟨.global 0, ⟨region⟩, 0⟩, axes := Expr.denseAxes shape, dtype := .int }

private def p18Allocs : List Allocation :=
  [⟨`current_head, .var (.string "int32") none⟩]

private def p18Args : ScaleArgs where
  rank := 0
  numRanks := 1
  cta := ⟨0, [1]⟩
  grid := [2]
  binders := [`bx]
  threads := [128, 1, 1]
  threadCoord := [0, 0, 0]
  tensors := [(`send_head, p18Dense "send_head" [1, 1])]
  allocs := p18Allocs
  support := supportConservative

-- Label-unchanged check for every identifier across all seven generated DeepEP launches (K22–K28).
#guard allDeepEPIdents.length > 100
#guard allDeepEPIdents.all fun n => n.toString (escape := Bool.false) == n.toString
#guard allDeepEPIdents.all fun n => p18Args.execContext.storage n == n.toString

-- `Exec.Context`'s default `storage` is unchanged (`fun n => n.toString`).
theorem p18_execContext_default_unchanged (n : Name) :
    ({ mode := .tileLang, rounding := .triv, support := supportConservative,
       allocs := [], cta := ⟨0, [0]⟩ } : Exec.Context).storage n =
      n.toString := rfl

theorem p18_scaleArgs_execContext_storage (a : ScaleArgs) (n : Name) :
    a.execContext.storage n = n.toString (escape := Bool.false) := rfl

/-- K27 `M = 1` (`DC:52`–`DC:56`) shaped loop: allocates `current_head` (creating a local region
whose label comes from `p18Args.worker.storage`), enters a 1-iteration negative-step `T.serial`
loop (`token_idx_tail = 0`), binds a loop-local variable (`token_idx`), and hits a `T.ld` site so
`Unroll.scopeStop` compares `g'.names = g.names` including `current_head`'s region label. -/
private def p18K27M1Body : List Statement :=
  [.assign (.variable `current_head) (.call `T.alloc_var [.pos (.string "int32")]),
   .assign (.index `current_head [.atIndex (.integer 0)]) (.integer 0),
   .loop [`token_idx_tail] `T.serial [.pos (.integer 0), .pos (.neg (.integer 1)), .pos (.neg (.integer 32))]
     [.assign (.variable `token_idx) (.ident `token_idx_tail),
      .invoke `T.ld [.pos (.index `send_head [.atIndex (.ident `token_idx), .atIndex (.integer 0)]),
        .pos (.index `current_head [.atIndex (.integer 0)]), .keyword `nc (.boolean Bool.true)]]]

private def p18State : DistState :=
  ⟨1, fun _ => MemCell.of .int (0 : Int), (DistState.single default).context⟩

private def p18IsErr {α : Type} : Except String α → Bool
  | .error _ => Bool.true
  | .ok _ => Bool.false

private def p18Start : Except String Cursor :=
  p18Args.initialCursor p18State p18K27M1Body []

private noncomputable def p18Walk : Except String (Expr.Frame × List Statement) := do
  let p ← p18Start
  (Unroll.walk p18Args.worker p18Args.signalRegion p).run (p.frame p18State)

/-- Directly on `p18Args.worker` (using `ScaleArgs.execContext`, with no `workerFix` override),
the K27 `M = 1` walk through `Unroll.scopeStop` reduces in the kernel. -/
theorem p18_k27_m1_walk_reduces : p18IsErr p18Walk = Bool.false := by
  unfold p18Walk
  decide +kernel

-- K22 storage premises (`hstX` / `hstE` / `hstR`, #2597 comment 8104945378): on every `ScaleArgs`,
-- the worker's storage label of a literal K22 buffer name now reduces to its string literal by `rfl`.
theorem p18_k22_storage_expert (a : ScaleArgs) :
    a.worker.storage `tokens_per_expert_per_thread = "tokens_per_expert_per_thread" := rfl

theorem p18_k22_storage_rank (a : ScaleArgs) :
    a.worker.storage `tokens_per_rank_per_thread = "tokens_per_rank_per_thread" := rfl

theorem p18_k22_storage_is_in_rank (a : ScaleArgs) :
    a.worker.storage `is_in_rank = "is_in_rank" := rfl

/-! ## #2804 P18 follow-up: fail-closed refusal of non-identifier storage names -/

private def allocWithName (n : Name) : Allocation := ⟨n, .var (.string "int32") none⟩

private def warpExchName : Name := Name.mkSimple "#warp_exchange"

-- Accepted names: plain identifiers, hierarchical plain identifiers, and reserved `#`-prefixed
-- lowering names.
#guard isStorageIdentName `tokens_per_expert_per_thread
#guard isStorageIdentName `a.b
#guard isStorageIdentName warpExchName
#guard ({ p18Args with allocs := [allocWithName `tokens_per_expert_per_thread,
  allocWithName warpExchName] }).execContextChecked.isOk
#guard (({ p18Args with allocs := [allocWithName `tokens_per_expert_per_thread,
  allocWithName warpExchName] }).initialCursor p18State [] []).isOk

-- Refused names (both collision classes from #2989 review 8110483524, plus `.anonymous` and `-`):
-- `«a.b»` (component containing `.`), `Name.mkStr `x "1"` (digit-starting string component),
-- `Name.mkNum `x 1` (numeric component), `.anonymous`, and `«a-b»`.
private def badDotName : Name := Name.mkStr .anonymous "a.b"
private def badDigitStrName : Name := Name.mkStr `x "1"
private def badNumName : Name := Name.mkNum `x 1
private def badDashName : Name := Name.mkStr .anonymous "a-b"

#guard !isStorageIdentName badDotName
#guard !isStorageIdentName badDigitStrName
#guard !isStorageIdentName badNumName
#guard !isStorageIdentName .anonymous
#guard !isStorageIdentName badDashName

private def isInvalidStorageErr {α : Type} : Except String α → Bool
  | .error e => e == invalidStorageNameRefusal
  | .ok _ => Bool.false

#guard isInvalidStorageErr ({ p18Args with allocs := [allocWithName badDotName] }).execContextChecked
#guard isInvalidStorageErr ({ p18Args with allocs := [allocWithName badDigitStrName] }).execContextChecked
#guard isInvalidStorageErr ({ p18Args with allocs := [allocWithName badNumName] }).execContextChecked
#guard isInvalidStorageErr (({ p18Args with allocs := [allocWithName badDotName] }).initialCursor p18State [] [])
#guard isInvalidStorageErr (({ p18Args with allocs := [allocWithName badDigitStrName] }).initialCursor p18State [] [])
#guard isInvalidStorageErr (({ p18Args with allocs := [allocWithName badNumName] }).initialCursor p18State [] [])

#axiomsClean storageLabel_injective
#axiomsClean p18_execContext_default_unchanged
#axiomsClean p18_scaleArgs_execContext_storage
#axiomsClean p18_k27_m1_walk_reduces
#axiomsClean p18_k22_storage_expert
#axiomsClean p18_k22_storage_rank
#axiomsClean p18_k22_storage_is_in_rank
#print axioms storageLabel_injective
#print axioms p18_k27_m1_walk_reduces
#print axioms p18_k22_storage_expert

end VeriTile.Tests.TileScaleArgs
