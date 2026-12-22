-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/reduce_scatter.py:471-490 (adapted in bench/dist/tutorials/T08/reduce_scatter_mesh_put_fixed.py)
-- Licence: MIT
-- Changes: transcribed to Lean; repaired intra-node peer scatter kernel `kernel_intra_node_p2p_put` from `reduce_scatter_mesh_put_fixed.py` replacing RS:573 cudaMemcpyAsync with same-stream NVSHMEM putmem_block (issue #2621).
import bench.dist.tutorials.T08.K20
import bench.dist.tutorials.T06.Proofs.Nodes.PacketEmission

/-! #2621 (owner list 73 item 5, option (ii)).
Repaired intra-node scatter kernel `kernel_intra_node_p2p_put` in
`reduce_scatter_mesh_put_fixed.py`, replacing the peer `cudaMemcpyAsync` at
`RS:573–579` with a same-stream NVSHMEM `libshmem_device.putmem_block`.

The repaired variant differs from the pinned upstream `reduce_scatter.py`
(`7908e4ea`) in three places instead of two:
1. context initialization zero-fills both signal halves before the team barrier
   (`RS:167`);
2. same-stream device acquire `wait_for_gemm_shard` replaces host
   `_wait_eq_cuda` before each full-mesh scatter step (`RS:570`);
3. same-stream NVSHMEM put `kernel_intra_node_p2p_put` (with rank-local
   `.copy_()` on the self iteration `i == local_world_size - 1`) replaces
   `cudart.cudaMemcpyAsync` at `RS:573–579`.

This module quotes `kernel_intra_node_p2p_put` verbatim, proves symbolically
for all `N`, `L`, `r : Fin (N * L)`, `i : Fin (L - 1)`, and `rows × cols` that
each remote intra-node scatter iteration lowers to the corresponding blocking
NVSHMEM put packet (`intra_emitted_general`), and proves via the explicit
relabelling `relabelTransfer` (mapping `.global r ↦ .global (transposeRank r)`,
`"input_intra" ↦ "rs_per_node"`, `"scatter" ↦ "p2p"`, and sender agent +
`.delivered` bump accordingly) that `relabelTransfer N L (intraPacket r i size)`
equals `T06.Nodes.packet (N := L) (L := N) (transposeRank r) i size`
(`relabelTransfer_intraPacket`). -/

namespace VeriTile.Bench.T08.K20Repaired
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.Constexpr
open scoped VeriTile.Dist.Frontend.TritonDist
open private args set from bench.dist.tutorials.T06.TransferHandoff
open private localCell lowerCopy isBlock from VeriTile.Dist.Frontend.TritonDist.Shmem

set_option maxRecDepth 30000
set_option maxHeartbeats 3200000

def intraSignature : CallSignature where
  pointers := [("input", .bf16), ("output", .bf16)]
  scalars := [("offset", .integer), ("local_world_size", .integer),
    ("M_per_rank", .integer), ("N", .integer)]
  constexpr := []

/-- Repaired intra-node peer scatter kernel `kernel_intra_node_p2p_put` in
`reduce_scatter_mesh_put_fixed.py`, launched at `RS:573` on the RS stream for
each peer offset `0 ≤ i < local_world_size - 1`. -/
def kernel_intra_node_p2p_put (input output : RegionName) : Body :=
  with_triton_signature intraSignature in triton {
  rank = dl.rank()
  node_id = rank // local_world_size
  local_rank = rank % local_world_size
  nelem_per_rank = M_per_rank * N

  remote_local_rank = (offset + 1 + local_rank) % local_world_size
  remote_rank = remote_local_rank + node_id * local_world_size
  elem_size = tl.constexpr(input.dtype.element_ty.primitive_bitwidth) // 8
  libshmem_device.putmem_block(
      output + local_rank * nelem_per_rank,
      input + remote_local_rank * nelem_per_rank,
      nelem_per_rank * elem_size,
      remote_rank,
  )
}

theorem intraSignature_eq_k20 : intraSignature = K20.signature := rfl

section Symbolic
variable {N L : Nat}

/-- Rank-transpose bijection exchanging `(node_id, local_rank)` in `Fin (N * L)`
with `(local_rank, node_id)` in `Fin (L * N)`, aligning intra-node peer routing
on `N` nodes of `L` ranks with `T06.Nodes` routing on `L` groups of `N` ranks. -/
def transposeRank (r : Fin (N * L)) : Fin (L * N) :=
  T06.Nodes.rankAt (N := L) (L := N) (T06.Nodes.localRank r) (T06.Nodes.node r)

theorem node_transposeRank (r : Fin (N * L)) :
    T06.Nodes.node (transposeRank r) = T06.Nodes.localRank r :=
  T06.Nodes.node_rankAt _ _

theorem localRank_transposeRank (r : Fin (N * L)) :
    T06.Nodes.localRank (transposeRank r) = T06.Nodes.node r :=
  T06.Nodes.localRank_rankAt _ _

theorem transposeRank_involutive (r : Fin (N * L)) :
    transposeRank (transposeRank r) = r := by
  simp only [transposeRank, T06.Nodes.localRank_rankAt, T06.Nodes.node_rankAt]
  exact T06.Nodes.rankAt_node_localRank r

/-- Intra-node peer on the same node at cyclic local-rank offset `i : Fin (L - 1)`. -/
def intraPeer (r : Fin (N * L)) (i : Fin (L - 1)) : Fin (N * L) :=
  T06.Nodes.rankAt (T06.Nodes.node r) (T06.Nodes.remote (T06.Nodes.localRank r) i)

theorem intraPeer_val (r : Fin (N * L)) (i : Fin (L - 1)) :
    (intraPeer r i).val =
      (i.val + 1 + r.val % L) % L + (r.val / L) * L := by
  simp only [intraPeer, T06.Nodes.rankAt, finProdFinEquiv, Equiv.coe_fn_mk,
    T06.Nodes.node_val, T06.Nodes.remote, T06.Nodes.localRank_val]
  rw [Nat.mul_comm L (r.val / L)]

theorem intraPeer_node (r : Fin (N * L)) (i : Fin (L - 1)) :
    T06.Nodes.node (intraPeer r i) = T06.Nodes.node r :=
  T06.Nodes.node_rankAt _ _

theorem intraPeer_localRank (r : Fin (N * L)) (i : Fin (L - 1)) :
    T06.Nodes.localRank (intraPeer r i) = T06.Nodes.remote (T06.Nodes.localRank r) i :=
  T06.Nodes.localRank_rankAt _ _

/-- Intra-node peer routing agrees with `T06.Nodes.peer (N := L) (L := N)` under
the rank-transpose bijection `transposeRank`. -/
theorem transposeRank_intraPeer (r : Fin (N * L)) (i : Fin (L - 1)) :
    transposeRank (intraPeer r i) = T06.Nodes.peer (N := L) (L := N) (transposeRank r) i := by
  simp only [transposeRank, T06.Nodes.peer, T06.Nodes.onNode, intraPeer_localRank,
    intraPeer_node, T06.Nodes.rankAt, Equiv.symm_apply_apply]
  congr 1
  exact Prod.ext (congrArg (T06.Nodes.remote · i)
    (T06.Nodes.node_rankAt (T06.Nodes.localRank r) (T06.Nodes.node r)).symm) rfl

def intraSender (r : Fin (N * L)) : Agent := .cta ⟨r, [0]⟩

def intraSource (r : Fin (N * L)) (i : Fin (L - 1)) (size j : Nat) : Addr :=
  ⟨.global r, "input_intra", (T06.Nodes.remote (T06.Nodes.localRank r) i).val * size + j⟩

def intraDest (r : Fin (N * L)) (i : Fin (L - 1)) (size j : Nat) : Addr :=
  ⟨.global (intraPeer r i), "scatter", (T06.Nodes.localRank r).val * size + j⟩

def intraFinished (r : Fin (N * L)) : Bump :=
  ⟨.delivered (intraSender r), .add, 1, .shmem .release⟩

def intraPacket (r : Fin (N * L)) (i : Fin (L - 1)) (size : Nat) : Transfer :=
  ⟨(List.range size).map (intraSource r i size),
   (List.range size).map (intraDest r i size),
   Bool.false, some (intraFinished r)⟩

/-- Rank-transpose relabelling on raw rank indices (`r < N * L ↦ (transposeRank r).val`). -/
def relabelRank (N L : Nat) (rk : Rank) : Rank :=
  if h : rk < N * L then (transposeRank (N := N) (L := L) ⟨rk, h⟩).val else rk

/-- Region-name relabelling mapping physical intra-node scatter regions (`"input_intra"`,
`"scatter"`) to the `T06.Nodes` grid regions (`"rs_per_node"`, `"p2p"`). -/
def relabelRegion (name : RegionName) : RegionName :=
  if name = "input_intra" then "rs_per_node"
  else if name = "scatter" then "p2p"
  else name

/-- Address relabelling mapping `.global rk` via `relabelRank N L` and region names via
`relabelRegion` (leaving non-global spaces unchanged). -/
def relabelAddr (N L : Nat) (a : Addr) : Addr :=
  match a.space with
  | .global rk => ⟨.global (relabelRank N L rk), relabelRegion a.region, a.offset⟩
  | _ => a

/-- Agent relabelling applying `relabelRank N L` to the agent's rank. -/
def relabelAgent (N L : Nat) : Agent → Agent
  | .rank rk => .rank (relabelRank N L rk)
  | .cta ⟨rk, pid⟩ => .cta ⟨relabelRank N L rk, pid⟩
  | .group ⟨rk, pid⟩ g => .group ⟨relabelRank N L rk, pid⟩ g
  | .thread ⟨rk, pid⟩ w t => .thread ⟨relabelRank N L rk, pid⟩ w t

/-- Counter relabelling applying `relabelAgent N L` to `.delivered` counters. -/
def relabelCounter (N L : Nat) : Counter → Counter
  | .delivered a => .delivered (relabelAgent N L a)
  | c => c

/-- Completion-bump relabelling applying `relabelCounter N L`. -/
def relabelBump (N L : Nat) (b : Bump) : Bump :=
  { b with counter := relabelCounter N L b.counter }

/-- Transfer relabelling connecting the quoted `kernel_intra_node_p2p_put` packet
`intraPacket r i size` to `T06.Nodes.packet (N := L) (L := N) (transposeRank r) i size`. -/
def relabelTransfer (N L : Nat) (t : Transfer) : Transfer :=
  { src := t.src.map (relabelAddr N L)
    dst := t.dst.map (relabelAddr N L)
    nbi := t.nbi
    completion := t.completion.map (relabelBump N L) }

theorem relabelRank_fin (r : Fin (N * L)) :
    relabelRank N L r.val = (transposeRank r).val := by
  simp [relabelRank, r.isLt]

theorem relabelAgent_intraSender (r : Fin (N * L)) :
    relabelAgent N L (intraSender r) = T06.Nodes.sender (N := L) (L := N) (transposeRank r) := by
  simp [relabelAgent, intraSender, T06.Nodes.sender, relabelRank_fin]

theorem relabelBump_intraFinished (r : Fin (N * L)) :
    relabelBump N L (intraFinished r) = T06.Nodes.finished (N := L) (L := N) (transposeRank r) := by
  simp [relabelBump, relabelCounter, intraFinished, T06.Nodes.finished, relabelAgent_intraSender]

theorem relabelAddr_intraSource (r : Fin (N * L)) (i : Fin (L - 1)) (size j : Nat) :
    relabelAddr N L (intraSource r i size j) =
      T06.Nodes.source (N := L) (L := N) (transposeRank r) i size j := by
  simp [relabelAddr, relabelRegion, intraSource, T06.Nodes.source, relabelRank_fin,
    node_transposeRank]

theorem relabelAddr_intraDest (r : Fin (N * L)) (i : Fin (L - 1)) (size j : Nat) :
    relabelAddr N L (intraDest r i size j) =
      T06.Nodes.dest (N := L) (L := N) (transposeRank r) i size j := by
  simp [relabelAddr, relabelRegion, intraDest, T06.Nodes.dest, relabelRank_fin,
    transposeRank_intraPeer, node_transposeRank]

/-- Under the explicit rank-transpose and region-renaming map `relabelTransfer N L`,
the blocking NVSHMEM put packet emitted by the quoted `kernel_intra_node_p2p_put` equals
the sender transfer `T06.Nodes.packet (N := L) (L := N) (transposeRank r) i size` of the
`T06.Nodes.Grid.launch L N` model on which the order and S4 proofs run. -/
theorem relabelTransfer_intraPacket (r : Fin (N * L)) (i : Fin (L - 1)) (size : Nat) :
    relabelTransfer N L (intraPacket r i size) =
      T06.Nodes.packet (N := L) (L := N) (transposeRank r) i size := by
  simp only [relabelTransfer, intraPacket, T06.Nodes.packet, List.map_map, Option.map_some]
  congr 1
  · apply List.map_congr_left
    intro j _
    exact relabelAddr_intraSource r i size j
  · apply List.map_congr_left
    intro j _
    exact relabelAddr_intraDest r i size j
  · exact congrArg some (relabelBump_intraFinished r)

def intraSymmetric (name : RegionName) : Bool :=
  name == "input_intra" || name == "scatter"

/-- First body event of the quoted `kernel_intra_node_p2p_put`, bound to
offset `i : Fin (L - 1)`, `local_world_size = L`, `M_per_rank = rows`,
`N = cols`, regions `"input_intra"` and `"scatter"`. -/
noncomputable def intraSourceCut (r : Fin (N * L)) (i : Fin (L - 1)) (rows cols : Nat) :
    Option (Option Event) := do
  let k := kernel_intra_node_p2p_put "input_intra" "scatter"
  let b := set (set (set (set default "offset" i.val) "local_world_size" L) "M_per_rank" rows) "N" cols
  let cut ← k.start.prepare {args (N * L) with
    agent := intraSender r
    symmetric := intraSymmetric
    byteRange := fun _ addr off bytes => T06.Nodes.elements L (rows * cols) addr off bytes} b
  return cut.next.map fun g => g.1.head.event

private def localIntraDst (r : Fin (N * L)) (size j : Nat) : Addr :=
  ⟨.global r, "scatter", (T06.Nodes.localRank r).val * size + j⟩

private theorem intra_dst_bytes (r : Fin (N * L)) (size : Nat) :
    T06.Nodes.elements L size (localIntraDst r size 0) none (2 * size) =
      some ((List.range size).map (localIntraDst r size)) := by
  have div : 2 * size / 2 = size := by omega
  have rem_ : 2 * size % 2 = 0 := by omega
  simp [T06.Nodes.elements, localIntraDst, guard, div, rem_, T06.Nodes.slice_bound]

private theorem intra_src_bytes (r : Fin (N * L)) (i : Fin (L - 1)) (size : Nat) :
    T06.Nodes.elements L size (intraSource r i size 0) none (2 * size) =
      some ((List.range size).map (intraSource r i size)) := by
  have div : 2 * size / 2 = size := by omega
  have rem_ : 2 * size % 2 = 0 := by omega
  simp [T06.Nodes.elements, intraSource, guard, div, rem_, T06.Nodes.slice_bound]

private theorem map_intra_peer (r : Fin (N * L)) (i : Fin (L - 1)) (size : Nat) (xs : List Nat) :
    ((xs.map (localIntraDst r size)).mapM
        (fun a => symmAt intraSymmetric a (intraPeer r i).val)) =
      some (xs.map (intraDest r i size)) := by
  induction xs with
  | nil => rfl
  | cons j rest ih =>
    simp only [List.map_cons, List.mapM_cons]
    change (some (intraDest r i size j)).bind _ = _
    simp only [Option.bind_some]
    rw [ih]
    rfl

private theorem lower_intra_plan (r : Fin (N * L)) (i : Fin (L - 1)) (sz : Nat)
    (ctx : Shmem.Context) (dst src bytes pe : Lean.Syntax)
    (act : ctx.issuer = intraSender r)
    (rdy : ctx.collectiveReady (.copy (.put Bool.false) dst src bytes pe) = Bool.true)
    (world : ctx.peCount = N * L) (symm : ctx.symmetric = intraSymmetric)
    (rank : ctx.evalNat pe = some (intraPeer r i).val)
    (count : ctx.evalNat bytes = some (sz * 2))
    (getD : ctx.evalByteRange dst (sz * 2) = some ((List.range sz).map (localIntraDst r sz)))
    (getS : ctx.evalByteRange src (sz * 2) = some ((List.range sz).map (intraSource r i sz))) :
    lowerCopy ctx (.put Bool.false) dst src bytes pe =
      some ⟨intraSender r, intraPacket r i sz, Bool.false⟩ := by
  have peerOK := (intraPeer r i).isLt
  have blk : isBlock (intraSender r) = Bool.true := rfl
  simp [lowerCopy, act, blk, rdy, rank, world, peerOK, count, getD, getS, symm, guard]
  have live :
      (∀ a < sz, localCell (intraSender r) (intraSource r i sz a) = Bool.true) ∧
      (∀ a < sz, localCell (intraSender r) (localIntraDst r sz a) = Bool.true) := by
    simp [intraSource, localIntraDst, intraSender, localCell, Agent.rankOf]
  have mapping := map_intra_peer r i sz (List.range sz)
  rw [List.mapM_map] at mapping
  simp only [if_pos live, Option.bind_some, mapping]
  rfl

private noncomputable def guardedInt (x : Int) : Option (Tile .int []) :=
  if (TileShape.allIndices []).all (fun i =>
      (Tile.cop ComparableDType.int.ne Broadcast.nil (Tile.scalar x) (Tile.scalar 0)).data i)
  then some (Tile.scalar x) else none

private theorem guardedInt_eq {x : Int} (hx : x ≠ 0) :
    guardedInt x = some (Tile.scalar x) := by
  simp [guardedInt, TileShape.allIndices, Tile.cop, Tile.scalar, ComparableDType.ne,
    Broadcast.leftIndex, Broadcast.rightIndex, hx, -Tile.scalar_eta]

private theorem local_divisor (r : Fin (N * L)) :
    guardedInt L = some (Tile.scalar (L : Int)) := by
  apply guardedInt_eq
  have := (T06.Nodes.localRank r).isLt
  omega

open Lean Meta Elab Tactic in
local elab "next_binding" : conv => withMainContext do
  let v ← withTransparency .all <| whnf (← Conv.getLhs)
  unless v.isAppOfArity ``Option.bind.match_1 7 do failure
  Conv.changeLhs v

open Lean Meta Elab Tactic in
local elab "rank_guard" : conv => withMainContext do
  let v ← withTransparency .all <| whnf (← Conv.getLhs)
  unless v.isAppOf ``Decidable.rec do failure
  let r := mkFVar (← getLocalDeclFromUserName `r).fvarId
  let h ← mkAppM ``local_divisor #[r]
  let some (_, a, b) := (← inferType h).eq? | failure
  if ← isDefEq a v then
    Conv.updateLhs b h
    return
  failure

open Lean Meta Elab Tactic in
local elab "source_reduce" : conv => withMainContext do
  Conv.changeLhs (← withTransparency .all <| whnf (← Conv.getLhs))

local macro "source_whnf" : conv =>
  `(conv| (
    repeat (conv =>
      repeat (next_binding; arg @4)
      rank_guard)
    source_reduce))

open Lean Meta Elab Tactic in
local elab "source_layout " n:term ", " x:term : conv => withMainContext do
  let e ← Conv.getLhs
  let v ← withTransparency .all <| whnf e
  let some guard := v.getAppArgs[3]? | throwError "expected the intra-put byte-range guard"
  let some prop := guard.getAppArgs[guard.getAppNumArgs - 2]? | throwError "expected a bound in the range guard"
  let some addr := prop.find? (fun t => t.isAppOfArity ``ViewName.address 3) | throwError "missing physical address"
  let ns ← Term.elabTerm n (some (mkConst ``Nat))
  let sz ← Term.elabTerm x (some (mkConst ``Nat))
  let extra ← mkAppOptM ``Option.none #[some (mkConst ``Nat)]
  let bytes ← mkAppM ``Nat.mul #[sz, mkNatLit 2]
  let lhs ← mkAppM ``T06.Nodes.elements #[ns, sz, addr, extra, bytes]
  Conv.changeLhs lhs

private theorem physicalEq {a b : Addr} (s : a.space = b.space) (r : a.region = b.region)
    (i : a.offset = b.offset) : a = b := by
  cases a; cases b; simp_all

private def srcDiv (x y : Int) : Int :=
  if decide (x + 0 < 0) then 0 - (0 - (x + 0)) / (0 + y) else (x + 0) / (0 + y)
private def srcRem (x y : Int) : Int := (x + 0) - (0 + y) * srcDiv x y
private def localId (r : Fin (N * L)) := srcRem r.val L
private def remoteLocalId (r : Fin (N * L)) (i : Fin (L - 1)) :=
  srcRem (i.val + 1 + localId r) L
private def remoteIntraPE (r : Fin (N * L)) (i : Fin (L - 1)) :=
  remoteLocalId r i + srcDiv r.val L * L

private theorem srcDiv_nonneg {x y : Int} (hx : 0 ≤ x) : srcDiv x y = x / y := by
  unfold srcDiv
  have h : ¬ (x < 0) := by omega
  simp [h]

private theorem localId_eq (r : Fin (N * L)) :
    localId r = ((T06.Nodes.localRank r).val : Int) := by
  unfold localId srcRem
  rw [srcDiv_nonneg (Int.natCast_nonneg r.val)]
  simp only [Int.zero_add, Int.add_zero, ← Int.emod_def, T06.Nodes.localRank_val]
  norm_cast

private theorem remoteLocalId_eq (r : Fin (N * L)) (i : Fin (L - 1)) :
    remoteLocalId r i = ((T06.Nodes.remote (T06.Nodes.localRank r) i).val : Int) := by
  unfold remoteLocalId srcRem
  rw [localId_eq, srcDiv_nonneg (by positivity)]
  simp only [Int.zero_add, Int.add_zero, ← Int.emod_def, T06.Nodes.remote, T06.Nodes.localRank_val]
  norm_cast

private theorem remoteIntraPE_eq (r : Fin (N * L)) (i : Fin (L - 1)) :
    remoteIntraPE r i = ((intraPeer r i).val : Int) := by
  unfold remoteIntraPE
  rw [remoteLocalId_eq, srcDiv_nonneg (Int.natCast_nonneg r.val), intraPeer_val]
  simp only [T06.Nodes.remote, T06.Nodes.localRank_val]
  norm_cast

local macro "align_slice " n:term ", " sz:term ", " layout:term : tactic =>
  `(tactic| (
    conv_lhs =>
      source_whnf; arg @4; source_whnf; arg @4
      unfold guard
      rw [if_pos (by exact ⟨trivial, Or.inl rfl⟩)]
    conv_lhs => source_layout $n, $sz
    apply Eq.trans _ ((Nat.mul_comm $sz 2) ▸ $layout)
    congr 1
    apply physicalEq
    · rfl'
    · rfl'))

/-- Each quoted remote intra-node scatter iteration lowers symbolically to the
blocking NVSHMEM put packet targeting `intraPeer r i` on the same node, for
arbitrary node count `N`, local rank count `L`, and shard size `rows × cols`. -/
theorem intra_emitted_general (r : Fin (N * L)) (i : Fin (L - 1)) (rows cols : Nat) :
    intraSourceCut r i rows cols = some (some (.initiate (intraPacket r i (rows * cols)))) := by
  have dst := intra_dst_bytes r (rows * cols)
  have src := intra_src_bytes r i (rows * cols)
  conv_lhs =>
    source_whnf; arg @4; source_whnf
    arg @4
    change (guard (Bool.true && decide (r.val < _) && Bool.true) : Option Unit)
    unfold guard
    rw [if_pos (by simp; exact r.isLt)]
  conv_lhs =>
    source_whnf; arg @4; source_whnf; arg @4; source_whnf; arg @4
    source_whnf; arg @4; source_whnf; arg @4; source_whnf; arg @4
    source_whnf; arg @4; rw [evalOp.eq_def]
  conv_lhs =>
    source_whnf; arg @4; source_whnf; arg @4; source_whnf; arg @4
    source_whnf; arg @4; source_whnf; arg @4
    source_whnf; arg @3
    rw [lower_intra_plan r i (rows * cols) _ _ _ _ _ (by rfl) (by rfl) (by rfl) (by rfl)
      (by
        dsimp only
        change (if remoteIntraPE r i < 0 then none else some (remoteIntraPE r i).toNat) = _
        rw [remoteIntraPE_eq]
        simp)
      (by rfl')
      (by
        align_slice L, (rows * cols), dst
        change 0 + (localId r * (↑(rows * cols : Nat) : Int)).toNat =
          (T06.Nodes.localRank r).val * (rows * cols)
        rw [Nat.zero_add, localId_eq]
        norm_cast)
      (by
        align_slice L, (rows * cols), src
        change 0 + (remoteLocalId r i * (↑(rows * cols : Nat) : Int)).toNat =
          (T06.Nodes.remote (T06.Nodes.localRank r) i).val * (rows * cols)
        rw [Nat.zero_add, remoteLocalId_eq]
        norm_cast)]
  rfl

end Symbolic

#axiomsClean intraSignature_eq_k20
#axiomsClean node_transposeRank
#axiomsClean localRank_transposeRank
#axiomsClean transposeRank_involutive
#axiomsClean transposeRank_intraPeer
#axiomsClean relabelTransfer_intraPacket
/--
info: Trust assumptions used by relabelTransfer_intraPacket:
  none
-/
#guard_msgs in
#print_trust_assumptions relabelTransfer_intraPacket
#axiomsClean intra_emitted_general
/--
info: Trust assumptions used by intra_emitted_general:
  none
-/
#guard_msgs in
#print_trust_assumptions intra_emitted_general

end VeriTile.Bench.T08.K20Repaired
