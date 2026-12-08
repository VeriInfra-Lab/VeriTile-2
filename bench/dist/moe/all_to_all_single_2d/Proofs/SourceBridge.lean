import bench.dist.moe.all_to_all_single_2d.Kernels
import bench.dist.moe.all_to_all_single_2d.Proofs.Layout
import VeriTile.Dist.Frontend.TritonDist.Shmem
import VeriTile.Interp.Reflect
import VeriTile.Interp.Exec
import VeriTile.Interp.Carrier.Float

/-! Source-correspondence bridge connecting the compiled pinned D1 roots in
`Kernels.lean` (`all_to_all_single_2d_kernel`, `cp_from_recv_buf`,
`cp_from_recv_buf_inter`, `cp_from_recv_buf_intra`) to the D1 protocol model
in `Proofs/Layout.lean` (`#182`).

Establishes:
1. Structural lowering of verbatim `all_to_all_single_2d_kernel` (`D1:43-72`):
   for every `(rank, W, M, H, elemSize)` it elaborates to a pre-loop split-cumsum
   segment followed by a single `for tgt_rank in range(pid, W, npid)` loop whose
   sole communication site is a non-blocking `putmem_nbi_block` (no quiet, fence,
   or signal).
2. Exact `Shmem.Call.lower` correspondence: evaluating that extracted compiled
   `putmem_nbi_block` site at route `(s, d)` of any `p : Params` produces
   `some (.transfer ⟨rankAgent s, p.putTransfer s d, Bool.false⟩)`, with operand values
   (PE `d`, byte count `count·H·2`, source and destination cell ranges) supplied per route by
   `routeShmemContext`. This fixes the call kind and the lowering function; it does not derive
   the operands from the kernel's split-cumsum and `get_element_at` arithmetic (`D1:58–66`).
3. Verbatim `cp_from_recv_buf` (`D1:76-112`) vs folded inter-node
   `cp_from_recv_buf_inter` (`IS_INTRA_NODE = False`): the repaired host wrapper
   (`all_to_all_single_2d_fixed.py:183-204`) sets `IS_INTRA_NODE = False`, skipping
   the K11 intra-node CAS barrier (`barrier_all_intra_node_atomic_cas_block`,
   which is proved only for one round from zeroed flags in T05's call shape and
   must not be cited for multi-round reuse) and executing the pure copy kernel
   `cp_from_recv_buf_inter`.
4. Concrete reflected execution of compiled `cp_from_recv_buf_inter` on unequal
   3-rank splits `[1, 3, 2]` (`MAX_M = 4, HIDDEN_DIM = 2, BLOCK_SIZE_M = 2, BLOCK_SIZE = 2`)
   matching `Params.recvOffset` and `Params.copyAllState` on all 3 CTAs. These are `#guard`
   checks, not part of a theorem (`copyInter3x2_projects` and `copyInter3x2_outputs` state
   only the projection and the outputs). -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.SourceBridge
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist VeriTile.Interp
open VeriTile.Bench.MoeAllToAllSingle2D Layout
open private Shmem.lowerCopy Shmem.localCell Shmem.delivered Shmem.isBlock from VeriTile.Dist.Frontend.TritonDist.Shmem

/-! ## 1. Compiled `all_to_all_single_2d_kernel` put-site extraction and `Shmem.Call.lower` -/

/-- Extract the `Shmem.Call` from the loop body of compiled `all_to_all_single_2d_kernel`. -/
def senderPutCall (rank W M H elemSize : Nat) : Option Shmem.Call :=
  match (all_to_all_single_2d_kernel "send_buf" "recv_buf" "input_splits" "output_splits"
      rank W M H elemSize).nodes with
  | [.code _, .loop "tgt_rank" (.natRange _ _ _) [.code _, .site s]] =>
    match s.call with
    | .shmem c => some c
    | _ => none
  | _ => none

/-- Exact syntax of operand `k` (`0=dst_ptr, 1=src_ptr, 2=data_size, 3=tgt_rank`)
emitted by `TritonDist.Segments` at `all_to_all_single_2d_kernel`'s `putmem_nbi_block` site. -/
private def siteArgStx (name : String) : Lean.Syntax :=
  .node .none `VeriTile.Triton.DSL.tritonExpr__3
    #[.ident .none name.toRawSubstring (Lean.Name.mkSimple name) []]

private def dstArgStx : Lean.Syntax := siteArgStx "__triton_dist_site0_arg0"
private def srcArgStx : Lean.Syntax := siteArgStx "__triton_dist_site0_arg1"
private def bytesArgStx : Lean.Syntax := siteArgStx "__triton_dist_site0_arg2"
private def peArgStx : Lean.Syntax := siteArgStx "__triton_dist_site0_arg3"

/-- For every geometry `(rank, W, M, H, elemSize)`, compiled `all_to_all_single_2d_kernel`
exposes a single non-blocking `putmem_nbi_block` site inside its `tgt_rank` loop. -/
theorem senderPutCall_eq (rank W M H elemSize : Nat) :
    senderPutCall rank W M H elemSize =
      some (.copy (.put Bool.true) dstArgStx srcArgStx bytesArgStx peArgStx) := rfl

theorem senderPutCall_is_nbi_put (rank W M H elemSize : Nat) :
    ∃ dst src bytes pe,
      senderPutCall rank W M H elemSize = some (.copy (.put Bool.true) dst src bytes pe) :=
  ⟨dstArgStx, srcArgStx, bytesArgStx, peArgStx, rfl⟩

/-- Extract the identifier name of a single-argument `tritonExpr` syntax node. -/
private def siteArgName : Lean.Syntax → Option Lean.Name
  | .node _ _ #[.ident _ _ name _] => some name
  | _ => none

/-- `Shmem.Context` binding the compiled `putmem_nbi_block` operands of route `(s, d)`
under `p : Params` (`ELEMENT_SIZE = 2` bytes per BF16 cell). -/
def routeShmemContext (p : Params) (s d : Fin p.W) : Shmem.Context where
  issuer := rankAgent s
  peCount := p.W
  symmetric := isSymm
  evalNat stx :=
    match siteArgName stx with
    | some `__triton_dist_site0_arg3 => some d.val
    | some `__triton_dist_site0_arg2 => some (p.count s d * p.H * 2)
    | _ => none
  evalByteRange stx bytes :=
    if bytes == p.count s d * p.H * 2 then
      match siteArgName stx with
      | some `__triton_dist_site0_arg1 =>
        some ((List.range (p.count s d * p.H)).map (p.sendCell s d))
      | some `__triton_dist_site0_arg0 =>
        some ((List.range (p.count s d * p.H)).map fun k => recvAddr s (s.val * p.M * p.H + k))
      | _ => none
    else none
  evalSignalWord _ := none
  collectiveReady _ := Bool.true

private theorem mapM_symmAt_recv (p : Params) (s d : Fin p.W) (ks : List Nat) :
    (ks.map fun k => recvAddr s (s.val * p.M * p.H + k)).mapM
        (fun addr => symmAt isSymm addr d.val) =
      some (ks.map (p.recvCell s d)) := by
  induction ks with
  | nil => rfl
  | cons k rest ih =>
    have h1 : symmAt isSymm (recvAddr s (s.val * p.M * p.H + k)) d.val = some (p.recvCell s d k) := rfl
    simp [List.mapM_cons, h1, ih]

private theorem all_local_send (p : Params) (s d : Fin p.W) (ks : List Nat) :
    (ks.map (p.sendCell s d)).all (Shmem.localCell (rankAgent s)) = Bool.true := by
  induction ks with
  | nil => rfl
  | cons k rest ih =>
    simp only [List.map_cons, List.all_cons, Shmem.localCell, Params.sendCell, sendAddr,
      rankAgent, Agent.rankOf, beq_self_eq_true, Bool.true_and]
    exact ih

private theorem all_local_recv (p : Params) (s : Fin p.W) (ks : List Nat) :
    (ks.map fun k => recvAddr s (s.val * p.M * p.H + k)).all (Shmem.localCell (rankAgent s)) = Bool.true := by
  induction ks with
  | nil => rfl
  | cons k rest ih =>
    simp only [List.map_cons, List.all_cons, Shmem.localCell, recvAddr, rankAgent, Agent.rankOf,
      beq_self_eq_true, Bool.true_and]
    exact ih

/-- Direct source correspondence for `all_to_all_single_2d_kernel`: lowering the
compiled `putmem_nbi_block` site extracted from `Kernels.all_to_all_single_2d_kernel`
under `routeShmemContext p s d` produces `p.putTransfer s d` for every `p : Params` and
every route `(s, d)`; `routeShmemContext` supplies the operand values per route. -/
theorem sender_put_lowers_to_putTransfer (p : Params) (s d : Fin p.W) :
    (senderPutCall s.val p.W p.M p.H 2).bind (Shmem.Call.lower (routeShmemContext p s d)) =
      some (.transfer ⟨rankAgent s, p.putTransfer s d, Bool.false⟩) := by
  rw [senderPutCall_eq]
  have hpe : siteArgName peArgStx = some `__triton_dist_site0_arg3 := rfl
  have hbytes : siteArgName bytesArgStx = some `__triton_dist_site0_arg2 := rfl
  have hsrc : siteArgName srcArgStx = some `__triton_dist_site0_arg1 := rfl
  have hdst : siteArgName dstArgStx = some `__triton_dist_site0_arg0 := rfl
  have hisb : Shmem.isBlock (rankAgent s) = Bool.true := rfl
  simp only [Option.bind, Shmem.Call.lower, Shmem.lowerCopy, Shmem.delivered,
    routeShmemContext, hisb, d.isLt, Bool.false_eq_true, Bool.true_and,
    guard, pure, Bind.bind, Option.map,
    hpe, hbytes, hsrc, hdst, beq_self_eq_true, ↓reduceIte,
    List.length_map, all_local_send, all_local_recv, mapM_symmAt_recv]
  rfl

/-! ## 2. Compiled `cp_from_recv_buf_inter` concrete execution matching `Params.recvOffset` -/

/-- Concrete 3-rank, `MAX_M = 4`, `HIDDEN_DIM = 2`, `BLOCK_SIZE_M = 2`, `BLOCK_SIZE = 2`
instance of compiled `Kernels.cp_from_recv_buf_inter` (`IS_INTRA_NODE = False`). -/
def copyInter3x2 : ComputeKernel :=
  cp_from_recv_buf_inter "intra_node_sync_buf" "output" "recv_buf" "output_splits"
    0 0 3 3 4 2 2 2

theorem copyInter3x2_projects : (copyInter3x2.toAlgorithm?).isOk = Bool.true := rfl
theorem copyInter3x2_outputs : copyInter3x2.outputs = ["output"] := rfl

reflect_kernel copyInter3x2

/-- Pure kernel-reducible integer carrier for checking copy-only BF16 movement in
`cp_from_recv_buf_inter` (no floating-point arithmetic occurs in `cp_from_recv_buf_inter`). -/
private def tagCarrier : CAlgebra Int where
  literal _ _ _ := 0
  negInf := 0
  binary _ _ _ x _ := x
  unary _ _ x := x
  cast _ _ _ x := x
  fromNat _ n := n
  fromInt _ z := z
  fp32Bits _ := 0
  fp32Load x := x
  reduceMax := fun _ {_} _ _ _ _ => 0
  reduceSum := fun _ {_} _ _ _ _ => 0

private def sampleCopyState (splits : List Int) (pid : Nat) : State Int where
  init reg off :=
    if reg == "output_splits" then .mk .int (splits.getD off 0)
    else if reg == "recv_buf" then .mk .bf16 (100 + (off : Int))
    else .mk .bf16 (-1)
  pids ax := if ax = 0 then pid else 0
  numPids ax := if ax = 0 then 3 else 1
  undef d _ _ := VeriTile.Triton.FP.Structural.defaultValue d

/-- Run compiled `cp_from_recv_buf_inter` for CTA `pid` on `splits` and read back
the first 12 BF16 cells of `"output"` (tagged by integer cell ids). -/
def runCopyInter3x2 (splits : List Int) (pid : Nat) : Option (List Int) := do
  let st ← interp tagCarrier copyInter3x2.mirror (sampleCopyState splits pid)
  return (List.range 12).map fun i => (st.read "output" i).read .bf16

-- On unequal splits `[1, 3, 2]` (cumulative offsets `0, 1, 4`), compiled
-- `cp_from_recv_buf_inter` copies:
-- - `pid = 0`: 1 row (`recv_buf[0..2)`) -> `output[0..2)`;
-- - `pid = 1`: 3 rows (`recv_buf[8..14)`) -> `output[2..8)`;
-- - `pid = 2`: 2 rows (`recv_buf[16..20)`) -> `output[8..12)`,
-- leaving all other cells at sentinel `-1`, matching `Params.recvOffset` and `copyAllState`.
#guard runCopyInter3x2 [1, 3, 2] 0 ==
  some [100, 101, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]
#guard runCopyInter3x2 [1, 3, 2] 1 ==
  some [-1, -1, 108, 109, 110, 111, 112, 113, -1, -1, -1, -1]
#guard runCopyInter3x2 [1, 3, 2] 2 ==
  some [-1, -1, -1, -1, -1, -1, -1, -1, 116, 117, 118, 119]

/-- The compiled verbatim `cp_from_recv_buf` distinguishes `IS_INTRA_NODE = true` (K11 CAS
barrier active) from `IS_INTRA_NODE = false` (repaired path in `all_to_all_single_2d_fixed.py`,
skipping K11 and relying on `nvshmem_barrier_all_on_stream()`). -/
theorem copy_verbatim_skips_k11_when_false :
    let intra := cp_from_recv_buf "intra_node_sync_buf" "output" "recv_buf" "output_splits"
      0 0 3 3 4 2 2 2 Bool.true
    let inter := cp_from_recv_buf "intra_node_sync_buf" "output" "recv_buf" "output_splits"
      0 0 3 3 4 2 2 2 Bool.false
    (match intra.nodes, inter.nodes with
     | [.site _, .branch _ _ [.code [_, .assign .bool [] _ (.constBool bT)], _, _]],
       [.site _, .branch _ _ [.code [_, .assign .bool [] _ (.constBool bF)], _, _]] =>
       bT && !bF
     | _, _ => Bool.false) = Bool.true := rfl

#axiomsClean senderPutCall_eq
#axiomsClean senderPutCall_is_nbi_put
#axiomsClean sender_put_lowers_to_putTransfer
#axiomsClean copyInter3x2_projects
#axiomsClean copyInter3x2_outputs
#axiomsClean copy_verbatim_skips_k11_when_false
#print_trust_assumptions sender_put_lowers_to_putTransfer
#print_trust_assumptions copyInter3x2_projects

end VeriTile.Bench.MoeAllToAllSingle2D.SourceBridge
