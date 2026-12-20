import bench.dist.tutorials.T06.Proofs.Nodes.Packet
/-! K12 lowers each remote iteration of the node sweep to the packet for that
offset, with BF16 byte ranges bounded by the N slices. Shape arithmetic uses
mathematical integers. Device integer bounds are outside this result. -/

namespace VeriTile.Bench.T06.Nodes
variable {N L : Nat}
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open private args from bench.dist.tutorials.T06.TransferHandoff
open private localCell lowerCopy isBlock from VeriTile.Dist.Frontend.TritonDist.Shmem
set_option maxRecDepth 30000
set_option maxHeartbeats 3200000

private def localDst (r : Fin (N*L)) (size j : Nat) : Addr := ⟨.global r,"p2p",(node r).val*size+j⟩

private theorem dst_bytes (r : Fin (N*L)) (size : Nat) :
    elements N size (localDst r size 0) none (2*size) =
      some ((List.range size).map (localDst r size)) := by
  have div : 2*size/2 = size := by omega
  have rem_ : 2*size%2 = 0 := by omega
  simp [elements,localDst,guard,div,rem_,slice_bound]

private theorem map_peer (r : Fin (N*L)) (i : Fin (N-1)) (size : Nat) (xs : List Nat) :
    ((xs.map (localDst r size)).mapM (fun a => symmAt (args (N*L)).symmetric a (peer r i).val)) =
      some (xs.map (dest r i size)) := by
  induction xs with
  | nil => rfl
  | cons j rest ih =>
    simp only [List.map_cons,List.mapM_cons]
    change (some (dest r i size j)).bind _ = _
    simp only [Option.bind_some]
    rw [ih]
    rfl

private theorem lower_plan (r : Fin (N*L)) (i : Fin (N-1)) (sz : Nat) (ctx : Shmem.Context) (dst src bytes pe : Lean.Syntax)
    (act : ctx.issuer = sender r) (rdy : ctx.collectiveReady (.copy (.put Bool.false) dst src bytes pe) = Bool.true)
    (world : ctx.peCount = N*L) (symm : ctx.symmetric = (args (N*L)).symmetric)
    (rank : ctx.evalNat pe = some (peer r i).val)
    (count : ctx.evalNat bytes = some (sz*2))
    (getD : ctx.evalByteRange dst (sz*2) = some ((List.range sz).map (localDst r sz)))
    (getS : ctx.evalByteRange src (sz*2) = some ((List.range sz).map (source r i sz))) :
    lowerCopy ctx (.put Bool.false) dst src bytes pe =
      some ⟨sender r,packet r i sz,Bool.false⟩ := by
  have peerOK := (peer r i).isLt
  have blk : isBlock (sender r) = Bool.true := rfl
  simp [lowerCopy,act,blk,rdy,rank,world,peerOK,count,getD,getS,symm,guard]
  have live :
      (∀ a < sz, localCell (sender r) (source r i sz a) = Bool.true) ∧
      (∀ a < sz, localCell (sender r) (localDst r sz a) = Bool.true) := by
    simp [source,localDst,sender,localCell,Agent.rankOf]
  have mapping := map_peer r i sz (List.range sz)
  rw [List.mapM_map] at mapping
  simp only [if_pos live,Option.bind_some,mapping]
  rfl

private noncomputable def guardedInt (x : Int) : Option (Tile .int []) :=
  if (TileShape.allIndices []).all (fun i =>
      (Tile.cop ComparableDType.int.ne Broadcast.nil (Tile.scalar x) (Tile.scalar 0)).data i)
  then some (Tile.scalar x) else none

private theorem guardedInt_eq {x : Int} (hx : x ≠ 0) :
    guardedInt x = some (Tile.scalar x) := by
  simp [guardedInt, TileShape.allIndices, Tile.cop, Tile.scalar, ComparableDType.ne,
    Broadcast.leftIndex, Broadcast.rightIndex, hx, -Tile.scalar_eta]

private theorem local_divisor (r : Fin (N*L)) :
    guardedInt L = some (Tile.scalar (L : Int)) := by
  apply guardedInt_eq
  have := (localRank r).isLt
  omega

private theorem node_divisor (r : Fin (N*L)) :
    guardedInt (((N*L : Nat) : Int) / (0 + L)) =
      some (Tile.scalar (((N*L : Nat) : Int) / (0 + (L : Int)))) := by
  apply guardedInt_eq
  rw [Int.zero_add, ← Int.natCast_ediv, node_count r]
  have := (node r).isLt
  omega

-- Follow the Option.bind spine. Discharge only the two generated rank
-- guards. The launch guard and the address checks remain explicit below.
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
  for lemmaName in [``local_divisor, ``node_divisor] do
    let h ← mkAppM lemmaName #[r]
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

-- Keep the actual physical address from the bounded view guard, so that
-- the remaining alignment goal compares faithfully with the packet.
open Lean Meta Elab Tactic in
local elab "source_layout " n:term ", " x:term : conv => withMainContext do
  let e ← Conv.getLhs
  let v ← withTransparency .all <| whnf e
  let some guard := v.getAppArgs[3]? | throwError "expected the K12 byte-range guard"
  let some prop := guard.getAppArgs[guard.getAppNumArgs-2]? | throwError "expected a bound in the range guard"
  let some addr := prop.find? (fun t => t.isAppOfArity ``ViewName.address 3) | throwError "missing physical address"
  let ns ← Term.elabTerm n (some (mkConst ``Nat))
  let sz ← Term.elabTerm x (some (mkConst ``Nat))
  let extra ← mkAppOptM ``Option.none #[some (mkConst ``Nat)]
  -- The callee has already checked sz * 2 as the byte count.
  let bytes ← mkAppM ``Nat.mul #[sz,mkNatLit 2]
  let lhs ← mkAppM ``elements #[ns,sz,addr,extra,bytes]
  Conv.changeLhs lhs

private theorem physicalEq {a b : Addr} (s : a.space = b.space) (r : a.region = b.region) (i : a.offset = b.offset) : a = b := by
  cases a; cases b; simp_all

-- The quoted integer remainder lowers to subtraction of a multiple.
private def srcRem (x y : Int) := x - (0+y) * (x / (0+y))
private def remoteId (r : Fin (N*L)) (i : Fin (N-1)) :=
  srcRem (i.val + 1 + (r.val : Int) / (0+L)) ((N*L:Nat) / (0+(L : Int)))
private def remotePE (r : Fin (N*L)) (i : Fin (N-1)) :=
  srcRem r.val L + remoteId r i * L

private theorem remoteId_eq (r : Fin (N*L)) (i : Fin (N-1)) :
    remoteId r i = ((remote (node r) i).val : Int) := by
  unfold remoteId srcRem
  simp only [Int.zero_add, ← Int.emod_def, remote, node_val]
  norm_cast
  rw [node_count r]

private theorem remotePE_eq (r : Fin (N*L)) (i : Fin (N-1)) :
    remotePE r i = ((peer r i).val : Int) := by
  unfold remotePE srcRem
  rw [remoteId_eq, Int.zero_add, ← Int.emod_def, peer_val]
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

/-- K12 emits the same-local-rank put at every offset before the host-local copy. -/
theorem emitted_general (r : Fin (N*L)) (i : Fin (N-1)) (rows cols : Nat) :
    sourceCut r i rows cols = some (some (.initiate (packet r i (rows*cols)))) := by
    -- Expose the launch guard and the two rank-valued constant assignments.
    have dst := dst_bytes r (rows*cols)
    have src := (byte_slices r i (rows*cols)).1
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
      source_whnf; arg @4; source_whnf; arg @4; source_whnf; arg @4
      source_whnf; arg @4; rw [evalOp.eq_def]
    conv_lhs =>
      source_whnf; arg @4; source_whnf; arg @4; source_whnf; arg @4
      source_whnf; arg @4; source_whnf; arg @4; source_whnf; arg @3
      rw [lower_plan r i (rows*cols) _ _ _ _ _ (by rfl) (by rfl) (by rfl) (by rfl)
        (by
          change (if remotePE r i < 0 then none else some (remotePE r i).toNat) = _
          rw [remotePE_eq]
          simp)
        (by rfl')
        (by
          align_slice N, (rows*cols), dst
          change 0 + (r.val / (0+L)) * (rows*cols) = (r.val / L) * (rows*cols)
          simp only [Nat.zero_add])
        (by
          align_slice N, (rows*cols), src
          change 0 + (remoteId r i * (↑(rows*cols:Nat) : Int)).toNat = (remote (node r) i).val*(rows*cols)
          rw [Nat.zero_add, remoteId_eq]
          norm_cast)]
    rfl

#axiomsClean dst_bytes
/--
info: Trust assumptions used by dst_bytes:
  none
-/
#guard_msgs in
#print_trust_assumptions dst_bytes
#axiomsClean map_peer
/--
info: Trust assumptions used by map_peer:
  none
-/
#guard_msgs in
#print_trust_assumptions map_peer
#axiomsClean lower_plan
/--
info: Trust assumptions used by lower_plan:
  none
-/
#guard_msgs in
#print_trust_assumptions lower_plan
#axiomsClean physicalEq
/--
info: Trust assumptions used by physicalEq:
  none
-/
#guard_msgs in
#print_trust_assumptions physicalEq
#axiomsClean remoteId_eq
/--
info: Trust assumptions used by remoteId_eq:
  none
-/
#guard_msgs in
#print_trust_assumptions remoteId_eq
#axiomsClean remotePE_eq
/--
info: Trust assumptions used by remotePE_eq:
  none
-/
#guard_msgs in
#print_trust_assumptions remotePE_eq
#axiomsClean emitted_general
/--
info: Trust assumptions used by emitted_general:
  none
-/
#guard_msgs in
#print_trust_assumptions emitted_general

end VeriTile.Bench.T06.Nodes

#stmtSurfaceSubset VeriTile.Bench.T06.Nodes.emitted_general ⊆
  [VeriTile.Bench.T06.Nodes.packet, VeriTile.Bench.T06.Nodes.sourceCut, VeriTile.Dist.Event,
   VeriTile.Dist.Event.initiate]
