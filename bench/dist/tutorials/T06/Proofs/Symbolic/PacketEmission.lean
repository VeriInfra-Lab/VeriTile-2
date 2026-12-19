import bench.dist.tutorials.T06.Proofs.Symbolic.Packet
/-! K12 lowering with one remote slice per rank and runtime shape products
in the mathematical integer model. This does not establish device bounds. -/

namespace VeriTile.Bench.T06.Symbolic
variable {L : Nat}
open Shard (elements)
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open private args from bench.dist.tutorials.T06.TransferHandoff
open private localCell lowerCopy isBlock from VeriTile.Dist.Frontend.TritonDist.Shmem
set_option maxRecDepth 30000
set_option maxHeartbeats 3200000

private def localDst (r : Fin (2*L)) (size j : Nat) : Addr := ⟨.global r,"p2p",(node r).val*size+j⟩

private theorem dst_bytes (r : Fin (2*L)) (size : Nat) :
    elements size (localDst r size 0) none (2*size) =
      some ((List.range size).map (localDst r size)) := by
  have div : 2*size/2 = size := by omega
  have rem_ : 2*size%2 = 0 := by omega
  simp [elements,localDst,guard,div,rem_,slice_bound]

private theorem map_peer (r : Fin (2*L)) (size : Nat) (xs : List Nat) :
    ((xs.map (localDst r size)).mapM (fun a => symmAt (args (2*L)).symmetric a (peer r).val)) =
      some (xs.map (dest r size)) := by
  induction xs with
  | nil => rfl
  | cons i rest ih =>
    simp only [List.map_cons,List.mapM_cons]
    change (some (dest r size i)).bind _ = _
    simp only [Option.bind_some]
    rw [ih]
    rfl

private theorem lower_plan (r : Fin (2*L)) (sz : Nat) (ctx : Shmem.Context) (dst src bytes pe : Lean.Syntax)
    (act : ctx.issuer = sender r) (rdy : ctx.collectiveReady (.copy (.put Bool.false) dst src bytes pe) = Bool.true)
    (world : ctx.peCount = 2*L) (symm : ctx.symmetric = (args (2*L)).symmetric)
    (rank : ctx.evalNat pe = some (peer r).val)
    (count : ctx.evalNat bytes = some (sz*2))
    (getD : ctx.evalByteRange dst (sz*2) = some ((List.range sz).map (localDst r sz)))
    (getS : ctx.evalByteRange src (sz*2) = some ((List.range sz).map (source r sz))) :
    lowerCopy ctx (.put Bool.false) dst src bytes pe =
      some ⟨sender r,packet r sz,Bool.false⟩ := by
  have peerOK := (peer r).isLt
  have blk : isBlock (sender r) = Bool.true := rfl
  simp [lowerCopy,act,blk,rdy,rank,world,peerOK,count,getD,getS,symm,guard]
  have live :
      (∀ a < sz, localCell (sender r) (source r sz a) = Bool.true) ∧
      (∀ a < sz, localCell (sender r) (localDst r sz a) = Bool.true) := by
    simp [source,localDst,sender,localCell,Agent.rankOf]
  have mapping := map_peer r sz (List.range sz)
  rw [List.mapM_map] at mapping
  simp only [if_pos live,Option.bind_some,mapping]
  rfl

-- Reduce the frontend's nested Option computations through the evaluated
-- source prefix. Every conversion is checked by definitional equality.
open Lean Meta Elab Tactic in
local elab "source_whnf" : conv => withMainContext do
  Conv.changeLhs (← withTransparency .all <| whnf (← Conv.getLhs))

-- Keep the actual physical address from the bounded view guard, so that
-- the remaining alignment goal compares faithfully with the packet.
open Lean Meta Elab Tactic in
local elab "source_layout " x:term : conv => withMainContext do
  let e ← Conv.getLhs
  let v ← withTransparency .all <| whnf e
  let some guard := v.getAppArgs[3]? | throwError "expected the K12 byte-range guard"
  let some prop := guard.getAppArgs[guard.getAppNumArgs-2]? | throwError "expected a bound in the range guard"
  let some addr := prop.find? (fun t => t.isAppOfArity ``ViewName.address 3) | throwError "missing physical address"
  let sz ← Term.elabTerm x (some (mkConst ``Nat))
  let extra ← mkAppOptM ``Option.none #[some (mkConst ``Nat)]
  -- The callee has already checked sz * 2 as the byte count.
  let bytes ← mkAppM ``Nat.mul #[sz,mkNatLit 2]
  let lhs ← mkAppM ``elements #[sz,addr,extra,bytes]
  Conv.changeLhs lhs

private theorem physicalEq {a b : Addr} (s : a.space = b.space) (r : a.region = b.region) (i : a.offset = b.offset) : a = b := by
  cases a; cases b; simp_all

-- The quoted integer remainder lowers to subtraction of a multiple.
private def srcRem (x y : Int) := x - (0+y) * (x / (0+y))
private def remoteId (r : Fin (2*L)) :=
  srcRem (1 + (r.val : Int) / (0+L)) ((2*L:Nat) / (0+(L : Int)))
private def remotePE (r : Fin (2*L)) :=
  srcRem r.val L + remoteId r * L

private theorem remoteId_eq (r : Fin (2*L)) :
    remoteId r = ((other (node r)).val : Int) := by
  unfold remoteId srcRem
  simp only [Int.zero_add, ← Int.emod_def, other, node_val]
  norm_cast
  rw [node_count r]

private theorem remotePE_eq (r : Fin (2*L)) :
    remotePE r = ((peer r).val : Int) := by
  unfold remotePE srcRem
  rw [remoteId_eq, Int.zero_add, ← Int.emod_def, peer_val]
  norm_cast

local macro "align_slice " sz:term ", " layout:term : tactic =>
  `(tactic| (
    conv_lhs =>
      source_whnf; arg @4; source_whnf; arg @4
      unfold guard
      rw [if_pos (by exact ⟨trivial, Or.inl rfl⟩)]
    conv_lhs => source_layout $sz
    apply Eq.trans _ ((Nat.mul_comm $sz 2) ▸ $layout)
    congr 1
    apply physicalEq
    · rfl'
    · rfl'))

private noncomputable def guardedInt (x : Int) : Option (Tile .int []) :=
  if (TileShape.allIndices []).all (fun i =>
      (Tile.cop ComparableDType.int.ne Broadcast.nil (Tile.scalar x) (Tile.scalar 0)).data i)
  then some (Tile.scalar x) else none

private theorem guardedInt_eq {x : Int} (hx : x ≠ 0) :
    guardedInt x = some (Tile.scalar x) := by
  simp [guardedInt, TileShape.allIndices, Tile.cop, Tile.scalar, ComparableDType.ne,
    Broadcast.leftIndex, Broadcast.rightIndex, hx, -Tile.scalar_eta]

-- Stop before reducing the conditional itself, so its predicate can be
-- proved from the launch geometry while the rank stays symbolic.
open Lean Meta Elab Tactic in
local elab "before_check" : conv => withMainContext do
  let v ← withTransparency .all <| whnf (← Conv.getLhs)
  if v.isAppOf ``Decidable.rec then failure
  Conv.changeLhs v

local macro "pass_divisor " d:term ", " h:term : tactic =>
  `(tactic| conv_lhs =>
    repeat (before_check; arg @4)
    change guardedInt $d
    rw [guardedInt_eq $h])

/-- K12 emits the put between same-local-index ranks at offset zero. -/
theorem emitted_general (r : Fin (2*L)) (rows cols : Nat) :
    sourceCut r rows cols = some (some (.initiate (packet r (rows*cols)))) := by
    -- Expose the launch guard and the two rank-valued constant assignments.
    have dst := dst_bytes r (rows*cols)
    have src := (byte_slices r (rows*cols)).1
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
    have hL : (L : Int) ≠ 0 := by have := (localRank r).isLt; omega
    have hN : (((2*L : Nat) : Int) / (0 + L)) ≠ 0 := by
      rw [Int.zero_add, ← Int.natCast_ediv, node_count r]
      decide
    repeat pass_divisor (L : Int), hL
    repeat pass_divisor (((2*L : Nat) : Int) / (0 + L)), hN
    conv_lhs =>
      source_whnf; arg @4; source_whnf; arg @4; source_whnf; arg @4
      source_whnf; arg @4; source_whnf; arg @4; source_whnf; arg @3
      rw [lower_plan r (rows*cols) _ _ _ _ _ (by rfl) (by rfl) (by rfl) (by rfl)
        (by
          change (if remotePE r < 0 then none else some (remotePE r).toNat) = _
          rw [remotePE_eq]
          simp)
        (by rfl')
        (by
          align_slice (rows*cols), dst
          change 0 + (r.val / (0+L)) * (rows*cols) = (r.val / L) * (rows*cols)
          simp only [Nat.zero_add])
        (by
          align_slice (rows*cols), src
          change 0 + (remoteId r * (↑(rows*cols:Nat) : Int)).toNat = (other (node r)).val*(rows*cols)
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

end VeriTile.Bench.T06.Symbolic

#stmtSurfaceSubset VeriTile.Bench.T06.Symbolic.emitted_general ⊆
  [VeriTile.Bench.T06.Symbolic.packet, VeriTile.Bench.T06.Symbolic.sourceCut, VeriTile.Dist.Event,
   VeriTile.Dist.Event.initiate]
