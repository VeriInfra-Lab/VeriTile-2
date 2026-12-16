import bench.dist.tutorials.T06.Proofs.Shard
/-! K12 source emission from the pinned BF16 quotation. The signed model
uses mathematical integers for the runtime shape products. The only
fixed-width conversion in that arithmetic is the folded BF16 byte size
(two). The result describes source lowering and the four-rank, two-node
layout. It does not assert a device ABI bound for allocation or launch. -/

namespace VeriTile.Bench.T06.Shard
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open private args from bench.dist.tutorials.T06.TransferHandoff
open private localCell lowerCopy isBlock from VeriTile.Dist.Frontend.TritonDist.Shmem
set_option maxRecDepth 30000
set_option maxHeartbeats 3200000
set_option linter.unusedSimpArgs false

private def localDst (r : Fin 4) (size j : Nat) : Addr := ⟨.global r,"p2p",r.val/2*size+j⟩

private theorem dst_bytes (r : Fin 4) (size : Nat) :
    elements size (localDst r size 0) none (2*size) =
      some ((List.range size).map (localDst r size)) := by
  have div : 2*size/2 = size := by omega
  have rem_ : 2*size%2 = 0 := by omega
  fin_cases r <;> simp [elements,localDst,guard,div,rem_,show size+size ≤ 2*size by omega,
    show size ≤ 2*size by omega]

private theorem map_peer (r : Fin 4) (size : Nat) (xs : List Nat) :
    ((xs.map (localDst r size)).mapM (fun a => symmAt (args 4).symmetric a (r.val%2+((1+r.val/2)%2)*2))) =
      some (xs.map (dest r size)) := by
  induction xs with
  | nil => rfl
  | cons i rest ih =>
    simp only [List.map_cons,List.mapM_cons]
    change (some (dest r size i)).bind _ = _
    simp only [Option.bind_some]
    rw [ih]
    rfl


private theorem lower_plan (r : Fin 4) (sz : Nat) (ctx : Shmem.Context) (dst src bytes pe : Lean.Syntax)
    (act : ctx.issuer = sender r) (rdy : ctx.collectiveReady (.copy (.put Bool.false) dst src bytes pe) = Bool.true)
    (world : ctx.peCount = 4) (symm : ctx.symmetric = (args 4).symmetric)
    (rank : ctx.evalNat pe = some (r.val%2+((1+r.val/2)%2)*2))
    (count : ctx.evalNat bytes = some (sz*2))
    (getD : ctx.evalByteRange dst (sz*2) = some ((List.range sz).map (localDst r sz)))
    (getS : ctx.evalByteRange src (sz*2) = some ((List.range sz).map (source r sz))) :
    lowerCopy ctx (.put Bool.false) dst src bytes pe =
      some ⟨sender r,packet r sz,Bool.false⟩ := by
  have peerOK : r.val%2+((1+r.val/2)%2)*2 < 4 := by omega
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
  let some bytes := e.getAppArgs.back? | throwError "expected the SHMEM byte count"
  let lhs ← mkAppM ``elements #[sz,addr,extra,bytes]
  Conv.changeLhs lhs

private theorem physicalEq {a b : Addr} (s : a.space = b.space) (r : a.region = b.region) (i : a.offset = b.offset) : a = b := by
  cases a; cases b; simp_all

local macro "align_slice " sz:term ", " layout:term : tactic =>
  `(tactic| (
    conv_lhs => source_layout $sz
    apply Eq.trans _ ((Nat.mul_comm $sz 2) ▸ $layout)
    congr 1
    apply physicalEq
    · rfl'
    · rfl'
    · conv_lhs => reduce
      norm_num [localDst,source,
        show Nat.div 0 2 = 0 by decide,show Nat.div 1 2 = 0 by decide,
        show Nat.div 2 2 = 1 by decide,show Nat.div 3 2 = 1 by decide]
      all_goals first | decide +kernel | (left; decide +kernel)))

local macro "emit_at " r:term ", " sz:term : tactic =>
  `(tactic| (
    have dst := dst_bytes $r $sz
    have src := (byte_slices $r $sz).1
    conv_lhs =>
      source_whnf; arg @4; source_whnf; arg @4; source_whnf; arg @4
      source_whnf; arg @4; source_whnf; arg @4; source_whnf; arg @3
      rw [lower_plan $r $sz _ _ _ _ _ (by rfl) (by rfl) (by rfl) (by rfl)
        (by rfl') (by rfl') (by align_slice $sz, dst) (by align_slice $sz, src)]
    rfl))

/-- Signed (K-T06.2, #160). With one whole-CTA issuer per rank, offset zero, four ranks and two
ranks per node, K12 emits a blocking put between BF16 slices for any
runtime shape at the abstract source entry. -/
theorem emitted_general (r : Fin 4) (rows cols : Nat) :
    sourceCut r rows cols = some (some (.initiate (packet r (rows*cols)))) := by
  fin_cases r
  · emit_at 0, (rows*cols)
  · emit_at 1, (rows*cols)
  · emit_at 2, (rows*cols)
  · emit_at 3, (rows*cols)

#axiomsClean emitted_general
#print_trust_assumptions emitted_general
end VeriTile.Bench.T06.Shard

#stmtSurfaceSubset VeriTile.Bench.T06.Shard.emitted_general ⊆
  [VeriTile.Bench.T06.Shard.packet, VeriTile.Bench.T06.Shard.sourceCut, VeriTile.Dist.Event,
   VeriTile.Dist.Event.initiate]
