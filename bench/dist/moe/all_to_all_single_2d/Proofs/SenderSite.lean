import bench.dist.moe.all_to_all_single_2d.Proofs.Sender

/-! D1:67–72 (#1472). The compiled block put reads the actual four
operand registers. Its completion belongs to the physical sender CTA,
including when the byte count is zero. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Sender
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist Layout SourceBridge
open private dstArgStx srcArgStx bytesArgStx peArgStx mapM_symmAt_recv
  from bench.dist.moe.all_to_all_single_2d.Proofs.SourceBridge
open private lowerSite lowerShmem operandNat CallSite.operandType readOperand
  bytesAt scalarAddress operandAddress operandValue pointerAddr Cursor.recordTransfer
  from VeriTile.Dist.Frontend.TritonDist.Segments
open private Shmem.lowerCopy Shmem.localCell Shmem.isBlock Shmem.delivered
  from VeriTile.Dist.Frontend.TritonDist.Shmem

def putSite (p : Params) (s : Fin p.W) : CallSite :=
  match (all_to_all_single_2d_kernel "send_buf" "recv_buf" "input_splits" "output_splits"
      s p.W p.M p.H 2).nodes with
  | [.code _, .loop "tgt_rank" _ [.code _, .site site]] => site
  | _ => ⟨0, .shmem .fence, [], none, none, [], none, Bool.false, []⟩

theorem compiled_put_site (p : Params) (s : Fin p.W) :
    ∃ init bounds code,
      (all_to_all_single_2d_kernel "send_buf" "recv_buf" "input_splits" "output_splits"
        s p.W p.M p.H 2).nodes =
      [.code init, .loop "tgt_rank" bounds [.code code, .site (putSite p s)]] :=
  ⟨_, _, _, rfl⟩

private theorem ptr_arg (p : Params) (s : Fin p.W) (pid : Nat) (st : BlockState)
    (syn : Lean.Syntax) (reg : RegName) (region : RegionName) (off : Nat)
    (typed : CallSite.operandType (putSite p s) syn = some ⟨reg,.ptr,[]⟩)
    (val : st.regs .ptr [] reg = some (Tile.scalar (region,off)))
    (addr : ViewName.address (args p s pid).agent region off = ⟨.global s.val,region,off⟩) :
    scalarAddress st (putSite p s) (args p s pid) syn =
      some ⟨.global s.val,region,off⟩ := by
  have cell : operandValue st (putSite p s) syn 0 = some (.of .ptr (region,off)) := by
    simp only [operandValue,typed,bind,Option.bind_some,readOperand,val]
    rfl
  have ptr : pointerAddr (args p s pid).agent (.of .ptr (region,off)) =
      some ⟨.global s.val,region,off⟩ := congrArg some addr
  simp only [scalarAddress,typed,bind,Option.bind_some,guard,List.isEmpty,ite_true,
    operandAddress,cell,ptr]
  simp [AccessibleAt,Accessible,args,HostBarrier.sendAgent,Agent.rankOf]

/-- Evaluate the put from the two pointer registers, the signed byte count
and the target rank. The cursor can already account for earlier puts. -/
theorem lower_put (p : Params) (s : Fin p.W) (pid : Nat) (d : Fin p.W) (pc : Cursor)
    (st : BlockState)
    (dst : st.regs .ptr [] "__triton_dist_site0_arg0" =
      some (Tile.scalar (("recv_buf" : RegionName), s.val * p.M * p.H)))
    (src : st.regs .ptr [] "__triton_dist_site0_arg1" =
      some (Tile.scalar (("send_buf" : RegionName), p.sendOffset s d * p.H)))
    (bytes : st.regs .int [] "__triton_dist_site0_arg2" =
      some (Tile.scalar ((p.count s d * p.H * 2 : Nat) : Int)))
    (pe : st.regs .nat [] "__triton_dist_site0_arg3" = some (Tile.scalar d.val)) :
    ∃ next, lowerSite (args p s pid) pc st (putSite p s) =
      some (next,[.emit ⟨.mk (.initiate (Grid.transfer p s pid d)) none, [], none⟩]) ∧
      next.deliveredCount = pc.deliveredCount + 1 := by
  let site := putSite p s
  let n := p.count s d * p.H
  let loc := fun k => recvAddr s (s.val * p.M * p.H + k)
  let a := args p s pid
  have call : site.call = .shmem (.copy (.put Bool.true) dstArgStx srcArgStx bytesArgStx peArgStx) :=
    rfl
  have peer : operandNat st site peArgStx = some d.val := by
    have typ : CallSite.operandType site peArgStx = some ⟨"__triton_dist_site0_arg3",.nat,[]⟩ := rfl
    simp only [operandNat,typ,bind,Option.bind_some,guard,List.isEmpty,ite_true,readOperand,pe]
    rfl
  have size : operandNat st site bytesArgStx = some (n * 2) := by
    have typ : CallSite.operandType site bytesArgStx = some ⟨"__triton_dist_site0_arg2",.int,[]⟩ := rfl
    simp only [operandNat,typ,bind,Option.bind_some,guard,List.isEmpty,ite_true,readOperand,bytes]
    rfl
  have recv : bytesAt st site a dstArgStx (n * 2) = some ((List.range n).map loc) := by
    change (do let q ← scalarAddress st site a dstArgStx; bf16Range st q none (n * 2)) = _
    have found : scalarAddress st site a dstArgStx = some (recvAddr s (s.val * p.M * p.H)) :=
      ptr_arg p s pid st dstArgStx _ _ _ rfl dst rfl
    rw [found]
    simp [bf16Range,recvAddr,loc]
  have send : bytesAt st site a srcArgStx (n * 2) = some ((List.range n).map (p.sendCell s d)) := by
    change (do let q ← scalarAddress st site a srcArgStx; bf16Range st q none (n * 2)) = _
    have found : scalarAddress st site a srcArgStx = some (sendAddr s (p.sendOffset s d * p.H)) :=
      ptr_arg p s pid st srcArgStx _ _ _ rfl src rfl
    rw [found]
    simp [bf16Range,sendAddr,Params.sendCell]
  have hs : ((List.range n).map (p.sendCell s d)).all (Shmem.localCell a.agent) = Bool.true := by
    simp [List.all_eq_true,Shmem.localCell,Params.sendCell,sendAddr,a,args,HostBarrier.sendAgent,
      Agent.rankOf]
  have hd : ((List.range n).map loc).all (Shmem.localCell a.agent) = Bool.true := by
    simp [List.all_eq_true,Shmem.localCell,loc,recvAddr,a,args,HostBarrier.sendAgent,Agent.rankOf]
  have remote : ((List.range n).map loc).mapM (fun q => symmAt a.symmetric q d.val) =
      some ((List.range n).map (p.recvCell s d)) := mapM_symmAt_recv p s d _
  refine ⟨{ pc with deliveredCount := pc.deliveredCount + 1 }, ?_, rfl⟩
  change lowerSite a pc st site = _
  simp only [lowerSite,call,lowerShmem,Shmem.Call.lower,Shmem.lowerCopy,
    show Shmem.isBlock a.agent = Bool.true from rfl,
    show a.collectiveReady (.copy (.put Bool.true) dstArgStx srcArgStx bytesArgStx peArgStx) =
      Bool.true from rfl,
    show a.numRanks = p.W from rfl,peer,size,recv,send,d.isLt,List.length_map,hs,hd,remote,
    Bool.true_and,guard,ite_true,bind,Option.bind_some,pure,Pure.pure]
  simp [Cursor.recordTransfer,Shmem.delivered]
  rfl

#axiomsClean compiled_put_site
/--
info: Trust assumptions used by compiled_put_site:
  none
-/
#guard_msgs in
#print_trust_assumptions compiled_put_site

#axiomsClean ptr_arg
/--
info: Trust assumptions used by ptr_arg:
  none
-/
#guard_msgs in
#print_trust_assumptions ptr_arg

#axiomsClean lower_put
/--
info: Trust assumptions used by lower_put:
  none
-/
#guard_msgs in
#print_trust_assumptions lower_put

end VeriTile.Bench.MoeAllToAllSingle2D.Sender
