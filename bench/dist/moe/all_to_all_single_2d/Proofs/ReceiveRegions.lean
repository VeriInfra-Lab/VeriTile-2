import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveAccess

/-! #1472. Partition accesses by region. Only the addressed rank
accesses each marker, with GPU scope. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (midBook midMarker)
open VeriTile.Dist.HostBarrier (agentEvents)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

open HostBarrier (sendAgent)

theorem by_region (safe : ∀ d s, Shape p d s rows cols)
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs f)
    {i : Nat} {x : Occurrence} {q : Addr} {k : AccessKind} {m : Mode}
    (hi : f.history[i]? = some x) (acc : x.access q k m) :
    (q.region = "send_buf" ∧ k = .load) ∨
    (q.region = "D1.mid.stream" ∧ q.space = .global x.owner.rankOf ∧ ∃ o, m = .atomic .gpu o) ∨
    (q.region = "output" ∧ ∃ d s : Fin p.W,
      x = .segment (worker d s) (reads p d s) (writes p d s) ∧ q ∈ writes p d s) ∨
    (q.region = "recv_buf" ∧ (
      (∃ d s : Fin p.W, x = .segment (worker d s) (reads p d s) (writes p d s) ∧
        k = .load ∧ q.space = .global d.val ∧ (reads p d s).Nonempty) ∨
      (∃ s d pid : Fin p.W, ∃ start, x = .delivered (sendAgent s pid) (Grid.transfer p s pid d) start ∧
        d ∈ Grid.targets p.W sms pid ∧ ∃ j < p.count s d * p.H, q = p.recvCell s d j))) := by
  rcases classify_access safe run hi acc with
    ⟨d,s,rfl,⟨rfl,_,r⟩ | ⟨_,_,v⟩⟩ |
    ⟨d,rfl,rfl,_,rfl⟩ | ⟨d,s,rfl,rfl,_,rfl⟩ |
    ⟨s,d,pid,t,rfl,target,⟨_,_,j,hj,rfl⟩ | ⟨rfl,_,j,hj,rfl⟩⟩
  · have nonempty : (reads p d s).Nonempty := ⟨q,r⟩
    obtain ⟨_,_,_,_,rfl⟩ := r
    exact .inr (.inr (.inr ⟨rfl,.inl ⟨d,s,rfl,rfl,rfl,nonempty⟩⟩))
  · have reg : q.region = "output" := by obtain ⟨_,_,_,_,rfl⟩ := v; rfl
    exact .inr (.inr (.inl ⟨reg,d,s,rfl,v⟩))
  · exact .inr (.inl ⟨rfl,rfl,_,rfl⟩)
  · exact .inr (.inl ⟨rfl,rfl,_,rfl⟩)
  · exact .inr (.inr (.inr ⟨rfl,.inr ⟨s,d,pid,t,rfl,target,j,hj,rfl⟩⟩))
  · exact .inl ⟨rfl,rfl⟩


#axiomsClean by_region
/--
info: Trust assumptions used by by_region:
  none
-/
#guard_msgs in
#print_trust_assumptions by_region

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
