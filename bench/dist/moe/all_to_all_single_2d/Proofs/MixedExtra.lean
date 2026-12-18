import bench.dist.moe.all_to_all_single_2d.Proofs.MixedPositions

/-! #1472. An erased access is an input read, a write to the
local send buffer, or an atomic operation on the local stage marker. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix
open HostBarrier (midBook midMarker)
open Staging (book)
open Shadow (packet)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

theorem Extra.access {W : Nat} {x : Occurrence} {q : Addr} {k : AccessKind} {m : Mode}
    (ex : Extra W x) (ax : x.access q k m) :
    (q.region = "input_tensor" ∧ k = .load) ∨
    (q.region = "send_buf" ∧ ∃ r : Fin W, ∃ rd wr, x = .segment (copyAgentOf r) rd wr ∧
      q.space = .global r.val ∧ q ∈ wr) ∨
    (q.region = "D1.stage.stream" ∧ q.space = .global x.owner.rankOf ∧
      ∃ o, m = .atomic .gpu o) := by
  cases ex with
  | idle => cases k <;> cases m <;> cases ax
  | work r n =>
    cases k <;> cases m <;> try contradiction
    · obtain ⟨i,_,rfl⟩ := ax
      exact .inl ⟨rfl,rfl⟩
    · refine .inr (.inl ⟨?_,r,_,_,rfl,?_,ax⟩) <;> obtain ⟨i,_,rfl⟩ := ax <;> rfl
  | release =>
    simp [Occurrence.access,book,CurrentStreamOrder.Bookkeeping.release,Event.accesses,
      Bump.accesses] at ax
    obtain ⟨_,rfl,rfl⟩ := ax
    exact .inr (.inr ⟨rfl,rfl,_,rfl⟩)
  | acquire =>
    simp [Occurrence.access,book,CurrentStreamOrder.Bookkeeping.acquire,Event.accesses] at ax
    obtain ⟨_,rfl,rfl⟩ := ax
    exact .inr (.inr ⟨rfl,rfl,_,rfl⟩)

theorem kept {W : Nat} {h k : History} {i : Nat} {x : Occurrence}
    {q : Addr} {kind : AccessKind} {m : Mode} (idx : Index W h k)
    (seen : h[i]? = some x) (ax : x.access q kind m) (ne : ¬ Extra W x) :
    ∃ j y, k[j]? = some y ∧ idx.pos j = i ∧ y.access q kind m ∧ y.owner = x.owner := by
  obtain ⟨j,y,hit,eq,twin⟩ := idx.back i x seen ne
  cases twin <;> exact ⟨j,_,hit,eq,ax,rfl⟩


#axiomsClean Extra.access
/--
info: Trust assumptions used by Extra.access:
  none
-/
#guard_msgs in
#print_trust_assumptions Extra.access

#axiomsClean kept
/--
info: Trust assumptions used by kept:
  none
-/
#guard_msgs in
#print_trust_assumptions kept

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
