import bench.dist.moe.all_to_all_single_2d.Proofs.MixedPositions

/-! #1472. Staging writes do not reset a delivery counter or
middle marker. Transfer tickets do not affect the additive check. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix
open HostBarrier (midBook midMarker)
open Staging (book)
open Shadow (packet)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

theorem Index.adds {W : Nat} {h k : History} (idx : Index W h k) (c : Counter)
    (other : ∀ q, c = .word q → q.region ≠ "send_buf")
    (ok : ∀ o ∈ k, o.onlyAddsTo c) : ∀ o ∈ h, o.onlyAddsTo c := by
  intro x hx
  by_cases ex : Extra W x
  · cases ex with
    | work r n =>
      rintro q eq ⟨i,_,rfl⟩
      exact other _ eq rfl
    | idle => exact fun _ _ hit => hit
    | release => exact fun _ => ⟨rfl,by intro h; cases h⟩
    | acquire => trivial
  obtain ⟨j,seen⟩ := List.mem_iff_getElem?.mp hx
  obtain ⟨i,y,hit,_,pair⟩ := idx.back j x seen ex
  have good := ok y (List.mem_of_getElem? hit)
  cases pair <;> exact good

theorem middle_fresh (p : Params) (mid : FreshMidMarkers p.W init) :
    FreshMidMarkers p.W (Staging.ready p init) := by
  intro r
  unfold Staging.ready
  rw [Staging.frame]
  · exact mid r
  · rintro i _ ⟨k,_,he⟩
    have := congrArg Addr.region he
    simp [midMarker,sendAddr] at this


#axiomsClean Index.adds
/--
info: Trust assumptions used by Index.adds:
  none
-/
#guard_msgs in
#print_trust_assumptions Index.adds

#axiomsClean middle_fresh
/--
info: Trust assumptions used by middle_fresh:
  none
-/
#guard_msgs in
#print_trust_assumptions middle_fresh

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
