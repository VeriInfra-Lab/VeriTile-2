import bench.dist.moe.all_to_all_single_2d.Proofs.CombinedLaunch

/-! #1472. Marker writes during staging may change the intermediate state.
Use cell equalities on the send, receive, output and marker regions. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix
open HostBarrier (midBook midMarker)
open Staging (book)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

open VeriTile.Dist.HostBarrier (agentEvents)

theorem middle (p : Params) (w : CellWrites) (rs : List (Fin p.W)) (m : DistState)
    (fresh : FreshMidMarkers p.W m) : FreshMidMarkers p.W (stagedMem p w rs m) := by
  intro r
  rw [staged_cells _ _ _ _ _ (by simp [midMarker,book]),Staging.frame]
  · exact fresh r
  · rintro t _ ⟨k,_,eq⟩
    have := congrArg Addr.region eq
    simp [midMarker,sendAddr] at this

theorem result {rs : List (Fin p.W)} (all : ∀ r, r ∈ rs)
    (cap : p.FitsCapacity) (width : 0 < p.H) (pos : 0 < sms)
    (safe : ∀ d s, Shape p d s rows cols) (mid : FreshMidMarkers p.W init)
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial (stagedMem p w rs init)) cs f)
    (done : Complete f) : Output p init f.mem := by
  have fresh := middle p w rs init mid
  have mark (d : Fin p.W) : (midBook d).release ∈ agentEvents (midProxyOf d) f.history := by
    rw [Shadow.completed safe run done]
    simp [Grid.eventsOf]
  have words (s d : Fin p.W) (i : Nat) (hi : i < p.count s d) (j : Fin p.H) :=
    staged_input p w rs init s (all s) (off := (p.sendOffset s d + i) * p.H + j.val) (by
      apply lt_of_lt_of_le _ (Nat.mul_le_mul_right _
        (show p.sendOffset s d + i + 1 ≤ p.totalSend s by
          have := p.sendOffset_add_le_totalSend s d
          omega))
      rw [Nat.succ_mul]
      omega)
  have compact (s d : Fin p.W) (i : Nat) (hi : i < p.count s d) (j : Fin p.H) :=
    (Shadow.worker_value (s := s) (d := d) cap width pos safe fresh run (done.1 _) i hi j).trans
      (congrArg CopyGrid.copied (words s d i hi j))
  have slots (s d : Fin p.W) (i : Nat) (hi : i < p.count s d) (j : Fin p.H) :=
    (Shadow.released cap width pos safe run d (mark d) s d i hi j).trans (words s d i hi j)
  refine ⟨?_,?_,compact,slots,?_⟩
  · exact fun s d i hi j => (congrArg (fun x : MemCell => (x.readAs .bf16).join.getD 0)
      (compact s d i hi j)).trans (CopyGrid.copied_read _)
  · exact fun s d i hi j => congrArg (fun x : MemCell => (x.readAs .bf16).join.getD 0)
      (slots s d i hi j)
  · intro d off bound
    have outside (r s : Fin p.W) : outAddr d off ∉ writes p r s := by
      rintro ⟨i,j,hi,hj,eq⟩
      have dr : d = r := by simpa [outAddr, Fin.ext_iff] using congrArg Addr.space eq
      subst r
      exact compact_outside hi hj bound (congrArg Addr.offset eq)
    rw [Shadow.frame run safe _ rfl outside,staged_cells _ _ _ _ _ (by simp [outAddr,book])]
    apply Staging.frame
    rintro r _ ⟨k,_,eq⟩
    have := congrArg Addr.region eq
    simp [outAddr,sendAddr] at this


#axiomsClean middle
/--
info: Trust assumptions used by middle:
  none
-/
#guard_msgs in
#print_trust_assumptions middle

#axiomsClean result
/--
info: Trust assumptions used by result:
  none
-/
#guard_msgs in
#print_trust_assumptions result

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined
