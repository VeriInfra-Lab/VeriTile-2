import bench.dist.moe.all_to_all_single_2d.Proofs.MixedSync

/-! D1 #1472. Even before all transfers have been delivered, the
only possible in-flight destinations are receive slots. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix

variable {p : Params} {rows cols sms : Nat} {w : CellWrites}
  {init : DistState} {cs : Schedule} {f g : Config PC}

open private Grid.trace_balance from bench.dist.moe.all_to_all_single_2d.Proofs.GridClear

theorem clear (safe : ∀ d s, Shape p d s rows cols)
    (reach : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial (Staging.ready p init)) cs g)
    (rel : Rel p (Grid.launch p sms w) f g)
    (q : Addr) (ne : q.region ≠ "recv_buf") : ¬ InFlight f.trace q := by
  obtain ⟨_,u,path,shadow⟩ := Shadow.project safe reach
  rw [Log.flight (x := f.toMachine) (y := g.toMachine) rel.log,
    Shadow.Match.flight (x := g.toMachine) (y := u.toMachine) shadow.log]
  rintro ⟨t,outstanding,hit⟩
  have counts := Grid.trace_balance path t
  change u.trace.countP (fun x => x.2 = .initiate t) =
    u.trace.countP (fun x => x.2 = .complete t) + u.pending.countP (fun o => o.transfer = t) at counts
  unfold Transfer.pending at outstanding
  have pos : 0 < u.pending.countP (fun o => o.transfer = t) := by omega
  obtain ⟨o,ho,eq⟩ := List.countP_pos_iff.mp pos
  obtain ⟨s,i,d,_,_,tr⟩ := Grid.pending_route path o ho
  rw [← of_decide_eq_true eq,tr] at hit
  obtain ⟨_,_,rfl⟩ := List.mem_map.mp hit
  exact ne rfl

#axiomsClean clear
/--
info: Trust assumptions used by clear:
  none
-/
#guard_msgs in
#print_trust_assumptions clear

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
