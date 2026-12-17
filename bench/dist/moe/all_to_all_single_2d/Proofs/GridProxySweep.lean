import bench.dist.moe.all_to_all_single_2d.Proofs.GridProxyPlan

/-! #1472. Advance D1's mid or trailing barrier in two passes. First
issue through the arrival of every rank, then run the remaining waits,
any stream releases, and the closing segments. -/
namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist Layout SingleCall
open VeriTile.Dist.HostBarrier (agentEvents)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain
open private stays_finished from bench.dist.moe.all_to_all_single_2d.Proofs.GridIssue

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState}
  {cs : Schedule} {f : Config PC}

private theorem sweep_ranks {l : Launch PC} {W : Nat} (goal : Config PC → Fin W → Prop)
    (stable : ∀ {s ys g}, Run l s ys g → ∀ i, goal s i → goal g i)
    (each : ∀ {ys s}, Run l f ys s → ∀ i, ∃ zs g, Run l s zs g ∧ goal g i) :
    ∃ ys g, Run l f ys g ∧ ∀ i, goal g i := by
  have go (xs : List (Fin W)) :
      ∃ ys g, Run l f ys g ∧ ∀ i ∈ xs, goal g i := by
    induction xs with
    | nil => exact ⟨[],f,.nil _,by simp⟩
    | cons i xs ih =>
      obtain ⟨ys,s,first,others⟩ := ih
      obtain ⟨zs,g,rest,done⟩ := each first i
      refine ⟨_,g,chain first rest,?_⟩
      intro j hj
      rcases List.mem_cons.mp hj with rfl | mem
      · exact done
      · exact stable rest _ (others j mem)
  obtain ⟨ys,g,steps,done⟩ := go (List.finRange W)
  exact ⟨ys,g,steps,fun i => done i (List.mem_finRange i)⟩

/-- Each proxy must be able to fire before its arrival and after all
arrivals. No enabledness is required for a proxy waiting for a peer
whose arrival is still missing. -/
theorem sweep (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (trail : Bool)
    (ready : ∀ {us z}, Run (launch p sms w) f us z → ∀ (r : Fin p.W) h t k,
      z.pc (observer trail r) = some (.waiting h t k) →
      ((agentEvents (observer trail r) z.history).length < (throughArrival trail p.W sms).length ∨
        (∀ j : Fin p.W, arrival trail ∈ agentEvents (observer trail j) z.history)) →
      ∃ u, step (launch p sms w) z (.agent (observer trail r)) u) :
    ∃ ys g, Run (launch p sms w) f ys g ∧ ∀ r : Fin p.W, g.pc (observer trail r) = none := by
  let arrived := fun (z : Config PC) (r : Fin p.W) =>
    arrival trail ∈ agentEvents (observer trail r) z.history
  have first : ∃ xs m, Run (launch p sms w) f xs m ∧ ∀ r, arrived m r := by
    refine sweep_ranks arrived (fun rest _ hit => event_stays rest hit) ?_
    intro us z prior r
    obtain ⟨start,prog,noPut⟩ := observer_plan p sms w trail r
    have reached := chain run prior
    obtain ⟨ys,g,steps,_,count,_⟩ :=
      proxy_advance reached start prog noPut (throughArrival trail p.W sms).length
        (fun _ _ tail _ h t k pc lt => ready (chain prior tail) r h t k pc (.inl lt))
    have plan := proxy_state (chain reached steps) start prog noPut
    have part : throughArrival trail p.W sms <+: eventsOf trail p.W sms r := ⟨_,rfl⟩
    have cut : throughArrival trail p.W sms <+: agentEvents (observer trail r) g.history :=
      List.prefix_of_prefix_length_le part plan.pre (by
        rw [count, min_eq_left part.length_le]
        exact le_max_right _ _)
    exact ⟨ys,g,steps,cut.mem (by simp [throughArrival])⟩
  obtain ⟨xs,m,mid,all⟩ := first
  have last : ∃ ys g, Run (launch p sms w) m ys g ∧ ∀ r : Fin p.W,
      g.pc (observer trail r) = none := by
    refine sweep_ranks (fun z (r : Fin p.W) => z.pc (observer trail r) = none)
      (fun rest _ done => stays_finished rest done) ?_
    intro us z prior r
    obtain ⟨start,prog,noPut⟩ := observer_plan p sms w trail r
    obtain ⟨ys,g,steps,_,_,retired⟩ :=
      proxy_advance (chain run (chain mid prior)) start prog noPut
        ((eventsOf trail p.W sms r).length + 1)
        (fun _ _ tail _ h t k pc _ => ready (chain mid (chain prior tail)) r h t k pc
          (.inr fun j => event_stays (chain prior tail) (all j)))
    exact ⟨ys,g,steps,retired (Nat.lt_succ_self _)⟩
  obtain ⟨ys,g,steps,done⟩ := last
  exact ⟨_,g,chain mid steps,done⟩

#axiomsClean sweep_ranks
/--
info: Trust assumptions used by sweep_ranks:
  none
-/
#guard_msgs in
#print_trust_assumptions sweep_ranks

#axiomsClean sweep
/--
info: Trust assumptions used by sweep:
  none
-/
#guard_msgs in
#print_trust_assumptions sweep

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
