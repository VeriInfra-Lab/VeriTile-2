import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveShadowPost

/-! #1472. Schedule the remaining trailing proxies after an arbitrary
prefix. The extension must use only control agents so that it can be
lifted without ever scheduling the disabled aggregate copies. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (midBook midMarker)
open VeriTile.Dist.HostBarrier (agentEvents)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

open Grid
open private stays_finished from bench.dist.moe.all_to_all_single_2d.Proofs.GridIssue

def Only (ok : Agent → Prop) (xs : Schedule) : Prop :=
  ∀ c ∈ xs, ∃ a, c = .agent a ∧ ok a

theorem Only.join {ok : Agent → Prop} {xs ys : Schedule} (a : Only ok xs) (b : Only ok ys) :
    Only ok (xs ++ ys) := fun c h => (List.mem_append.mp h).elim (a c) (b c)

theorem visit {I : Type} {l : Launch PC} {ok : Agent → Prop}
    (xs : List I) (goal : Config PC → I → Prop)
    (stable : ∀ {z ys u}, Run l z ys u → ∀ i, goal z i → goal u i)
    (each : ∀ {ys z}, Run l f ys z → Only ok ys → ∀ i, ∃ zs u,
      Run l z zs u ∧ (∃ a, ok a ∧ ∀ c ∈ zs, c = .agent a) ∧ goal u i) :
    ∃ ys u, Run l f ys u ∧ Only ok ys ∧ ∀ i ∈ xs, goal u i := by
  induction xs with
  | nil => exact ⟨[],f,.nil _,by simp [Only],by simp⟩
  | cons i xs ih =>
    obtain ⟨ys,z,left,ls,old⟩ := ih
    obtain ⟨zs,u,right,⟨a,good,only⟩,done⟩ := each left ls i
    refine ⟨_,u,chain left right,ls.join (fun c h => ⟨a,only c h,good⟩),?_⟩
    intro j hj
    rcases List.mem_cons.mp hj with rfl | h
    · exact done
    · exact stable right _ (old _ h)

theorem trail_finish
    (run : Run (Grid.launch p sms w) ((Grid.launch p sms w).initial init) cs f)
    (sent : Sent p sms w f) (fresh : FreshMidMarkers p.W init) :
    ∃ ys z, Run (Grid.launch p sms w) f ys z ∧ Only (fun a => control p.W a = true) ys ∧
      ∀ r : Fin p.W, z.pc (trailProxyOf r) = none := by
  let arrived := fun (z : Config PC) (r : Fin p.W) =>
    arrival true ∈ agentEvents (observer true r) z.history
  have ready {us z} (ext : Run (Grid.launch p sms w) f us z) :=
    observer_ready (chain run ext) (sent.stable run ext) fresh true
  have allowed (r : Fin p.W) : control p.W (observer true r) = true := by
    simp [control,observer,roleOf_trail]
  let ok := fun a => control p.W a = true
  have first : ∃ xs m, Run (Grid.launch p sms w) f xs m ∧ Only ok xs ∧
      ∀ r ∈ List.finRange p.W, arrived m r := by
    refine visit _ arrived (fun rest _ hit => event_stays rest hit) ?_
    intro us z prior _ r
    obtain ⟨start,prog,noPut⟩ := observer_plan p sms w true r
    have reached := chain run prior
    obtain ⟨ys,g,steps,only,count,_⟩ :=
      proxy_advance reached start prog noPut (throughArrival true p.W sms).length
        (fun _ _ tail _ h t k pc lt => ready (chain prior tail) r h t k pc (.inl lt))
    have plan := proxy_state (chain reached steps) start prog noPut
    have part : throughArrival true p.W sms <+: eventsOf true p.W sms r := ⟨_,rfl⟩
    have cut : throughArrival true p.W sms <+: agentEvents (observer true r) g.history :=
      List.prefix_of_prefix_length_le part plan.pre (by
        rw [count, min_eq_left part.length_le]
        exact le_max_right _ _)
    exact ⟨ys,g,steps,⟨_,allowed r,only⟩,cut.mem (by simp [throughArrival])⟩
  obtain ⟨xs,m,mid,nm,all⟩ := first
  have last : ∃ ys g, Run (Grid.launch p sms w) m ys g ∧ Only ok ys ∧
      ∀ r ∈ List.finRange p.W, g.pc (observer true r) = none := by
    refine visit _ (fun z (r : Fin p.W) => z.pc (observer true r) = none)
      (fun rest _ done => stays_finished rest done) ?_
    intro us z prior _ r
    obtain ⟨start,prog,noPut⟩ := observer_plan p sms w true r
    obtain ⟨ys,g,steps,only,_,retired⟩ :=
      proxy_advance (chain run (chain mid prior)) start prog noPut
        ((eventsOf true p.W sms r).length + 1)
        (fun _ _ tail _ h t k pc _ => ready (chain mid (chain prior tail)) r h t k pc
          (.inr fun j => event_stays (chain prior tail) (all j (List.mem_finRange j))))
    exact ⟨ys,g,steps,⟨_,allowed r,only⟩,retired (Nat.lt_succ_self _)⟩
  obtain ⟨ys,g,steps,ns,done⟩ := last
  exact ⟨_,g,chain mid steps,nm.join ns,fun r => done r (List.mem_finRange r)⟩


#axiomsClean Only.join
/--
info: Trust assumptions used by Only.join:
  none
-/
#guard_msgs in
#print_trust_assumptions Only.join

#axiomsClean visit
/--
info: Trust assumptions used by visit:
  none
-/
#guard_msgs in
#print_trust_assumptions visit

#axiomsClean trail_finish
/--
info: Trust assumptions used by trail_finish:
  none
-/
#guard_msgs in
#print_trust_assumptions trail_finish

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
