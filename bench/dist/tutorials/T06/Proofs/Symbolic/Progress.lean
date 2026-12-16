import bench.dist.tutorials.T06.Proofs.Symbolic.ReadersDone
import bench.dist.tutorials.T06.Proofs.Symbolic.IssueDrain
import bench.dist.tutorials.T06.Proofs.Symbolic.Round

/-! #1811. Once the packets have arrived, a proxy can continue to
its own arrival. Once every proxy has arrived it can retire. -/
namespace VeriTile.Bench.T06.Symbolic.Grid
open VeriTile VeriTile.Dist
open VeriTile.Bench.T06.WholeGrid (proxy)
open VeriTile.Bench.T06.WorldBarrier (arrive waitFor)
open private run_append_dist run_step_one agentEvents agentEvents_append fireHistory AgentPos
  from bench.dist.tutorials.T06.Proofs.WholeGrid
open private actorCost actorCost_decreases stopped_stays
  from bench.dist.tutorials.T06.Proofs.Symbolic.ReadersDone
open private value_eq_sum from VeriTile.Dist.Roster
open private rendezvous_writer from bench.dist.tutorials.T06.Proofs.Symbolic.Round

noncomputable section
variable {L : Nat} {tma : Bool} {rows cols : Nat} {w : CellWrites} {init : DistState}
  {cs : Schedule} {f : Config Nat}

def Arrived (tma : Bool) (rows cols : Nat) (h : History) (r : Fin (2*L)) : Prop :=
  arrive ∈ agentEvents (proxy tma rows cols r.val) h

theorem team_count
    (run : Run (launch L tma rows cols w) ((launch L tma rows cols w).initial init) cs f)
    (all : ∀ r : Fin (2*L), Arrived tma rows cols f.history r) :
    2*L ≤ Counter.value (launch L tma rows cols w).initialCount f.trace (.rendezvous 1) := by
  let members := (ranks L).map (proxy tma rows cols)
  have nodup : members.Nodup :=
    List.nodup_range.map (by intro x y h; simpa [proxy] using h)
  have adds : ∀ x ∈ f.trace, ∀ b, x.2.bump? = some b → b.counter = .rendezvous 1 →
      x.1 ∈ members ∧ b.op = .add ∧ b.amount = 1 := by
    intro x hx b hb eq
    obtain ⟨o,ho,ev⟩ := List.mem_filterMap.mp hx
    obtain ⟨mem,hit,_⟩ := rendezvous_writer run ho ev hb eq
    rw [hit] at hb
    cases hb
    exact ⟨mem,rfl,rfl⟩
  have pos : ∀ a ∈ members, 0 < Trace.arrivals f.trace a (.rendezvous 1) := by
    intro a ha
    obtain ⟨q,hq,rfl⟩ := List.mem_map.mp ha
    have mem := all ⟨q,List.mem_range.mp hq⟩
    obtain ⟨o,ho,hit⟩ := List.mem_filterMap.mp mem
    cases o with
    | segment | delivered => cases hit
    | issued a x =>
      simp only [Option.ite_none_right_eq_some, Option.some.injEq] at hit
      obtain ⟨rfl, ev⟩ := hit
      have shape := issued_shape run _ x ho
      rw [ev] at shape
      rw [shape] at ho
      exact List.countP_pos_iff.mpr ⟨(proxy tma rows cols q,arrive),List.mem_filterMap.mpr ⟨_,ho,rfl⟩,by simp [arrive,Event.bump?]⟩
  have lower (xs : List Agent) (sub : xs ⊆ members) :
      xs.length ≤ (xs.map fun a => Trace.arrivals f.trace a (.rendezvous 1)).sum := by
    induction xs with
    | nil => simp
    | cons a rest ih =>
      have ha := pos a (sub List.mem_cons_self)
      have hr := ih (fun _ h => sub (List.mem_cons_of_mem _ h))
      rw [List.length_cons, List.map_cons, List.sum_cons]
      omega
  have total := lower members (fun _ h => h)
  have len : members.length = 2*L := by simp [members,ranks]
  rw [value_eq_sum nodup adds, ← len]
  exact total.trans (Nat.le_add_left ..)

theorem proxy_wait_arrived (r : Fin (2*L)) {pc : Nat}
    (hit : (script L tma rows cols (proxy tma rows cols r.val))[pc]? = some (waitAll L))
    (seen : agentEvents (proxy tma rows cols r.val) f.history =
      (script L tma rows cols (proxy tma rows cols r.val)).take pc) :
    Arrived tma rows cols f.history r := by
  rw [script_proxy] at hit seen
  have lt : (ranks L).length < pc := by
    by_contra! h
    rcases lt_or_eq_of_le h with below | rfl
    · rw [List.getElem?_append_left (by simpa using below), List.getElem?_map] at hit
      obtain ⟨_,_,bad⟩ := Option.map_eq_some_iff.mp hit
      cases bad
    · rw [List.getElem?_append_right (by simp), List.length_map, Nat.sub_self] at hit
      cases hit
  unfold Arrived
  rw [seen]
  exact List.mem_of_getElem? (i := (ranks L).length)
    (by rw [List.getElem?_take_of_lt lt, List.getElem?_append_right (by simp),
            List.length_map, Nat.sub_self]; rfl)

private theorem proxy_enabled {srcWords ownWords}
    (valid : ValidInit (L := L) rows cols init srcWords ownWords)
    (run : Run (launch L tma rows cols w) ((launch L tma rows cols w).initial init) cs f)
    (empty : f.pending = [])
    (del : ∀ q : Fin (2*L), (deliveries (Symbolic.sender q) f.history).length = 1)
    (r : Fin (2*L))
    (allow : Arrived tma rows cols f.history r → ∀ q : Fin (2*L), Arrived tma rows cols f.history q)
    {cursor} (pc : f.pc (proxy tma rows cols r.val) = some cursor) :
    ∃ z, step (launch L tma rows cols w) f (.agent (proxy tma rows cols r.val)) z := by
  let a := proxy tma rows cols r.val
  by_contra stuck
  refine whole_grid_no_fault valid run (.inl ⟨a,cursor,pc,stuck,?_⟩)
  cases cursor with
  | ready => trivial
  | waiting x xs k =>
    have pos := run_agentPos run (proxy tma rows cols r.val)
    rw [pc] at pos
    obtain ⟨idx,e,hit,rfl,rfl,_,seen⟩ := pos
    rintro ⟨_, pre, y, post, mid, vs, eq, group, _, _, block⟩
    have len := congrArg List.length eq
    simp only [List.length_append, List.length_cons, List.length_nil] at len
    have empty : pre = [] := List.length_eq_zero_iff.mp (by omega)
    subst pre
    cases group
    simp only [List.nil_append, List.cons.injEq] at eq
    obtain ⟨rfl,_⟩ := eq
    rcases block with fence | ⟨c,cmp,n,m,actual,_,wait,read,disabled⟩
    · rcases fence with ⟨o,ho,_⟩ | ⟨_,o,ho,_⟩ <;>
        rw [empty] at ho <;> contradiction
    change e = .wait c cmp n m at wait
    have mem := List.mem_of_getElem? hit
    rw [script_proxy] at mem
    simp only [List.mem_append,List.mem_map,ranks,List.mem_range,List.mem_cons,List.not_mem_nil,or_false] at mem
    rcases mem with ⟨i,hi,rfl⟩ | rfl | rfl | rfl
    · simp only [waitFor, Event.wait.injEq] at wait
      obtain ⟨rfl,rfl,rfl,rfl⟩ := wait
      let q : Fin (2*L) := ⟨i,hi⟩
      have cnt := delivery_count run (Symbolic.sender q) f.history (fun _ h => h)
      rw [del q] at cnt
      change some (Counter.value (fun _ => 0) f.trace (.delivered (Symbolic.sender q))) = some actual at read
      cases Option.some.inj read
      apply disabled
      exact cnt.ge
    · cases wait
    · simp only [waitAll, Event.wait.injEq] at wait
      obtain ⟨rfl,rfl,rfl,rfl⟩ := wait
      have cnt := team_count run (allow (proxy_wait_arrived r hit seen))
      change some (Counter.value (fun _ => 0) f.trace (.rendezvous 1)) = some actual at read
      cases Option.some.inj read
      exact disabled cnt
    · cases wait

private theorem arrived_stays {s t : Config Nat} {l : Launch Nat}
    (path : Run l s cs t) {r : Fin (2*L)}
    (arr : Arrived tma rows cols s.history r) : Arrived tma rows cols t.history r := by
  obtain ⟨ext, eq⟩ := path.history_ext
  unfold Arrived
  rw [eq, agentEvents_append]
  exact List.mem_append_left _ arr

private theorem all_delivered_stays {s : Config Nat} {ds}
    (run : Run (launch L tma rows cols w) ((launch L tma rows cols w).initial init) cs f)
    (path : Run (launch L tma rows cols w) s ds f)
    (del : ∀ q : Fin (2*L), (deliveries (Symbolic.sender q) s.history).length = 1) :
    f.pending = [] ∧ ∀ q : Fin (2*L), (deliveries (Symbolic.sender q) f.history).length = 1 := by
  obtain ⟨ext,eq⟩ := path.history_ext
  have both (r : Fin (2*L)) :
      (pendingFor (Symbolic.sender r) f.pending).length = 0 ∧
      (deliveries (Symbolic.sender r) f.history).length = 1 := by
    have le := packet_bound run r
    have one := del r
    rw [eq] at le ⊢
    unfold deliveries at *
    rw [List.filterMap_append,List.length_append] at le ⊢
    omega
  refine ⟨List.eq_nil_iff_forall_not_mem.mpr ?_, fun q => (both q).2⟩
  intro o ho
  obtain ⟨r,eq⟩ := (inputs_of_run run).pending o ho
  have owner : o.owner = Symbolic.sender r := by rw [eq]; rfl
  have mem : o.transfer ∈ pendingFor (Symbolic.sender r) f.pending :=
    List.mem_filterMap.mpr ⟨o,ho,by simp [owner]⟩
  have pos := List.length_pos_of_mem mem
  rw [(both r).1] at pos
  contradiction

/-- First sweep up to the arrivals, then sweep to the ends of the scripts.
The second sweep needs the arrivals of the whole team in its starting history. -/
private theorem sweep {srcWords ownWords}
    (valid : ValidInit (L := L) rows cols init srcWords ownWords)
    (run : Run (launch L tma rows cols w) ((launch L tma rows cols w).initial init) cs f)
    (del : ∀ q : Fin (2*L), (deliveries (Symbolic.sender q) f.history).length = 1)
    (finish : Bool) (prior : finish = Bool.true → ∀ r : Fin (2*L), Arrived tma rows cols f.history r) :
    ∃ ys t, Run (launch L tma rows cols w) f ys t ∧ ∀ r : Fin (2*L),
      if finish then t.pc (proxy tma rows cols r.val) = none else Arrived tma rows cols t.history r := by
  let l := launch L tma rows cols w
  let goal (s : Config Nat) (r : Fin (2*L)) :=
    if finish then s.pc (proxy tma rows cols r.val) = none else Arrived tma rows cols s.history r
  have stable {s t : Config Nat} {ds} (p : Run l s ds t) {r : Fin (2*L)}
      (g : goal s r) : goal t r := by
    unfold goal at *
    by_cases h : finish = Bool.true
    · rw [if_pos h] at g ⊢
      exact stopped_stays p g
    · rw [if_neg h] at g ⊢
      exact arrived_stays p g
  have one (r : Fin (2*L)) {s : Config Nat} {ds} (p : Run l f ds s) :
      ∃ ys t, Run l s ys t ∧ goal t r := by
    let a := proxy tma rows cols r.val
    let fuel (u : Config Nat) := actorCost (script L tma rows cols a).length (u.pc a)
    induction eq : fuel s using Nat.strong_induction_on generalizing s ds with
    | _ n ih =>
      by_cases done : goal s r
      · exact ⟨[],s,.nil _,done⟩
      have pre := run_append_dist run p
      cases pc : s.pc (proxy tma rows cols r.val) with
      | none =>
        have pos := run_agentPos pre (proxy tma rows cols r.val)
        rw [pc] at pos
        exfalso
        apply done
        unfold goal
        split
        · exact pc
        · unfold Arrived
          rw [show agentEvents _ _ = _ from pos,script_proxy]
          simp
      | some c =>
        obtain ⟨empty,ds'⟩ := all_delivered_stays pre p del
        obtain ⟨u,step⟩ := proxy_enabled valid pre empty ds' r (by
          intro arr q
          by_cases h : finish = Bool.true
          · exact arrived_stays p (prior h q)
          · exact False.elim (done (by simpa [goal,h] using arr))) pc
        have lt : fuel u < n := eq ▸ (show fuel u < fuel s from actorCost_decreases pre step)
        obtain ⟨ys,t,more,g⟩ := ih (fuel u) lt (run_append_dist p (run_step_one step)) rfl
        exact ⟨.agent a :: ys,t,.cons step more,g⟩
  have visit (rs : List (Fin (2*L))) {s : Config Nat} {ds} (p : Run l f ds s) :
      ∃ ys t, Run l s ys t ∧ ∀ r ∈ rs, goal t r := by
    induction rs generalizing s ds with
    | nil => exact ⟨[],s,.nil _,by simp⟩
    | cons r rs ih =>
      obtain ⟨ys,u,path,g⟩ := one r p
      obtain ⟨zs,t,more,tail⟩ := ih (run_append_dist p path)
      refine ⟨ys ++ zs,t,run_append_dist path more,fun q h => ?_⟩
      rcases List.mem_cons.mp h with rfl | later
      · exact stable more g
      · exact tail q later
  obtain ⟨ys,t,path,g⟩ := visit (List.finRange (2*L)) (.nil _)
  exact ⟨ys,t,path,fun r => g r (List.mem_finRange r)⟩

/-- Every reachable prefix admits a finite completing extension. No fairness assumption. -/
theorem whole_grid_can_complete {srcWords ownWords}
    (valid : ValidInit (L := L) rows cols init srcWords ownWords) :
    CanCompleteFromEveryPrefix (launch L tma rows cols w) init := by
  intro cs f run
  obtain ⟨xs,s,issue,_,del⟩ := issue_drain run
  have pre := run_append_dist run issue
  obtain ⟨ys,t,arrive,all⟩ := sweep valid pre del Bool.false (by simp)
  have post := run_append_dist pre arrive
  obtain ⟨zs,u,halt,stop⟩ := sweep valid post (all_delivered_stays post arrive del).2 Bool.true
    (fun _ r => by simpa using all r)
  obtain ⟨rest,g,path,done⟩ := readers_done valid (run_append_dist post halt)
    (fun r => by simpa using stop r)
  exact ⟨_,g,run_append_dist issue (run_append_dist arrive (run_append_dist halt path)),done⟩

end

#axiomsClean team_count
/--
info: Trust assumptions used by team_count:
  none
-/
#guard_msgs in
#print_trust_assumptions team_count

#axiomsClean proxy_wait_arrived
/--
info: Trust assumptions used by proxy_wait_arrived:
  none
-/
#guard_msgs in
#print_trust_assumptions proxy_wait_arrived

#axiomsClean proxy_enabled
/--
info: Trust assumptions used by proxy_enabled:
  none
-/
#guard_msgs in
#print_trust_assumptions proxy_enabled

#axiomsClean arrived_stays
/--
info: Trust assumptions used by arrived_stays:
  none
-/
#guard_msgs in
#print_trust_assumptions arrived_stays

#axiomsClean all_delivered_stays
/--
info: Trust assumptions used by all_delivered_stays:
  none
-/
#guard_msgs in
#print_trust_assumptions all_delivered_stays

#axiomsClean sweep
/--
info: Trust assumptions used by sweep:
  none
-/
#guard_msgs in
#print_trust_assumptions sweep

#axiomsClean whole_grid_can_complete
/--
info: Trust assumptions used by whole_grid_can_complete:
  none
-/
#guard_msgs in
#print_trust_assumptions whole_grid_can_complete

end VeriTile.Bench.T06.Symbolic.Grid
