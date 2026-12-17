import bench.dist.tutorials.T06.Proofs.Nodes.NoFault

/-! Once the team of proxies has returned, every remaining K12/K13/K14
CTA can finish. Neither a positive reader count nor a nonempty shard is
needed. This argument does not schedule the proxies themselves. -/
namespace VeriTile.Bench.T06.Nodes.Grid
open VeriTile VeriTile.Dist
open VeriTile.Bench.T06.WholeGrid (numReaders proxy)
open private run_append_dist run_step_one agentEvents AgentPos
  from bench.dist.tutorials.T06.Proofs.WholeGrid

noncomputable section
variable {N L : Nat} {tma : Bool} {rows cols : Nat} {w : CellWrites} {init : DistState}
  {cs : Schedule} {f : Config Nat}

/-- A proxy that has returned released its marker and waited for every
issuer. In particular none of its own rank's N−1 packets can still be pending. -/
private theorem proxy_retired
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (r : Fin (N*L)) (stop : f.pc (proxy tma rows cols r.val) = none) :
    released tma rows cols r ∈ f.history ∧
      (pendingFor (Nodes.sender r) f.pending).length = 0 := by
  let a := proxy tma rows cols r.val
  have pos := run_agentPos run a
  rw [show f.pc a = none from stop] at pos
  change agentEvents a f.history = script N L tma rows cols a at pos
  obtain ⟨p, _, seen⟩ := locate _ _ (issued_shape run a)
  rw [pos] at seen
  have rel : f.history[p (N*L+2)]? = some (released tma rows cols r) := by
    apply seen _ (book tma rows cols r).release
    unfold a
    rw [script_proxy, List.getElem?_append_right (by simp [ranks])]
    simp [ranks]
  obtain ⟨_,_,wait⟩ := release_follows_wait run r r rel
  exact ⟨List.mem_of_getElem? rel, retired run r wait⟩

theorem pending_nil_after_proxies
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (proxies : ∀ r : Fin (N*L), f.pc (proxy tma rows cols r.val) = none) :
    f.pending = [] := by
  apply List.eq_nil_iff_forall_not_mem.mpr
  intro o ho
  obtain ⟨r,_,eq⟩ := (inputs_of_run run).pending o ho
  have owner : o.owner = Nodes.sender r := by rw [eq]; rfl
  have mem : o.transfer ∈ pendingFor (Nodes.sender r) f.pending :=
    List.mem_filterMap.mpr ⟨o,ho,by simp [owner]⟩
  have pos := List.length_pos_of_mem mem
  rw [(proxy_retired run r (proxies r)).2] at pos
  exact (Nat.lt_irrefl 0) pos

private theorem stopped_stays {s u : Config Nat} {l : Launch Nat}
    (path : Run l s cs u) {a : Agent} (stop : s.pc a = none) : u.pc a = none := by
  induction path with
  | nil => exact stop
  | cons one _ ih =>
    apply ih
    cases one with
    | @segment b _ _ _ atPC | @fire b _ _ _ _ _ atPC =>
      have ne : a ≠ b := by rintro rfl; rw [stop] at atPC; contradiction
      exact (Function.update_of_ne ne _ _).trans stop
    | deliver => exact stop

private theorem after_proxies_enabled {words}
    (valid : ValidInit (N := N) (L := L) rows cols init words)
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (proxies : ∀ r : Fin (N*L), f.pc (proxy tma rows cols r.val) = none)
    {a : Agent} {cursor} (pc : f.pc a = some cursor) :
    ∃ z, step (launch N L tma rows cols w) f (.agent a) z := by
  by_contra stuck
  refine whole_grid_no_fault valid run (.inl ⟨a,cursor,pc,stuck,?_⟩)
  cases cursor with
  | ready => trivial
  | waiting x xs k =>
    have pos := run_agentPos run a
    rw [pc] at pos
    obtain ⟨idx,e,hit,rfl,rfl,_,_⟩ := pos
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
        rw [pending_nil_after_proxies run proxies] at ho <;> contradiction
    change e = .wait c cmp n m at wait
    have mem := List.mem_of_getElem? hit
    have active : isActive N L tma rows cols a = Bool.true := by
      cases ha : isActive N L tma rows cols a
      · rw [script_inactive tma rows cols a ha] at mem; contradiction
      · rfl
    obtain ⟨r,acq⟩ : ∃ r : Fin (N*L), e = (book tma rows cols r).acquire := by
      rcases active_cases active with ⟨r,rfl⟩ | ⟨r,pid,hp,hl,rfl⟩ | ⟨r,rfl⟩
      · have notIssue : e ∉ issues r (rows * cols) := by
          intro h
          obtain ⟨i,he⟩ := (issue_iff r _ e).mp h
          rw [he] at wait
          contradiction
        by_cases hn : 0 < numReaders tma rows cols
        · rw [script_sender_pos tma rows cols hn r, List.mem_append, List.mem_singleton] at mem
          exact ⟨r,mem.resolve_left notIssue⟩
        · rw [script_sender_zero tma rows cols (by omega) r] at mem
          exact False.elim (notIssue mem)
      · rw [script_reader_pos tma rows cols r hp hl, List.mem_singleton] at mem
        exact ⟨r,mem⟩
      · rw [proxies r] at pc; contradiction
    rw [acq] at wait
    simp only [book, CurrentStreamOrder.Bookkeeping.acquire, Event.wait.injEq] at wait
    obtain ⟨rfl,rfl,rfl,rfl⟩ := wait
    obtain ⟨v,cell,enabled⟩ := marker_value run r (valid.fresh r)
    change (f.mem.cell (marker r)).readAs .nat = some actual at read
    cases Option.some.inj (read.symm.trans cell)
    exact disabled (enabled (proxy_retired run r (proxies r)).1)

/-- One final segment plus a segment and a firing per remaining event.
For waiting cursors the script dictates the same next PC for all values. -/
private def actorCost (len : Nat) : Option (Cursor Nat) → Nat
  | none => 0
  | some (.ready pc) => 2 * (len - pc) + 1
  | some (.waiting _ _ k) => 2 * (len + 1 - k [])

private theorem actorCost_decreases {a : Agent} {z : Config Nat}
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (one : step (launch N L tma rows cols w) f (.agent a) z) :
    let n := (script N L tma rows cols a).length
    actorCost n (z.pc a) < actorCost n (f.pc a) := by
  have pos := run_agentPos run a
  cases one with
  | @segment _ pc _ _ atPC =>
    simp only [Function.update_self, atPC, launch, actorCost]
    cases hit : (script N L tma rows cols a)[pc]? <;>
      simp only [Next.cursor] <;> omega
  | @fire _ x xs k final vs atPC =>
    rw [atPC] at pos
    obtain ⟨idx,_,hit,_,_,next,_⟩ := pos
    have lt := (List.getElem?_eq_some_iff.mp hit).1
    simp only [Function.update_self, atPC, actorCost, next]
    omega

private theorem finish_cta {words}
    (valid : ValidInit (N := N) (L := L) rows cols init words)
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (proxies : ∀ r : Fin (N*L), f.pc (proxy tma rows cols r.val) = none)
    (a : Agent) :
    ∃ ys t, Run (launch N L tma rows cols w) f ys t ∧ t.pc a = none := by
  let fuel (s : Config Nat) := actorCost (script N L tma rows cols a).length (s.pc a)
  induction eq : fuel f using Nat.strong_induction_on generalizing f cs with
  | _ n ih =>
    cases pc : f.pc a with
    | none => exact ⟨[], f, .nil _, pc⟩
    | some c =>
      obtain ⟨u,one⟩ := after_proxies_enabled valid run proxies pc
      have lt : fuel u < n := eq ▸ (show fuel u < fuel f from actorCost_decreases run one)
      have path := run_step_one one
      obtain ⟨ys,t,more,stop⟩ := ih (fuel u) lt (run_append_dist run path)
        (fun r => stopped_stays path (proxies r)) rfl
      exact ⟨.agent a :: ys,t,.cons one more,stop⟩

/-- After the proxy PCs are all gone, no further premise about packets,
stream markers or the reader count is needed for a completing suffix. -/
theorem readers_done {words}
    (valid : ValidInit (N := N) (L := L) rows cols init words)
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (proxies : ∀ r : Fin (N*L), f.pc (proxy tma rows cols r.val) = none) :
    ∃ rest g, Run (launch N L tma rows cols w) f rest g ∧ Complete g := by
  let l := launch N L tma rows cols w
  have drain (agents : List Agent) {s : Config Nat} {ds}
      (pre : Run l (l.initial init) ds s)
      (halt : ∀ r : Fin (N*L), s.pc (proxy tma rows cols r.val) = none) :
      ∃ ys t, Run l s ys t ∧ ∀ a ∈ agents, t.pc a = none := by
    induction agents generalizing s ds with
    | nil => exact ⟨[],s,.nil _,by simp⟩
    | cons a tail ih =>
      obtain ⟨ys,u,path,stop⟩ := finish_cta valid pre halt a
      obtain ⟨zs,t,more,done⟩ := ih (run_append_dist pre path)
        (fun r => stopped_stays path (halt r))
      refine ⟨ys ++ zs,t,run_append_dist path more,fun b hb => ?_⟩
      rcases List.mem_cons.mp hb with rfl | later
      · exact stopped_stays more stop
      · exact done b later
  let agents := (List.finRange (N*L)).flatMap (fun r =>
    Nodes.sender r :: (List.range (numReaders tma rows cols)).map (Readers.actor r))
  obtain ⟨ys,t,path,done⟩ := drain agents run proxies
  have final := run_append_dist run path
  have halt (r : Fin (N*L)) := stopped_stays path (proxies r)
  refine ⟨ys,t,path,fun a => ?_,fun o ho => ?_⟩
  · cases ha : isActive N L tma rows cols a
    · exact stopped_stays final (by simp [Launch.initial, launch, ha])
    · rcases active_cases ha with ⟨r,rfl⟩ | ⟨r,pid,_,hl,rfl⟩ | ⟨r,rfl⟩
      · exact done _ (List.mem_flatMap.mpr ⟨r,List.mem_finRange r,List.mem_cons_self⟩)
      · exact done _ (List.mem_flatMap.mpr ⟨r,List.mem_finRange r,List.mem_cons_of_mem _
          (List.mem_map.mpr ⟨pid,List.mem_range.mpr hl,rfl⟩)⟩)
      · exact halt r
  · rw [pending_nil_after_proxies final halt] at ho
    contradiction

end

#axiomsClean proxy_retired
/--
info: Trust assumptions used by proxy_retired:
  none
-/
#guard_msgs in
#print_trust_assumptions proxy_retired

#axiomsClean pending_nil_after_proxies
/--
info: Trust assumptions used by pending_nil_after_proxies:
  none
-/
#guard_msgs in
#print_trust_assumptions pending_nil_after_proxies

#axiomsClean stopped_stays
/--
info: Trust assumptions used by stopped_stays:
  none
-/
#guard_msgs in
#print_trust_assumptions stopped_stays

#axiomsClean after_proxies_enabled
/--
info: Trust assumptions used by after_proxies_enabled:
  none
-/
#guard_msgs in
#print_trust_assumptions after_proxies_enabled

#axiomsClean actorCost_decreases
/--
info: Trust assumptions used by actorCost_decreases:
  none
-/
#guard_msgs in
#print_trust_assumptions actorCost_decreases

#axiomsClean finish_cta
/--
info: Trust assumptions used by finish_cta:
  none
-/
#guard_msgs in
#print_trust_assumptions finish_cta

#axiomsClean readers_done
/--
info: Trust assumptions used by readers_done:
  none
-/
#guard_msgs in
#print_trust_assumptions readers_done

end VeriTile.Bench.T06.Nodes.Grid
