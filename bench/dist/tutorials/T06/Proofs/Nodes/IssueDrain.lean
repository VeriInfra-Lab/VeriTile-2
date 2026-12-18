import bench.dist.tutorials.T06.Proofs.Nodes.Order

/-! #1860. Extend any reachable prefix by issuing every missing K12 offset,
then draining the pending queue. The delivery order may permute the offsets. -/
namespace VeriTile.Bench.T06.Nodes.Grid
open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.T06.WorldBarrier (arrive)
open VeriTile.Bench.T06.WholeGrid (numReaders proxy idle)
open private agentEvents AgentPos agentEvents_append agentEvents_issued_self agentEvents_segment
  agentEvents_delivered run_append_dist run_step_one run_transferBalanced transferBalanced
  from bench.dist.tutorials.T06.Proofs.WholeGrid

noncomputable section
variable {N L : Nat}

private theorem pending_packet {tma rows cols w init cs s}
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs s)
    {o : Outstanding} (ho : o ∈ s.pending) :
    ∃ (r : Fin (N*L)) (i : Fin (N-1)),
      o.owner = Nodes.sender r ∧ o.transfer = Nodes.packet r i (rows * cols) := by
  have mem : o.transfer ∈ pendingFor o.owner s.pending :=
    List.mem_filterMap.mpr ⟨o, ho, by simp⟩
  have fromPlan := (balance run o.owner).subset (List.mem_append_left _ mem)
  obtain ⟨e, he, hs⟩ := List.mem_filterMap.mp fromPlan
  have hm := (agentEvents_prefix run o.owner).subset he
  have act : isActive N L tma rows cols o.owner = Bool.true := by
    cases ha : isActive N L tma rows cols o.owner
    · rw [script_inactive tma rows cols o.owner ha] at hm; contradiction
    · rfl
  apply (script_transfers act hm).2.2 o.transfer
  cases e <;> simp_all only [started, Option.some.injEq, reduceCtorEq]

private theorem source_available {tma rows cols w init cs s}
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs s)
    (r : Fin (N*L)) (a : Fin (N-1)) (j : Nat) :
    ¬ InFlight s.trace (Nodes.source r a (rows*cols) j) := by
  rintro ⟨tr, hlive, hdst⟩
  have hbal := run_transferBalanced run tr (by simp [transferBalanced, Launch.initial, Machine.trace])
  unfold transferBalanced at hbal; unfold Transfer.pending at hlive
  have hpos : 0 < s.pending.countP (fun o => o.transfer = tr) := by omega
  obtain ⟨o, ho, ht⟩ := List.countP_pos_iff.mp hpos
  obtain ⟨q,b,_,eq⟩ := pending_packet run ho
  rw [← of_decide_eq_true ht, eq, packet_dst] at hdst
  obtain ⟨k, _, he⟩ := List.mem_map.mp hdst
  exact (by decide : ("p2p" : RegionName) ≠ "rs_per_node") (congrArg Addr.region he)

private theorem step_idle_seg {tma rows cols w} {s : Config Nat} {a : Agent} {pc : Nat}
    (atPC : s.pc a = some (.ready pc))
    (hidle : ((launch N L tma rows cols w).program a).segment pc = idle a) :
    step (launch N L tma rows cols w) s (.agent a)
      { s with
        history := s.history ++ [.segment a ∅ ∅]
        pc := Function.update s.pc a (((launch N L tma rows cols w).program a).next pc s.mem).cursor } :=
  @step.segment Nat (launch N L tma rows cols w) s a pc (idle a) s.mem atPC hidle.symm rfl
    (fun _ hp => by simp [idle] at hp) rfl

private theorem fire_issue {tma rows cols w init cs s k}
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs s)
    (r : Fin (N*L)) (a : Fin (N-1))
    (wait : s.pc (Nodes.sender r) = some (.waiting
      ⟨Nodes.sender r, .initiate (Nodes.packet r a (rows * cols)), .noValue⟩ [] k)) :
    ∃ t, step (launch N L tma rows cols w) s (.agent (Nodes.sender r)) t ∧
      t.history = s.history ++ [.issued (Nodes.sender r)
        ⟨Nodes.sender r, .initiate (Nodes.packet r a (rows * cols)), .noValue⟩] := by
  refine ⟨_, @step.fire Nat (launch N L tma rows cols w) s (Nodes.sender r)
    ⟨Nodes.sender r, .initiate (Nodes.packet r a (rows * cols)), .noValue⟩ [] k _ [none] wait
    (fun y hy => by rw [List.mem_singleton] at hy; subst hy; exact Tests.FetchAddObservation.own _)
    (.cons (fun kind p mode h => by
        obtain ⟨rfl, rfl, j, rfl⟩ := (initiate_accesses_iff r a (rows * cols) kind p mode).mp h
        exact ⟨trivial, Or.inl rfl⟩)
      (fun kind p mode h => by
        obtain ⟨rfl, rfl, j, rfl⟩ := (initiate_accesses_iff r a (rows * cols) kind p mode).mp h
        exact source_available run r a j)
      (by rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hc, _⟩ | ⟨⟨_, _, hc⟩, _⟩) <;> cases hc)
      (Nodes.snapshot _ _ r a (rows * cols)) (.nil _)), rfl⟩

private theorem sender_step_issue {tma rows cols w init cs s}
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs s)
    (r : Fin (N*L)) (a : Fin (N-1)) (count : (agentEvents (Nodes.sender r) s.history).length = a.val) :
    ∃ ys t, Run (launch N L tma rows cols w) s ys t ∧
      a.val + 1 ≤ (agentEvents (Nodes.sender r) t.history).length ∧
      ∀ b, (agentEvents b s.history).length ≤ (agentEvents b t.history).length := by
  have pos := run_agentPos run (Nodes.sender r)
  have atIssue := sender_script_at tma rows cols r a
  have len := (List.getElem?_eq_some_iff.mp atIssue).1
  cases hpc : s.pc (Nodes.sender r) with
  | none =>
    rw [hpc] at pos
    rw [pos] at count
    omega
  | some cur =>
    rw [hpc] at pos
    cases cur with
    | ready pc =>
      have hpc' : pc = a.val := by
        rw [pos.2, List.length_take_of_le pos.1] at count
        exact count
      subst pc
      have hidle : ((launch N L tma rows cols w).program (Nodes.sender r)).segment a.val =
          idle (Nodes.sender r) := by
        simp only [launch, Nodes.sender, r.isLt, ↓reduceDIte]
        rw [if_neg (fun h => Nat.ne_of_lt len h.2)]
      have hs := step_idle_seg hpc hidle
      have hnext : ({ s with
          history := s.history ++ [.segment (Nodes.sender r) ∅ ∅]
          pc := Function.update s.pc (Nodes.sender r)
            (((launch N L tma rows cols w).program (Nodes.sender r)).next a.val s.mem).cursor } :
            Config Nat).pc (Nodes.sender r) =
          some (.waiting ⟨Nodes.sender r, .initiate (Nodes.packet r a (rows * cols)), .noValue⟩ []
            (fun _ => a.val+1)) := by
        simp [Function.update_self, launch, atIssue, Next.cursor]
      obtain ⟨t, fire, eq⟩ := fire_issue (run_append_dist run (run_step_one hs)) r a hnext
      refine ⟨_, t, .cons hs (.cons fire (.nil _)), ?_, ?_⟩
      · simp only [eq, agentEvents_append, agentEvents_issued_self, agentEvents_segment,
          List.length_append, List.length_cons, List.length_nil, count, Nat.add_zero, le_refl]
      · intro b; simp [eq, agentEvents_append]
    | waiting x xs k =>
      obtain ⟨pc, e, atPC, rfl, rfl, _, seen⟩ := pos
      have hpc' : pc = a.val := by
        rw [seen, List.length_take_of_le (Nat.le_of_lt (List.getElem?_eq_some_iff.mp atPC).1)] at count
        exact count
      subst pc
      rw [atIssue] at atPC
      cases atPC
      obtain ⟨t, fire, eq⟩ := fire_issue run r a hpc
      refine ⟨_, t, .cons fire (.nil _), ?_, ?_⟩
      · simp [eq, agentEvents_append, agentEvents_issued_self, count]
      · intro b; simp [eq, agentEvents_append]

private theorem issue_through {tma rows cols w init cs s}
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs s)
    (r : Fin (N*L)) (k : Nat) (le : k ≤ N-1) :
    ∃ ys t, Run (launch N L tma rows cols w) s ys t ∧
      k ≤ (agentEvents (Nodes.sender r) t.history).length ∧
      ∀ b, (agentEvents b s.history).length ≤ (agentEvents b t.history).length := by
  induction k with
  | zero => exact ⟨[], s, .nil _, Nat.zero_le _, fun _ => le_rfl⟩
  | succ k ih =>
    obtain ⟨xs, u, one, hit, keep⟩ := ih (by omega)
    by_cases ready : k+1 ≤ (agentEvents (Nodes.sender r) u.history).length
    · exact ⟨xs, u, one, ready, keep⟩
    obtain ⟨ys, v, two, hit', keep'⟩ :=
      sender_step_issue (run_append_dist run one) r ⟨k,le⟩ (Nat.le_antisymm (Nat.le_of_not_gt ready) hit)
    exact ⟨xs ++ ys, v, run_append_dist one two, hit', fun b => (keep b).trans (keep' b)⟩

private theorem issue_list {tma rows cols w init} (rs : List (Fin (N*L))) :
    ∀ {cs s}, Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs s →
      ∃ ys t, Run (launch N L tma rows cols w) s ys t ∧
        (∀ b, (agentEvents b s.history).length ≤ (agentEvents b t.history).length) ∧
        ∀ q ∈ rs, N-1 ≤ (agentEvents (Nodes.sender q) t.history).length := by
  induction rs with
  | nil =>
    intro cs s _
    exact ⟨[], s, .nil _, fun _ => le_rfl, fun _ h => by cases h⟩
  | cons r rs ih =>
    intro cs s run
    obtain ⟨xs, u, one, hit, keep⟩ := issue_through run r (N-1) le_rfl
    obtain ⟨ys, v, two, keep', all⟩ := ih (run_append_dist run one)
    refine ⟨xs ++ ys, v, run_append_dist one two, fun b => (keep b).trans (keep' b), ?_⟩
    intro q h
    rcases List.mem_cons.mp h with h | h
    · subst q; exact hit.trans (keep' _)
    · exact all q h

private theorem pending_free {tma rows cols w init cs s o rest}
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs s)
    (hp : s.pending = o :: rest)
    (r : Fin (N*L)) (a : Fin (N-1))
    (hown : o.owner = Nodes.sender r) (htr : o.transfer = Nodes.packet r a (rows*cols))
    (j : Fin (rows*cols)) (o' : Outstanding) (ho' : o' ∈ rest) :
    Nodes.dest r a (rows*cols) j ∉ o'.transfer.dst := by
  obtain ⟨q, b, hown', htr'⟩ := pending_packet run (o := o') (by rw [hp]; exact .tail _ ho')
  rw [htr', packet_dst]
  intro hmem
  obtain ⟨k, hk, eq⟩ := List.mem_map.mp hmem
  obtain ⟨rfl,rfl,_⟩ := dest_unique (i := ⟨k,List.mem_range.mp hk⟩) (j := j) eq
  have nd := packet_balance_nodup run q (Nat.zero_lt_of_lt j.isLt)
  have he : pendingFor (Nodes.sender q) s.pending =
      o.transfer :: pendingFor (Nodes.sender q) rest := by
    rw [hp]
    simp [pendingFor, hown]
  rw [he, List.cons_append, List.nodup_cons] at nd
  apply nd.1
  exact List.mem_append_left _ (List.mem_filterMap.mpr ⟨o',ho',by simp [hown',htr',htr]⟩)

private theorem no_sender_fence {tma rows cols w init cs s}
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs s)
    (p q : Outstanding) : ¬ FencedBefore s.toMachine p q := by
  rintro ⟨_, _, ⟨caller, idx, mode, _, _, _, _, hf⟩, _⟩
  obtain ⟨x, hx, hxe⟩ := Option.bind_eq_some_iff.mp hf
  cases x with
  | segment => simp [Occurrence.event?] at hxe
  | delivered => simp [Occurrence.event?] at hxe
  | issued a e =>
    have ev : e.event ∈ agentEvents a s.history :=
      List.mem_filterMap.mpr ⟨_, List.mem_of_getElem? hx, by simp⟩
    have mem := (agentEvents_prefix run a).subset ev
    have act : isActive N L tma rows cols a = Bool.true := by
      cases ha : isActive N L tma rows cols a
      · rw [script_inactive tma rows cols a ha] at mem; contradiction
      · rfl
    simp only [Occurrence.event?, Option.some.injEq] at hxe
    have he : e.event = .fence (.shmem mode) := (Prod.mk.inj hxe).2
    rw [he] at mem
    rcases active_cases act with ⟨r, rfl⟩ | ⟨r, pid, hpos, hlt, rfl⟩ | ⟨r, rfl⟩
    · by_cases hn : 0 < numReaders tma rows cols
      · rw [script_sender_pos tma rows cols hn r] at mem
        simp [issue_iff, book, CurrentStreamOrder.Bookkeeping.acquire] at mem
      · rw [script_sender_zero tma rows cols (by omega) r] at mem
        simp [issue_iff] at mem
    · rw [script_reader_pos tma rows cols r hpos hlt, List.mem_singleton] at mem
      simp [book, CurrentStreamOrder.Bookkeeping.acquire] at mem
    · rw [script_proxy] at mem
      simp [ranks, waitFor, arrive, waitAll, book, CurrentStreamOrder.Bookkeeping.release] at mem

private theorem drain_pending_run {tma rows cols w init cs s}
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs s) :
    ∃ ys t, Run (launch N L tma rows cols w) s ys t ∧ t.pending = [] ∧
      ∀ a, agentEvents a t.history = agentEvents a s.history := by
  suffices go : ∀ n cs s, Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs s →
      s.pending.length = n →
      ∃ ys t, Run (launch N L tma rows cols w) s ys t ∧ t.pending = [] ∧
        ∀ a, agentEvents a t.history = agentEvents a s.history from
    go s.pending.length cs s run rfl
  intro n
  induction n with
  | zero =>
    intro cs s _ hlen
    exact ⟨[], s, .nil _, List.eq_nil_of_length_eq_zero hlen, fun _ => rfl⟩
  | succ n ih =>
    intro cs s r_cur hlen
    cases hp : s.pending with
    | nil => rw [hp] at hlen; simp at hlen
    | cons o rest =>
      obtain ⟨r, a, hown, htr⟩ := pending_packet r_cur (o := o) (by rw [hp]; simp)
      have hstep : ∃ u, step (launch N L tma rows cols w) s (.delivery o.start) u ∧
          u.pending = rest ∧ u.history = s.history ++ [.delivered o.owner o.transfer o.start] :=
        ⟨_, @step.deliver Nat (launch N L tma rows cols w) s [] rest o (Nodes.finished r)
          (Counter.value (launch N L tma rows cols w).initialCount s.trace (.delivered (Nodes.sender r)))
          hp (by rw [htr, packet_completion]) (fun _ => rfl) (fun prior _ => no_sender_fence r_cur prior o)
          (fun _ h => by simp [Nodes.finished] at h)
          (fun kind p mode h => by
            rw [htr] at h; rw [hown]
            obtain ⟨rfl, rfl, j, rfl⟩ := (complete_accesses_iff r a (rows * cols) kind p mode).mp h
            exact ⟨trivial, Or.inr rfl⟩)
          (fun kind p mode h o' ho' => by
            rw [htr] at h
            obtain ⟨rfl, rfl, j, rfl⟩ := (complete_accesses_iff r a (rows * cols) kind p mode).mp h
            exact pending_free r_cur hp r a hown htr j o' ho'),
         rfl, rfl⟩
      obtain ⟨u, hsu, hup, huhist⟩ := hstep
      have hulen : u.pending.length = n := by rw [hup]; rw [hp] at hlen; simp at hlen; exact hlen
      obtain ⟨ys, t, hrun_u, ht_pend, ht_ev⟩ :=
        ih (cs ++ [.delivery o.start]) u (run_append_dist r_cur (run_step_one hsu)) hulen
      refine ⟨.delivery o.start :: ys, t, .cons hsu hrun_u, ht_pend, fun b => ?_⟩
      rw [ht_ev b, huhist, agentEvents_append, agentEvents_delivered, List.append_nil]

/-- The continuation issues all offsets in source order, then drains all
remaining packets. Even an empty shard still contributes N−1 descriptors. -/
theorem issue_drain_exact {tma rows cols w init cs s}
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs s) :
    ∃ ys t, Run (launch N L tma rows cols w) s ys t ∧ t.pending = [] ∧
      ∀ r : Fin (N*L), (∃ idx : Nat → Nat, StrictMono idx ∧
        ∀ a : Fin (N-1), t.history[idx a.val]? =
          some (.issued (Nodes.sender r)
            ⟨Nodes.sender r, .initiate (Nodes.packet r a (rows * cols)), .noValue⟩)) ∧
        List.Perm (deliveries (Nodes.sender r) t.history) (packets r (rows*cols)) := by
  obtain ⟨xs, u, one, _, all⟩ := issue_list (List.finRange _) run
  obtain ⟨ys, v, drain, empty, evs⟩ := drain_pending_run (run_append_dist run one)
  have rfinal := run_append_dist (run_append_dist run one) drain
  refine ⟨xs ++ ys, v, run_append_dist one drain, empty, ?_⟩
  intro r
  have issued := all r (List.mem_finRange r)
  rw [← evs (Nodes.sender r)] at issued
  obtain ⟨rest, pre⟩ := agentEvents_prefix rfinal (Nodes.sender r)
  constructor
  · obtain ⟨idx, inc, stepAt⟩ := locate _ _ (issued_shape rfinal (Nodes.sender r))
    refine ⟨idx, inc, fun a => stepAt _ _ ?_⟩
    rw [← List.getElem?_append_left (l₂ := rest) (lt_of_lt_of_le a.isLt issued), pre]
    exact sender_script_at tma rows cols r a
  · have noMore : rest.filterMap started = [] := by
      apply List.eq_nil_iff_forall_not_mem.mpr
      intro t ht
      obtain ⟨e,he,hs⟩ := List.mem_filterMap.mp ht
      obtain ⟨j,hj,get⟩ := List.mem_iff_getElem.mp he
      have atScript : (script N L tma rows cols (Nodes.sender r))[(agentEvents (Nodes.sender r) v.history).length+j]? = some e := by
        rw [← pre, List.getElem?_append_right (by omega), Nat.add_sub_cancel_left,
          List.getElem?_eq_getElem hj,get]
      have lower : (issues r (rows*cols)).length ≤ (agentEvents (Nodes.sender r) v.history).length+j :=
        by rw [issues_len]; omega
      by_cases h : 0 < numReaders tma rows cols
      · rw [script_sender_pos tma rows cols h r, List.getElem?_append_right lower] at atScript
        have he := List.mem_of_getElem? atScript
        rw [List.mem_singleton] at he
        rw [he] at hs
        cases hs
      · rw [script_sender_zero tma rows cols (by omega) r,
          List.getElem?_eq_none_iff.mpr lower] at atScript
        cases atScript
    have done := plan_packets tma rows cols r
    rw [← pre,List.filterMap_append,noMore,List.append_nil] at done
    have eq := balance rfinal (Nodes.sender r)
    simpa [done, empty, pendingFor] using eq

/-- After this prefix extension every barrier proxy can observe the full
delivery count of each sender. -/
theorem issue_drain {tma rows cols w init cs s}
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs s) :
    ∃ ys t, Run (launch N L tma rows cols w) s ys t ∧ t.pending = [] ∧
      ∀ r : Fin (N*L), (deliveries (Nodes.sender r) t.history).length = N-1 := by
  obtain ⟨ys, t, ext, empty, all⟩ := issue_drain_exact run
  exact ⟨ys, t, ext, empty, fun r => by simpa [packets] using (all r).2.length_eq⟩

#axiomsClean pending_packet
/--
info: Trust assumptions used by pending_packet:
  none
-/
#guard_msgs in
#print_trust_assumptions pending_packet

#axiomsClean source_available
/--
info: Trust assumptions used by source_available:
  none
-/
#guard_msgs in
#print_trust_assumptions source_available

#axiomsClean step_idle_seg
/--
info: Trust assumptions used by step_idle_seg:
  none
-/
#guard_msgs in
#print_trust_assumptions step_idle_seg

#axiomsClean fire_issue
/--
info: Trust assumptions used by fire_issue:
  none
-/
#guard_msgs in
#print_trust_assumptions fire_issue

#axiomsClean sender_step_issue
/--
info: Trust assumptions used by sender_step_issue:
  none
-/
#guard_msgs in
#print_trust_assumptions sender_step_issue

#axiomsClean issue_through
/--
info: Trust assumptions used by issue_through:
  none
-/
#guard_msgs in
#print_trust_assumptions issue_through

#axiomsClean issue_list
/--
info: Trust assumptions used by issue_list:
  none
-/
#guard_msgs in
#print_trust_assumptions issue_list

#axiomsClean pending_free
/--
info: Trust assumptions used by pending_free:
  none
-/
#guard_msgs in
#print_trust_assumptions pending_free

#axiomsClean no_sender_fence
/--
info: Trust assumptions used by no_sender_fence:
  none
-/
#guard_msgs in
#print_trust_assumptions no_sender_fence

#axiomsClean drain_pending_run
/--
info: Trust assumptions used by drain_pending_run:
  none
-/
#guard_msgs in
#print_trust_assumptions drain_pending_run

#axiomsClean issue_drain_exact
/--
info: Trust assumptions used by issue_drain_exact:
  none
-/
#guard_msgs in
#print_trust_assumptions issue_drain_exact

#axiomsClean issue_drain
/--
info: Trust assumptions used by issue_drain:
  none
-/
#guard_msgs in
#print_trust_assumptions issue_drain

end
end VeriTile.Bench.T06.Nodes.Grid
