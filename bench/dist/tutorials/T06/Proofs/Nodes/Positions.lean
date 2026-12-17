import bench.dist.tutorials.T06.Proofs.Nodes.Grid

/-! #1860. Script positions, unique ownership and empty proxy segments for every reachable prefix. -/

namespace VeriTile.Bench.T06.Nodes.Grid
open VeriTile VeriTile.Interp VeriTile.Dist VeriTile.Triton
open VeriTile.Tests.T05Pilot (Coordinate tileAction tileAction_sound tileIndex tileIndex_lt_grid
  outputSlot finiteCell senders)
open VeriTile.Tests.T05Pilot.Whole (tiles)
open VeriTile.Bench.T05.BF16
open VeriTile.Dist.HostBarrier hiding agentEvents
open VeriTile.Bench.T06.WorldBarrier (arrive round)
open VeriTile.Bench.T06.ShardReaders (offset index owner)
open VeriTile.Bench.T06.WholeGrid (numReaders paintState proxyPid proxy
  proxyPid_ge_16 proxyPid_ge_numReaders proxyPid_ne_zero proxyPid_ne_reader
  owner_lt_numReaders offset_inj idle)
open VeriTile.Bench.T06.Nodes.Readers
open VeriTile.Tests.T06Order (order sourceFold)

noncomputable section
set_option maxHeartbeats 1600000
variable {N L : Nat}

open private agentEvents AgentPos agentEvents_append agentEvents_segment agentEvents_delivered
  agentEvents_issued_self agentEvents_issued_ne fireHistory from bench.dist.tutorials.T06.Proofs.WholeGrid

theorem keepAgentPos {tma rows cols w} {a : Agent} {s f : Config Nat} {ch}
    (prev : AgentPos (script N L tma rows cols a) a (agentEvents a s.history) (s.pc a))
    (one : step (launch N L tma rows cols w) s ch f) :
    AgentPos (script N L tma rows cols a) a (agentEvents a f.history) (f.pc a) := by
  cases one with
  | @segment actor pc seg mem atPC _ _ _ _ =>
    by_cases eq : a = actor
    · subst eq
      rw [atPC] at prev
      obtain ⟨_, seen⟩ := prev
      change AgentPos _ _ (agentEvents a (s.history ++ [.segment a _ _])) (Function.update s.pc a _ a)
      rw [Function.update_self, agentEvents_append, agentEvents_segment, List.append_nil]
      simp only [launch]
      cases h : (script N L tma rows cols a)[pc]? with
      | some e => exact ⟨pc, e, h, rfl, rfl, fun _ => rfl, seen⟩
      | none =>
        have hge : (script N L tma rows cols a).length ≤ pc := List.getElem?_eq_none_iff.mp h
        exact seen.trans (List.take_of_length_le hge)
    · change AgentPos _ _ (agentEvents a (s.history ++ [.segment actor _ _])) (Function.update s.pc actor _ a)
      rw [Function.update_of_ne eq, agentEvents_append, agentEvents_segment, List.append_nil]
      exact prev
  | @fire actor x xs k final vs atPC _ grp =>
    change AgentPos _ _ (agentEvents a final.history) (Function.update s.pc actor _ a)
    rw [fireHistory grp, agentEvents_append]
    by_cases eq : a = actor
    · subst eq
      rw [atPC] at prev
      obtain ⟨pc, e, atCode, rfl, rfl, hk, seen⟩ := prev
      rw [Function.update_self, hk vs]
      simp only [List.map_cons, List.map_nil, agentEvents_issued_self]
      have hlt := (List.getElem?_eq_some_iff.mp atCode).1
      have hget := (List.getElem?_eq_some_iff.mp atCode).2
      exact ⟨Nat.succ_le_of_lt hlt, by rw [seen, List.take_succ_eq_append_getElem hlt, hget]⟩
    · rw [Function.update_of_ne eq]
      have hnil : agentEvents a ((x :: xs).map (.issued actor)) = [] := by
        induction (x :: xs) with
        | nil => rfl
        | cons y ys ih =>
          rw [List.map_cons, show Occurrence.issued actor y :: ys.map (.issued actor) =
            [.issued actor y] ++ ys.map (.issued actor) from rfl, agentEvents_append,
            agentEvents_issued_ne (Ne.symm eq), List.nil_append, ih]
      rw [hnil, List.append_nil]
      exact prev
  | deliver =>
    change AgentPos _ _ (agentEvents a (s.history ++ [.delivered _ _ _])) (s.pc a)
    rw [agentEvents_append, agentEvents_delivered, List.append_nil]
    exact prev

theorem run_agentPos {tma rows cols w init cs f}
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f) (a : Agent) :
    AgentPos (script N L tma rows cols a) a (agentEvents a f.history) (f.pc a) := by
  have go {s z : Config Nat} {ys} (r : Run (launch N L tma rows cols w) s ys z)
      (h : AgentPos (script N L tma rows cols a) a (agentEvents a s.history) (s.pc a)) :
      AgentPos (script N L tma rows cols a) a (agentEvents a z.history) (z.pc a) := by
    induction r with
    | nil => exact h
    | cons one _ ih => exact ih (keepAgentPos h one)
  apply go run
  simp only [Launch.initial, launch, agentEvents, List.filterMap_nil]
  cases ha : isActive N L tma rows cols a
  · exact (script_inactive tma rows cols a ha).symm
  · exact ⟨Nat.zero_le _, rfl⟩

theorem agentEvents_prefix {tma rows cols w init cs f}
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f) (a : Agent) :
    agentEvents a f.history <+: script N L tma rows cols a := by
  have pos := run_agentPos run a
  cases hpc : f.pc a with
  | none => rw [hpc] at pos; rw [pos]
  | some cur =>
    rw [hpc] at pos
    cases cur with
    | ready pc => rw [pos.2]; exact List.take_prefix _ _
    | waiting x xs k => obtain ⟨pc, _, _, _, _, _, seen⟩ := pos; rw [seen]; exact List.take_prefix _ _

theorem run_ownership {tma rows cols w init cs f}
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f) :
    ∀ o ∈ f.history, ∀ a, o.program? = some a → o.owner = a := by
  let P (s : Config Nat) :=
    (∀ a x xs k, s.pc a = some (.waiting x xs k) → x.actor = a ∧ xs = []) ∧
    (∀ o ∈ s.history, ∀ a, o.program? = some a → o.owner = a)
  have stepP {s z : Config Nat} {ch} (hp : P s) (one : step (launch N L tma rows cols w) s ch z) : P z := by
    cases one with
    | @segment a pc _ _ _ _ _ _ _ =>
      refine ⟨fun b x xs k hpc => ?_, fun o ho b hprog => ?_⟩
      · by_cases eq : b = a
        · subst eq; simp only [Function.update_self, launch] at hpc
          cases hs : (script N L tma rows cols b)[pc]? with
          | none => simp [hs, Next.cursor] at hpc
          | some e =>
            simp only [hs, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            obtain ⟨rfl, rfl, _⟩ := hpc; exact ⟨rfl, rfl⟩
        · simp only [Function.update_of_ne eq] at hpc; exact hp.1 b x xs k hpc
      · rcases List.mem_append.mp ho with ho | ho
        · exact hp.2 o ho b hprog
        · simp only [List.mem_singleton] at ho; subst ho; exact Option.some.inj hprog
    | @fire a x xs k final vs atPC _ grp =>
      obtain ⟨hact, rfl⟩ := hp.1 a x xs k atPC
      refine ⟨fun b x' xs' k' hpc => ?_, fun o ho b hprog => ?_⟩
      · by_cases eq : b = a
        · subst eq; simp only [Function.update_self] at hpc; cases hpc
        · simp only [Function.update_of_ne eq] at hpc; exact hp.1 b x' xs' k' hpc
      · rw [fireHistory grp] at ho
        rcases List.mem_append.mp ho with ho | ho
        · exact hp.2 o ho b hprog
        · simp only [List.map_cons, List.map_nil, List.mem_singleton] at ho
          subst ho; exact hact.trans (Option.some.inj hprog)
    | deliver =>
      refine ⟨hp.1, fun o ho b hprog => ?_⟩
      rcases List.mem_append.mp ho with ho | ho
      · exact hp.2 o ho b hprog
      · simp only [List.mem_singleton] at ho; subst ho; cases hprog
  have go {s z : Config Nat} {ys} (r : Run (launch N L tma rows cols w) s ys z) (hp : P s) : P z := by
    induction r with
    | nil => exact hp
    | cons one _ ih => exact ih (stepP hp one)
  exact (go run ⟨(fun a _ _ _ h => by simp only [Launch.initial, launch] at h; split_ifs at h <;> cases h),
    (fun _ h => by simp [Launch.initial] at h)⟩).2

theorem run_proxy_empty_segments {tma rows cols w init cs f}
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f) (r : Fin (N*L)) :
    ∀ R W, Occurrence.segment (proxy tma rows cols r.val) R W ∈ f.history → R = ∅ ∧ W = ∅ := by
  let P (s : Config Nat) := ∀ R W, Occurrence.segment (proxy tma rows cols r.val) R W ∈ s.history → R = ∅ ∧ W = ∅
  have go {s z : Config Nat} {ys} (rr : Run (launch N L tma rows cols w) s ys z) (hp : P s) : P z := by
    induction rr with
    | nil => exact hp
    | cons one _ ih =>
      apply ih; intro R W hmem
      cases one with
      | @segment a pc seg mem _ code _ _ _ =>
        rcases List.mem_append.mp hmem with hmem | hmem
        · exact hp R W hmem
        · simp only [List.mem_singleton, Occurrence.segment.injEq] at hmem
          obtain ⟨rfl, rfl, rfl⟩ := hmem
          rw [code, proxy_segment_idle]; exact ⟨rfl, rfl⟩
      | fire _ _ grp =>
        rw [fireHistory grp] at hmem
        rcases List.mem_append.mp hmem with hmem | hmem
        · exact hp R W hmem
        · obtain ⟨_, _, eq⟩ := List.mem_map.mp hmem; cases eq
      | deliver =>
        rcases List.mem_append.mp hmem with hmem | hmem
        · exact hp R W hmem
        · simp at hmem
  exact go run (fun _ _ h => by simp [Launch.initial] at h)

theorem closed_active (tma : Bool) (rows cols : Nat) (w : CellWrites) :
    (launch N L tma rows cols w).Closed (fun a _ => isActive N L tma rows cols a = Bool.true) := by
  refine ⟨fun a pc h => ?_, fun _ _ _ _ _ _ act _ _ => act⟩
  simp only [launch] at h
  cases ha : isActive N L tma rows cols a
  · simp [ha] at h
  · exact ha

theorem emits_within_mem {tma rows cols w x}
    (hx : (launch N L tma rows cols w).EmitsWithin (fun a _ => isActive N L tma rows cols a = Bool.true) x) :
    isActive N L tma rows cols x.actor = Bool.true ∧ x.event ∈ script N L tma rows cols x.actor := by
  obtain ⟨a, pc, σ, h, t, k, act, nx, hmem⟩ := hx
  simp only [launch] at nx
  cases he : (script N L tma rows cols a)[pc]? with
  | none => simp [he] at nx
  | some e =>
    simp only [he, Next.emitGroup.injEq] at nx
    obtain ⟨rfl, rfl, _⟩ := nx
    rw [List.mem_singleton] at hmem; subst hmem
    exact ⟨act, List.mem_of_getElem? he⟩

theorem non_proxy_quiet {tma rows cols w init cs f}
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    {y : Agent × Event} (hy : y ∈ f.trace) (np : ∀ r : Fin (N*L), y.1 ≠ proxy tma rows cols r.val) :
    (∀ b, y.2.bump? = some b → ¬ b.counter.IsBarrier) ∧
      ∀ c cmp n m, y.2 = .wait c cmp n m → ¬ c.IsBarrier := by
  have event_cases {x : Emission}
      (hx : (launch N L tma rows cols w).EmitsWithin (fun a _ => isActive N L tma rows cols a = Bool.true) x)
      (nx : ∀ r : Fin (N*L), x.actor ≠ proxy tma rows cols r.val) :
      (∃ r : Fin (N*L), ∃ i, x.event = .initiate (Nodes.packet r i (rows * cols))) ∨
      (∃ r : Fin (N*L), x.event = (book tma rows cols r).acquire) := by
    obtain ⟨act, hmem⟩ := emits_within_mem hx
    rcases active_cases act with ⟨r, hr⟩ | ⟨r, pid, hpos, hlt, hr⟩ | ⟨r, hr⟩
    · rw [hr] at hmem
      by_cases hn : 0 < numReaders tma rows cols
      · rw [script_sender_pos tma rows cols hn r] at hmem
        simp only [List.mem_append, List.mem_singleton, issue_iff] at hmem
        rcases hmem with h | h
        · exact Or.inl ⟨r, h⟩
        · exact Or.inr ⟨r, h⟩
      · rw [script_sender_zero tma rows cols (by omega) r, issue_iff] at hmem
        exact Or.inl ⟨r, hmem⟩
    · rw [hr, script_reader_pos tma rows cols r hpos hlt, List.mem_singleton] at hmem
      exact Or.inr ⟨r, hmem⟩
    · exact (nx r hr).elim
  rcases Run.sources_within (closed_active (N := N) (L := L) tma rows cols w) run y hy with
    ⟨x, hx, rfl⟩ | ⟨x, t, hx, hinit, rfl⟩
  · rcases event_cases hx np with ⟨r, i, he⟩ | ⟨r, he⟩
    · rw [he]; exact ⟨fun _ h => by simp [Event.bump?] at h, fun _ _ _ _ h => by cases h⟩
    · rw [he]
      exact ⟨fun _ h => by simp [book, CurrentStreamOrder.Bookkeeping.acquire, Event.bump?] at h,
        fun c cmp n m h => by
          simp only [book, CurrentStreamOrder.Bookkeeping.acquire, Event.wait.injEq] at h
          obtain ⟨rfl, -⟩ := h; simp [Counter.IsBarrier]⟩
  · rcases event_cases hx np with ⟨r, i, he⟩ | ⟨r, he⟩
    · rw [he, Event.initiate.injEq] at hinit; subst hinit
      refine ⟨fun b hb => ?_, fun _ _ _ _ h => by cases h⟩
      simp only [Event.bump?, packet_completion, Option.some.injEq] at hb
      subst hb; simp [Nodes.finished, Counter.IsBarrier]
    · rw [he] at hinit; simp [book, CurrentStreamOrder.Bookkeeping.acquire] at hinit

theorem trace_filter_proxy {tma rows cols w init cs f}
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f) (r : Fin (N*L)) :
    f.trace.filter (fun y => decide (y.1 = proxy tma rows cols r.val)) =
      (agentEvents (proxy tma rows cols r.val) f.history).map (proxy tma rows cols r.val, ·) := by
  have hown := run_ownership run
  have hnodel : ∀ a t st, Occurrence.delivered a t st ∈ f.history → a ≠ proxy tma rows cols r.val := by
    intro a t st hmem eq; subst eq
    have ht : (proxy tma rows cols r.val, Event.complete t) ∈ f.trace :=
      List.mem_filterMap.mpr ⟨_, hmem, rfl⟩
    rcases Run.sources_within (closed_active (N := N) (L := L) tma rows cols w) run _ ht with
      ⟨x, hx, heq⟩ | ⟨x, t', hx, hinit, heq⟩
    · obtain ⟨hact_eq, hev⟩ := Prod.mk.inj heq
      obtain ⟨_, hmem'⟩ := emits_within_mem hx
      rw [← hact_eq, script_proxy] at hmem'
      rw [← hev] at hmem'
      simp [waitFor, arrive, waitAll, book, CurrentStreamOrder.Bookkeeping.release] at hmem'
    · obtain ⟨hact_eq, hev⟩ := Prod.mk.inj heq
      obtain ⟨_, hmem'⟩ := emits_within_mem hx
      rw [← hact_eq, script_proxy] at hmem'
      rw [hinit] at hmem'
      simp [waitFor, arrive, waitAll, book, CurrentStreamOrder.Bookkeeping.release] at hmem'
  have go : ∀ h : History,
      (∀ o ∈ h, ∀ a, o.program? = some a → o.owner = a) →
      (∀ a t st, Occurrence.delivered a t st ∈ h → a ≠ proxy tma rows cols r.val) →
      (h.filterMap Occurrence.event?).filter (fun y => decide (y.1 = proxy tma rows cols r.val)) =
        (agentEvents (proxy tma rows cols r.val) h).map (proxy tma rows cols r.val, ·) := by
    intro h
    induction h with
    | nil => intros; rfl
    | cons o rest ih =>
      intro own del
      have ih' := ih (fun o' ho => own o' (.tail _ ho)) (fun a t st ho => del a t st (.tail _ ho))
      cases o with
      | segment => simpa [agentEvents, Occurrence.event?] using ih'
      | issued b x =>
        have hx : x.actor = b := own _ (.head _) b rfl
        subst hx
        by_cases hb : x.actor = proxy tma rows cols r.val
        · simp [agentEvents, Occurrence.event?, hb]; exact ih'
        · simpa [agentEvents, Occurrence.event?, hb] using ih'
      | delivered a t st =>
        simpa [agentEvents, Occurrence.event?, del a t st (.head _)] using ih'
  exact go f.history hown hnodel

#axiomsClean keepAgentPos
/--
info: Trust assumptions used by keepAgentPos:
  none
-/
#guard_msgs in
#print_trust_assumptions keepAgentPos
#axiomsClean run_agentPos
/--
info: Trust assumptions used by run_agentPos:
  none
-/
#guard_msgs in
#print_trust_assumptions run_agentPos
#axiomsClean agentEvents_prefix
/--
info: Trust assumptions used by agentEvents_prefix:
  none
-/
#guard_msgs in
#print_trust_assumptions agentEvents_prefix
#axiomsClean run_ownership
/--
info: Trust assumptions used by run_ownership:
  none
-/
#guard_msgs in
#print_trust_assumptions run_ownership
#axiomsClean run_proxy_empty_segments
/--
info: Trust assumptions used by run_proxy_empty_segments:
  none
-/
#guard_msgs in
#print_trust_assumptions run_proxy_empty_segments
#axiomsClean closed_active
/--
info: Trust assumptions used by closed_active:
  none
-/
#guard_msgs in
#print_trust_assumptions closed_active
#axiomsClean emits_within_mem
/--
info: Trust assumptions used by emits_within_mem:
  none
-/
#guard_msgs in
#print_trust_assumptions emits_within_mem
#axiomsClean non_proxy_quiet
/--
info: Trust assumptions used by non_proxy_quiet:
  none
-/
#guard_msgs in
#print_trust_assumptions non_proxy_quiet
#axiomsClean trace_filter_proxy
/--
info: Trust assumptions used by trace_filter_proxy:
  none
-/
#guard_msgs in
#print_trust_assumptions trace_filter_proxy

end
end VeriTile.Bench.T06.Nodes.Grid
