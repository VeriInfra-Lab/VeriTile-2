import bench.dist.tutorials.T03.Proofs.HostOverlapStop
import bench.dist.tutorials.T03.Proofs.HostPacketState
import VeriTile.Dist.Roster
import VeriTile.Dist.Slice

/-! Unsigned #1433. Each relay path has just one explicit lane and one
singleton CTA phase. Check its arrival and wait on every reachable trace. -/
namespace VeriTile.Bench.T03.RoundOrder.Grid
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.RegionHandoff
noncomputable section
open Classical

variable {n l rounds threads width : Nat} {k4 : Bool} {reach : ShmemReach} {w : CellWrites}
  {m : DistState} {cs : Schedule} {f : Config Nat}

local notation "L" => launch n l rounds k4 width threads reach w

private def path (n l rounds : Nat) (k4 : Bool) (a b : Agent) :=
  b = a ∨ ∃ q : Fin rounds, ∃ p : Pair n l, a = sender k4 q p ∧
    b = .thread (senderCtaId k4 q p) 0 0

private theorem source_path {i : Role n l rounds threads} {e}
    (hit : e ∈ emits k4 width i) : path n l rounds k4 (actor k4 i) e.actor := by
  cases i <;> simp only [emits,gate,relay,lanePoll] at hit
  all_goals
    split_ifs at hit <;> simp at hit
    repeat' first | (rcases hit with hit|hit) | (subst e)
    all_goals first | exact .inl rfl | exact .inr ⟨_,_,rfl,rfl⟩

private def valid (n l rounds threads : Nat) (k4 : Bool) (o : Occurrence) :=
  ∀ a, o.program? = some a → (∃ i : Role n l rounds threads, actor k4 i = a) ∧
    path n l rounds k4 a o.owner

private theorem paths (run : Run L ((L).initial m) cs f) :
    ∀ o ∈ f.history, valid n l rounds threads k4 o := by
  have go {s u ps ds} (seen : Run L ((L).initial m) ps s)
      (r : Run L s ds u) (inv : ∀ o ∈ s.history, valid n l rounds threads k4 o) :
      ∀ o ∈ u.history, valid n l rounds threads k4 o := by
    induction r generalizing ps with
    | nil => exact inv
    | @cons old nxt _ _ _ st _ ih =>
      apply ih (run_snoc seen st)
      have snoc (x : Occurrence) (ok : valid n l rounds threads k4 x) :
          ∀ o ∈ old.history ++ [x], valid n l rounds threads k4 o := by
        intro o h
        exact (List.mem_append.mp h).elim (inv o) (fun e => (List.mem_singleton.mp e).symm ▸ ok)
      cases st with
      | @segment a pc seg mem at_ =>
        apply snoc
        intro b eq
        cases eq
        exact ⟨role_of_pc seen at_,.inl rfl⟩
      | @fire a h t k final vs pos _ grp =>
        obtain ⟨rfl,i,rfl,hit⟩ := waiting_script seen pos
        cases grp with
        | cons _ _ _ _ rest =>
          cases rest
          apply snoc
          intro b eq
          cases eq
          exact ⟨⟨_,rfl⟩,source_path hit⟩
      | deliver => apply snoc; intro b eq; cases eq
  exact go (.nil _) run (by simp [Launch.initial])

private theorem separate {a} (live : ∃ i : Role n l rounds threads, actor k4 i = a)
    (q : Fin rounds) (p : Pair n l) : a ≠ .thread (senderCtaId k4 q p) 0 0 := by
  obtain ⟨i,rfl⟩ := live
  cases i with
  | poll _ _ _ => exact fun h => sender_ne_wait _ _ _ _ _ (Agent.thread.inj h).1.symm
  | _ => intro h; cases h

private theorem phase_count (run : Run L ((L).initial m) cs f) (c : Cta) :
    Trace.arrivals f.trace (.cta c) (.phase c 0) =
      (actual (.cta c) f.history).countP
        (fun e => decide (e.actor = .cta c ∧ e.event.bump?.map Bump.counter = some (.phase c 0))) := by
  have go {s u ps ds} (seen : Run L ((L).initial m) ps s)
      (r : Run L s ds u)
      (inv : Trace.arrivals s.trace (.cta c) (.phase c 0) =
        (actual (.cta c) s.history).countP
          (fun e => decide (e.actor = .cta c ∧ e.event.bump?.map Bump.counter = some (.phase c 0)))) :
      Trace.arrivals u.trace (.cta c) (.phase c 0) =
        (actual (.cta c) u.history).countP
          (fun e => decide (e.actor = .cta c ∧ e.event.bump?.map Bump.counter = some (.phase c 0))) := by
    induction r generalizing ps with
    | nil => exact inv
    | @cons old nxt _ _ _ st _ ih =>
      apply ih (run_snoc seen st)
      unfold Trace.arrivals Machine.trace actual at inv ⊢
      cases st with
      | segment => simpa [Occurrence.event?] using inv
      | @fire a h t k final vs pos _ grp =>
        obtain ⟨rfl,i,rfl,hit⟩ := waiting_script seen pos
        cases grp with
        | cons _ _ _ _ rest =>
          cases rest
          by_cases same : actor k4 i = .cta c
          · simp only [List.filterMap_append,List.countP_append,inv]; simp [Occurrence.event?,same]
          · have ne : h.actor ≠ .cta c := by
              rcases source_path hit with eq | ⟨_,_,_,eq⟩
              · exact eq.symm ▸ same
              · rw [eq]; intro bad; cases bad
            simp only [List.filterMap_append,List.countP_append,inv]; simp [Occurrence.event?,same,ne]
      | @deliver pre post x z value eq =>
        obtain ⟨q,p,_,tr⟩ := pending_packet seen (o:=x) (by rw [eq]; simp)
        simp only [List.filterMap_append,List.countP_append,inv]; simp [Occurrence.event?,tr,Event.bump?,packet,signal]
  exact go (.nil _) run rfl

private def up (c : Cta) : Event :=
  .bump ⟨.phase c 0,.add,1,.atomic .cta .release⟩

private def down (c : Cta) : Event :=
  .wait (.phase c 0) .ge 1 (.atomic .cta .acquire)

private def quiet (e : Event) :=
  (∀ b, e.bump? = some b → ¬ b.counter.IsBarrier) ∧
  ∀ c cmp n m, e = .wait c cmp n m → ¬ c.IsBarrier

private theorem classify {i : Role n l rounds threads} {e}
    (hit : e ∈ emits k4 width i) :
    quiet e.event ∨ ∃ q p, i = .put q p ∧ src p ≠ issuer k4 p ∧
      e.actor = sender k4 q p ∧
      (e.event = up (senderCtaId k4 q p) ∨ e.event = down (senderCtaId k4 q p)) := by
  cases i <;> simp only [emits,gate,relay,lanePoll] at hit
  all_goals
    split_ifs at hit <;> simp at hit
    repeat' first | (rcases hit with hit|hit) | (subst e)
    all_goals try exact .inr ⟨_,_,rfl,by assumption,rfl,.inl rfl⟩
    all_goals try exact .inr ⟨_,_,rfl,by assumption,rfl,.inr rfl⟩
    all_goals
      left
      simp [quiet,Event.bump?,Counter.IsBarrier,release,threadEntry,threadExit,
          ctaEntry,ctaExit,pollEv]
    all_goals rintro _ _ _ _ rfl _ _ _; exact id

private theorem at_phase (run : Run L ((L).initial m) cs f)
    (q : Fin rounds) (p : Pair n l) (ne : src p ≠ issuer k4 p)
    {e k} (pos : f.pc (sender k4 q p) = some (.waiting e [] k)) :
    let c := senderCtaId k4 q p
    (e.event = up c → Trace.arrivals f.trace (.cta c) (.phase c 0) = 0) ∧
    (e.event = down c → Trace.arrivals f.trace (.cta c) (.phase c 0) = 1) := by
  rcases actual_cursor run (.put q p) with ⟨bad,_⟩ | ⟨i,_,hist,at_|⟨h,get,at_⟩⟩
  · rw [show sender k4 q p = actor k4 (Role.put (threads:=threads) q p) from rfl,bad] at pos
    cases pos
  · rw [show sender k4 q p = actor k4 (Role.put (threads:=threads) q p) from rfl,at_] at pos
    cases pos
  rw [show sender k4 q p = actor k4 (Role.put (threads:=threads) q p) from rfl,at_] at pos
  cases pos
  dsimp only
  rw [phase_count run]
  simp only [actor,sender] at hist
  rw [hist]
  simp only [emits,gate,relay,dif_pos ne] at get ⊢
  split_ifs at get ⊢
  all_goals
    have lim := List.getElem?_eq_some_iff.mp get |>.choose
    simp at lim
    interval_cases i <;> simp at get <;> subst e <;>
      simp [up,down,release,pollEv,Event.bump?,sender]

private theorem add_issued (run : Run L ((L).initial m) cs f)
    (prior : RosterDiscipline L f.trace)
    {a e k} (pos : f.pc a = some (.waiting e [] k))
    {i : Role n l rounds threads} (who : a = actor k4 i) (hit : e ∈ emits k4 width i) :
    RosterDiscipline L (f.trace ++ [(e.actor,e.event)]) := by
  rcases classify hit with quiet_ | ⟨q,p,rfl,ne,actor_,ev⟩
  · apply prior.append_quiet
    intro x mem
    cases List.mem_singleton.mp mem
    exact quiet_
  subst a
  let u := senderCtaId k4 q p
  have roster : (L).roster (.phase u 0) = some [.cta u] := by
    simp only [launch,if_pos (show ∃ q : Fin rounds, ∃ p : Pair n l,
      src p ≠ issuer k4 p ∧ u = senderCtaId k4 q p from ⟨q,p,ne,rfl⟩)]
  have nums := at_phase run q p ne pos
  intro pre x post eq
  rcases List.eq_nil_or_concat post with rfl | ⟨post', z, rfl⟩
  · obtain ⟨rfl, rfl⟩ := List.append_inj' eq rfl |>.imp id (fun e => by simpa using e.symm)
    intro c _
    rw [actor_]
    rcases ev with h|h
    · rw [h]
      constructor
      · intro b hb hc
        cases hb
        subst c
        exact ⟨_,_,roster,by simp,rfl,by simp [sender,u],rfl,.inl (nums.1 h)⟩
      · intro cmp n mode members bad; cases bad
    · rw [h]
      constructor
      · intro b hb; cases hb
      · intro cmp n mode members hw hr
        cases hw
        rw [roster] at hr
        cases hr
        simp [sender,u,nums.2 h]
  · have cut : f.trace ++ [(e.actor,e.event)] = (pre ++ x :: post') ++ [z] := by simpa using eq
    exact prior pre x post' (List.append_inj' cut rfl).1

private theorem rosters (run : Run L ((L).initial m) cs f) : RosterDiscipline L f.trace := by
  have go {s u ps ds} (seen : Run L ((L).initial m) ps s)
      (r : Run L s ds u) (inv : RosterDiscipline L s.trace) : RosterDiscipline L u.trace := by
    induction r generalizing ps with
    | nil => exact inv
    | @cons old nxt _ _ _ st _ ih =>
      apply ih (run_snoc seen st)
      cases st with
      | segment => simpa [Machine.trace,Occurrence.event?] using inv
      | @fire a h t k final vs pos _ grp =>
        obtain ⟨rfl,i,who,hit⟩ := waiting_script seen pos
        cases grp with
        | cons _ _ _ _ rest =>
          cases rest
          simpa [Machine.trace,Occurrence.event?] using add_issued seen inv pos who hit
      | @deliver pre post x z value eq =>
        obtain ⟨q,p,_,tr⟩ := pending_packet seen (o:=x) (by rw [eq]; simp)
        simp only [Machine.trace,List.filterMap_append,List.filterMap_cons,Occurrence.event?,
          List.filterMap_nil]
        apply inv.append_quiet
        intro y hy
        cases List.mem_singleton.mp hy
        simp [Event.bump?,tr,packet,signal,Counter.IsBarrier]
  exact go (.nil _) run (RosterDiscipline.of_quiet (by simp [Launch.initial,Machine.trace]))

theorem grid_sound :
    SoundLaunch (launch n l rounds k4 width threads reach w) where
  localNext a _ _ _ _ _ := rfl
  footprints a _ :=
    ⟨fun _ _ h _ _ => by cases h; rfl,
     fun s _ h => by cases h; exact ⟨⟨s.view a, (s.setView_view a).symm⟩, fun _ _ _ => rfl⟩,
     fun _ _ _ hloc => ⟨rfl,rfl,fun _ h => by cases h; exact ⟨_,rfl,fun _ hp => hp.elim,hloc⟩⟩⟩
  pidLength a c start at_ := by
    by_cases live : ∃ i : Role n l rounds threads, actor k4 i = a
    · obtain ⟨i,rfl⟩ := live
      cases i <;> simp [actor,sender,lane,parent,Agent.cta?] at at_ <;> subst c <;> rfl
    · simp [launch,script,roleOf,live] at start
  groups a pc s h t k next := by
    obtain ⟨rfl,i,rfl,hit⟩ := active_emit next
    refine ⟨.inl rfl,?_⟩
    intro e mem
    cases List.mem_singleton.mp mem
    rcases source_path hit with eq|⟨_,_,eq,owner⟩
    · rw [eq]; cases actor k4 i <;> simp [Agent.within,Agent.cta?,Agent.rankOf]
    · rw [owner,eq]; simp [Agent.within,Agent.cta?,sender]
  nestedPath _ _ _ run x hx y hy a px py := by
    rcases (paths run x hx a px).2 with h | ⟨q,p,hs,h⟩ <;>
      rcases (paths run y hy a py).2 with g | ⟨t,b,gs,g⟩
    · rw [h,g]; left; cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]
    · rw [h,g,gs]; right; simp [sender,Agent.within,Agent.cta?]
    · rw [h,g,hs]; left; simp [sender,Agent.within,Agent.cta?]
    · obtain ⟨rfl,rfl⟩ := senderCtaId_inj (Agent.cta.inj (hs.symm.trans gs))
      rw [h,g]; left; simp [Agent.within]
  uniqueThreadPath _ _ _ run x hx y hy c g t ox oy a b px py := by
    have eq := ox.trans oy.symm
    rcases paths run x hx a px with ⟨live, h | ⟨q,p,rfl,h⟩⟩ <;>
      rcases paths run y hy b py with ⟨live', e | ⟨u,r,rfl,e⟩⟩ <;> rw [h,e] at eq
    · exact eq
    · exact (separate live u r eq).elim
    · exact (separate live' q p eq.symm).elim
    · exact congrArg Agent.cta (Agent.thread.inj eq).1
  rosters _ _ _ run := rosters run

#axiomsClean grid_sound
#print_trust_assumptions grid_sound
end
end VeriTile.Bench.T03.RoundOrder.Grid
