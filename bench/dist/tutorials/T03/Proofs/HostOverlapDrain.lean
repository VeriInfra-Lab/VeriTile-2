import bench.dist.tutorials.T03.Proofs.HostOverlapStop
import bench.dist.tutorials.T03.Proofs.HostOverlapMarkers

/-! Unsigned #1433. A stopped, fault-free prefix with no pending transfers has retired every actor. Use actual release counts, including thread-zero relay and all lanes. -/
namespace VeriTile.Bench.T03.RoundOrder.Grid
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.RegionHandoff
noncomputable section
open Classical

variable {n l rounds threads width : Nat} {k4 : Bool} {reach : ShmemReach} {w : CellWrites}
  {m : DistState} {cs : Schedule} {f : Config Nat}


namespace Drain

local notation "L" => launch n l rounds k4 width threads reach w

structure Ended (n l rounds : Nat) (k4 : Bool) (width threads : Nat)
    (reach : ShmemReach) (w : CellWrites) (m : DistState) (f : Config Nat) : Prop where
  reaches : ∃ cs, Run (launch n l rounds k4 width threads reach w) ((launch n l rounds k4 width threads reach w).initial m) cs f
  ctas : ∀ c t, ¬ step (launch n l rounds k4 width threads reach w) f (.agent (.cta c)) t
  safe : ¬ Fault (launch n l rounds k4 width threads reach w) f
  idle : f.pending = []
  zero : MarkerZero (n:=n) (l:=l) rounds m
  disc : RosterDiscipline (launch n l rounds k4 width threads reach w) f.trace
  done_ : ∀ q : Fin rounds, ∀ p : Pair n l, issued k4 width q p f.history →
    f.mem.cell (word q p) = .of .nat (count q)

variable {a : Agent} {pre xs : List Emission} {em : Emission}

private theorem init : (L).initialCount = fun _ => 0 := by
  funext c; cases c <;> rfl

private def Go (f : Config Nat) (e : Event) : Prop :=
  match e with
  | .wait c k t _ => ∀ v, f.count? (fun _ => 0) c = some v → k.holds v t
  | _ => True

private theorem go_blocked {h k}
    (z : Ended n l rounds k4 width threads reach w m f)
    (stop : ∀ t, ¬ step L f (.agent a) t)
    (pos : f.pc a = some (.waiting h [] k)) :
    ¬ Go f h.event := by
  intro enabled
  have blocked : BlockedGroup L a f.toMachine [h] := by
    by_contra unblocked
    exact z.safe (.inl ⟨a,_,pos,fun ⟨u,st⟩ => stop u st,fun h => unblocked h.2⟩)
  obtain ⟨pre,y,post,v,vs,eq,fg,_,_,stuck⟩ := blocked
  cases pre with
  | nil =>
    cases fg
    cases eq
    rcases stuck with fence|⟨c,cmp,t,mode,old,_,wait,read,bad⟩
    · simp [PendingFence,z.idle] at fence
    rw [wait] at enabled
    rw [init] at read
    exact bad (enabled _ read)
  | cons _ _ => simp at eq

private def Follow (f : Config Nat) (a : Agent) (pre xs : List Emission) : Prop :=
  (f.pc a = none ∧ actual a f.history = pre ++ xs) ∨
  ∃ i e, xs[i]? = some e ∧ actual a f.history = pre ++ xs.take i ∧ ¬ Go f e.event

private theorem cursor (z : Ended n l rounds k4 width threads reach w m f)
    (i : Role n l rounds threads) (stop : ∀ t, ¬ step L f (.agent (actor k4 i)) t) :
    Follow f (actor k4 i) [] (emits k4 width i) := by
  obtain ⟨_,run⟩ := z.reaches
  rcases actual_cursor run i with ⟨fin,hist⟩|⟨j,_,hist,pos|⟨h,get,pos⟩⟩
  · exact .inl ⟨fin,hist⟩
  · exact (z.safe (.inl ⟨_,_,pos,fun ⟨u,st⟩ => stop u st,trivial⟩)).elim
  exact .inr ⟨j,h,get,hist,go_blocked z stop pos⟩

private theorem Follow.next (p : Follow f a pre (em :: xs))
    (pass : Go f em.event) : Follow f a (pre ++ [em]) xs := by
  rcases p with ⟨fin,hist⟩|⟨_|i,h,get,hist,bad⟩
  · exact .inl ⟨fin,by simpa using hist⟩
  · cases (show em = h from Option.some.inj get)
    exact (bad pass).elim
  · exact .inr ⟨i,h,get,by simpa using hist,bad⟩

private theorem Follow.mem (p : Follow f a pre xs) {ev}
    (hit : ev ∈ pre.map Emission.event) : ev ∈ (actual a f.history).map Emission.event := by
  rcases p with ⟨_,hist⟩|⟨_,_,_,hist,_⟩ <;> rw [hist,List.map_append] <;>
    exact List.mem_append_left _ hit

private theorem Follow.done (p : Follow f a pre []) :
    f.pc a = none ∧ actual a f.history = pre := by
  rcases p with ⟨fin,hist⟩|⟨_,_,get,_⟩
  · exact ⟨fin,by simpa using hist⟩
  · simp at get

private theorem marker (z : Ended n l rounds k4 width threads reach w m f)
    (o : Mark n l rounds)
    (ret : ∀ a ∈ o.crew threads, Mark.add o.slot ∈ (actual a f.history).map Emission.event) :
    Go f (Mark.take o.slot (o.need threads)) := by
  obtain ⟨cs,run⟩ := z.reaches
  obtain ⟨v,read,ok⟩ := Mark.ready run o (z.zero o)
  intro v' h
  cases Option.some.inj (read.symm.trans h)
  exact ok.mpr ret

private def arrivals (c : Counter) (tr : Trace) : List Agent :=
  tr.filterMap fun p => if p.2.bump?.map Bump.counter = some c then some p.1 else none

private theorem barrier_count {l : Launch Nat} {tr : Trace} {c : Counter}
    (disc : RosterDiscipline l tr) (hc : c.IsBarrier) :
    (arrivals c tr).length ≤ Counter.value l.initialCount tr c := by
  have go (xs : Trace) (sub : xs <+: tr) :
      (arrivals c xs).length ≤ Counter.value l.initialCount xs c := by
    induction xs using List.reverseRecOn with
    | nil => simp [arrivals]
    | append_singleton xs y ih =>
      obtain ⟨rest,hrest⟩ := sub
      have eq : tr = xs ++ y :: rest := by simpa using hrest.symm
      specialize ih ⟨_,eq.symm⟩
      have last : Counter.value l.initialCount (xs ++ [y]) c =
          match y.2.bump? with
          | some b => if b.counter = c then b.op.apply (Counter.value l.initialCount xs c) b.amount
                      else Counter.value l.initialCount xs c
          | none => Counter.value l.initialCount xs c := by
        simp [Counter.value,List.foldl_append]; cases y.2.bump? <;> rfl
      rw [last]
      cases hb : y.2.bump? with
      | none => simpa [arrivals,hb] using ih
      | some b =>
        by_cases same : b.counter = c
        · obtain ⟨_,m,_,_,_,_,rfl,_⟩ := (disc xs y rest eq c hc).1 b hb same
          simpa [arrivals,hb,SignalOp.apply] using Nat.add_le_add_right ih 1
        · simpa [arrivals,hb,same] using ih
  exact go _ (List.prefix_refl _)


private theorem phase (z : Ended n l rounds k4 width threads reach w m f)
    {c : Cta}
    (ret : Event.bump ⟨.phase c 0,.add,1,.atomic .cta .release⟩ ∈
      (actual (.cta c) f.history).map Emission.event) :
    Go f (.wait (.phase c 0) .ge 1 (.atomic .cta .acquire)) := by
  have cnt := barrier_count (c:=.phase c 0) z.disc (by trivial)
  rw [init] at cnt
  have lower : 1 ≤ (arrivals (.phase c 0) f.trace).length := by
    obtain ⟨e,hit,ev⟩ := List.mem_map.mp ret
    have h : e.actor ∈ arrivals (.phase c 0) f.trace := by
      exact List.mem_filterMap.mpr ⟨(e.actor,e.event),
        List.mem_filterMap.mpr ⟨_,actual_mem_iff.mp hit,rfl⟩,by simp [ev,Event.bump?]⟩
    exact List.length_pos_of_mem h
  intro v read
  have eq : some (Counter.value (fun _ => 0) f.trace (.phase c 0)) = some v := read
  cases eq
  exact lower.trans cnt

private theorem signal (z : Ended n l rounds k4 width threads reach w m f)
    {q : Fin rounds} {p : Pair n l}
    (done_ : issued k4 width q p f.history) : Go f (pollEv q p) := by
  intro v h
  change (f.mem.cell (word q p)).readAs .nat = some v at h
  rw [z.done_ q p done_] at h
  simp at h
  exact h.symm

private def Released (q : Fin rounds) (r : PE n l) (f : Config Nat) :=
  ∀ v : PE n l, Mark.add (hostWord q r) ∈ (actual (.cta (cta q r v)) f.history).map Emission.event

private def Open (q : Fin rounds) (n l : Nat) (f : Config Nat) :=
  ∀ t : Fin rounds, t.val + 1 = q.val → ∀ r : PE n l, Released t r f

private theorem passed (z : Ended n l rounds k4 width threads reach w m f)
    {q : Fin rounds} {r : PE n l} (prior : ∀ t : Fin rounds, t.val+1 = q.val → Released t r f)
    (h : Follow f a [] (gate a q r ++ xs)) :
    Follow f a (gate a q r) xs := by
  unfold gate at *
  split
  next pos =>
    rw [dif_pos pos] at h
    apply h.next
    apply marker z (.host ⟨q.val-1,by omega⟩ r)
    intro b mem
    obtain ⟨v,_,rfl⟩ := Finset.mem_image.mp mem
    exact prior _ (by simp; omega) v
  next neg => rw [dif_neg neg] at h; exact h


private def Retired (a : Agent) (q : Fin rounds) (r : PE n l) (f : Config Nat) :=
  f.pc a = none ∧ Mark.add (hostWord q r) ∈ (actual a f.history).map Emission.event

private theorem sent (z : Ended n l rounds k4 width threads reach w m f)
    {q : Fin rounds} (p : Pair n l)
    (prior : ∀ t : Fin rounds, t.val+1 = q.val → Released t (issuer k4 p) f)
    (first : ∀ h : src p ≠ issuer k4 p, issued k4 width q (firstHop k4 p h) f.history) :
    issued k4 width q p f.history ∧ Retired (sender k4 q p) q (issuer k4 p) f := by
  have entry := cursor z (.put q p) (z.ctas _)
  simp only [actor,emits,List.append_assoc] at entry
  have rest := passed z prior entry
  have finish : ∀ {pre}, Follow f (sender k4 q p) pre
      [⟨sender k4 q p,.initiate (packet k4 width q p),.noValue⟩,
        release (sender k4 q p) q (issuer k4 p)] →
      issued k4 width q p f.history ∧ Retired (sender k4 q p) q (issuer k4 p) f := by
    intro pre checked
    have last := (checked.next trivial).next trivial
    exact ⟨last.mem (by simp),last.done.1,last.mem (by simp [release,Mark.add])⟩
  unfold relay at rest
  split at rest
  next h =>
    have post := (rest.next (signal z (first h))).next trivial
    exact finish (post.next (phase z (post.mem (by simp))))
  next => exact finish rest

private theorem packets (z : Ended n l rounds k4 width threads reach w m f)
    {q : Fin rounds} (prior : Open q n l f) (p : Pair n l) :
    issued k4 width q p f.history ∧ Retired (sender k4 q p) q (issuer k4 p) f := by
  apply sent z p (fun t ht => prior t ht _)
  intro h
  exact (sent z (firstHop k4 p h) (fun t ht => prior t ht _)
    (fun bad => (bad (firstHop_direct k4 p h).symm).elim)).1

private theorem returned (z : Ended n l rounds k4 width threads reach w m f)
    {q : Fin rounds} (prior : Open q n l f) (r : PE n l) (t : Fin threads)
    (quiet : ∀ u, ¬ step L f (.agent (lane q r t.val)) u) :
    f.pc (lane q r t.val) = none ∧ threadExit perCta (waitCtaId q r) ∈
      (actual (lane q r t.val) f.history).map Emission.event := by
  have en := cursor z (.wait q r) (z.ctas _)
  simp only [actor,emits] at en
  have arrival := (passed z (fun t ht => prior t ht _) en).next trivial
  have permitted : Go f (threadEntry perCta (waitCtaId q r) 1) := by
    apply marker z (.entry q r)
    intro b hit
    obtain rfl := Finset.mem_singleton.mp hit
    exact arrival.mem (by simp [Mark.slot,Mark.add,ctaEntry])
  have before := cursor z (.poll q r t) quiet
  simp only [actor,emits,List.cons_append,List.nil_append] at before
  have rest := before.next permitted
  have finish : ∀ {pre}, Follow f (lane q r t.val) pre
      [⟨lane q r t.val,threadExit perCta (waitCtaId q r),.noValue⟩] →
      f.pc (lane q r t.val) = none ∧ threadExit perCta (waitCtaId q r) ∈
        (actual (lane q r t.val) f.history).map Emission.event := by
    intro pre done_
    exact ⟨(done_.next trivial).done.1,(done_.next trivial).mem (by simp)⟩
  unfold lanePoll at rest
  split at rest
  · apply finish
    apply rest.next
    exact signal z (packets z prior _).1
  · exact finish rest

private theorem parents (z : Ended n l rounds k4 width threads reach w m f)
    {q : Fin rounds} (prior : Open q n l f) (r : PE n l)
    (quiet : ∀ (i : Fin threads) u, ¬ step L f (.agent (lane q r i.val)) u) :
    Retired (parent q r) q r f := by
  have en := cursor z (.wait q r) (z.ctas _)
  simp only [actor,emits] at en
  have arrival := (passed z (fun t ht => prior t ht _) en).next trivial
  have permitted : Go f (ctaExit perCta (waitCtaId q r) 1 threads) := by
    rw [ctaExit,one_mul]
    apply marker z (.exit q r)
    intro b hit
    obtain ⟨i,_,rfl⟩ := Finset.mem_image.mp hit
    exact (returned z prior r i (quiet i)).2
  have finish := (arrival.next permitted).next trivial
  exact ⟨finish.done.1,finish.mem (by simp [release,Mark.add])⟩

private theorem previous (z : Ended n l rounds k4 width threads reach w m f)
    (stop : ∀ a t, ¬ step L f (.agent a) t)
    (q : Fin rounds) : Open q n l f := by
  intro t ht r v
  have prior := previous z stop t
  by_cases same : r = v
  · subst v; exact (parents z prior r (fun _ => stop _)).2
  obtain ⟨p,rfl,rfl⟩ := exists_pair k4 r v same
  exact (packets z prior p).2.2
termination_by q.val
decreasing_by omega

theorem complete (z : Ended n l rounds k4 width threads reach w m f)
    (stop : ∀ a t, ¬ step L f (.agent a) t) :
    Complete f := by
  refine ⟨fun a => ?_,by simp [z.idle]⟩
  obtain ⟨_,run⟩ := z.reaches
  cases pos : f.pc a with
  | none => rfl
  | some c =>
    obtain ⟨i,rfl⟩ := role_of_pc run pos
    rw [← pos]
    cases i with
    | put q p => exact (packets z (previous z stop q) p).2.1
    | wait q r => exact (parents z (previous z stop q) r (fun _ => stop _)).1
    | poll q r t => exact (returned z (previous z stop q) r t (stop _)).1


/-- Holding back the first receive on a single destination does not stop
either the direct sends or the second-hop relay to that destination. -/
theorem send_twice (z : Ended n l 2 k4 width threads reach w m f) (p : Pair n l)
    (quiet : ∀ r : PE n l, r ≠ dst p → ∀ (i : Fin threads) t,
      ¬ step (launch n l 2 k4 width threads reach w) f
        (.agent (lane (0 : Fin 2) r i.val)) t) :
    issued k4 width (0 : Fin 2) p f.history ∧
      issued k4 width (1 : Fin 2) p f.history := by
  have base : Open (0 : Fin 2) n l f := by intro t ht; simp at ht
  have go (r : PE n l) (ok : r ≠ dst p) (t : Fin 2) (ht : t.val+1 = (1 : Fin 2).val) :
      Released t r f := by
    have eq : t = 0 := by fin_cases t <;> first | rfl | contradiction
    subst t
    intro v
    by_cases same : r = v
    · subst v; exact (parents z base r (quiet r ok)).2
    obtain ⟨b,rfl,rfl⟩ := exists_pair k4 r v same
    exact (packets z base b).2.2
  have other : issuer k4 p ≠ dst p := by
    unfold issuer
    split
    next h => exact fun eq => h.2 (Prod.mk.inj eq).2
    next => exact p.property
  refine ⟨(packets z base p).1, (sent z (q:=1) p (go _ other) ?_).1⟩
  intro h
  have direct := firstHop_direct k4 p h
  exact (sent z (q:=1) (firstHop k4 p h) (go _ (direct.symm ▸ p.property))
    (fun bad => (bad direct.symm).elim)).1

end Drain

#axiomsClean Drain.send_twice
#print_trust_assumptions Drain.send_twice

#axiomsClean Drain.complete
#print_trust_assumptions Drain.complete

end
end VeriTile.Bench.T03.RoundOrder.Grid
