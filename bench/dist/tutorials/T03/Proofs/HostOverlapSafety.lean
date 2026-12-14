import bench.dist.tutorials.T03.Proofs.HostOverlapDrain
import bench.dist.tutorials.T03.Proofs.HostPacketPending
import bench.dist.tutorials.T03.Proofs.HostRacePoll

/-! Unsigned #1433. Memory availability and fault freedom for the shared T03 scripts. A relay may read the first-hop bank only after its actual poll. -/
namespace VeriTile.Bench.T03.RoundOrder.Grid
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.RegionHandoff
noncomputable section
open Classical

variable {n l rounds threads width : Nat} {k4 : Bool} {reach : ShmemReach} {w : CellWrites}
  {m : DistState} {cs : Schedule} {f : Config Nat}


namespace Safety
local notation "L" => launch n l rounds k4 width threads reach w

private def OK (l : Launch Nat) (f : Config Nat) (x : Emission) : Prop :=
  x.event.AccessibleBy l.symm x.actor ∧
  (∀ k p m, (k,p,m) ∈ x.event.accesses → ¬ InFlight f.trace p) ∧
  ((∃ mem pending v, Fire l f.toMachine x mem pending v) ∨
     ∃ c cmp t mode old, x.data = .noValue ∧ x.event = .wait c cmp t mode ∧
       f.count? l.initialCount c = some old ∧ ¬ cmp.holds old t)

private theorem wait (a : Agent) (c : Counter) (cmp : Cmp) (t : Nat) (mode : Mode)
    (old : Nat) (typed : f.count? (L).initialCount c = some old)
    (legal : ∀ p, c = .word p → AccessibleAt (L).symm a p ∧ ¬ InFlight f.trace p) :
    OK L f ⟨a,.wait c cmp t mode,.noValue⟩ := by
  have good : ∀ k p mo, (k,p,mo) ∈ (Event.wait c cmp t mode).accesses →
      AccessibleAt (L).symm a p ∧ ¬ InFlight f.trace p := by
    intro k p mo h
    cases c <;> simp [Event.accesses] at h
    obtain ⟨_,rfl,_⟩ := h
    exact legal _ rfl
  refine ⟨fun _ _ _ h => (good _ _ _ h).1,fun _ _ _ h => (good _ _ _ h).2,?_⟩
  by_cases en : cmp.holds old t
  · exact .inl ⟨_,_,_,.wait _ _ _ _ _ old typed en⟩
  · exact .inr ⟨_,_,_,_,_,rfl,rfl,typed,en⟩

private theorem add (a : Agent) (c : Counter) (mode : Mode)
    (old : Nat) (typed : f.count? (L).initialCount c = some old)
    (legal : ∀ p, c = .word p → AccessibleAt (L).symm a p ∧ ¬ InFlight f.trace p) :
    OK L f ⟨a,.bump ⟨c,.add,1,mode⟩,.noValue⟩ := by
  have good : ∀ k p mo, (k,p,mo) ∈ (Event.bump ⟨c,.add,1,mode⟩).accesses →
      AccessibleAt (L).symm a p ∧ ¬ InFlight f.trace p := by
    intro k p mo h
    cases c <;> simp [Event.accesses,Bump.accesses] at h
    obtain ⟨_,rfl,_⟩ := h
    exact legal _ rfl
  exact ⟨fun _ _ _ h => (good _ _ _ h).1,fun _ _ _ h => (good _ _ _ h).2,
    .inl ⟨_,_,_,.bump _ _ old (fun _ => typed)⟩⟩

private theorem marker (run : Run (launch n l rounds k4 width threads reach w)
    ((launch n l rounds k4 width threads reach w).initial m) cs f)
    (zero : MarkerZero (n:=n) (l:=l) rounds m)
    (o : Mark n l rounds) (a : Agent) (access : AccessibleAt (L).symm a o.slot) :
    OK L f ⟨a,Mark.add o.slot,.noValue⟩ ∧
      ∀ v, OK L f ⟨a,Mark.take o.slot v,.noValue⟩ := by
  obtain ⟨v,h,_⟩ := Mark.ready run o (zero o)
  have legal : ∀ p, Counter.word o.slot = .word p →
      AccessibleAt (L).symm a p ∧ ¬ InFlight f.trace p := by
    intro p eq
    cases eq
    refine ⟨access,fun flying => ?_⟩
    obtain ⟨t,b,i,eq,_⟩ := in_flight_packet run flying
    exact o.dst_ne (k4:=k4) (width:=width) t b
      (List.mem_map.mpr ⟨i,List.mem_range.mpr i.isLt,eq.symm⟩)
  exact ⟨add _ _ _ v h legal,fun _ => wait _ _ _ _ _ v h legal⟩

private theorem polling (run : Run (launch n l rounds k4 width threads reach w)
    ((launch n l rounds k4 width threads reach w).initial m) cs f)
    (small : rounds ≤ 2) (fresh : Fresh (n:=n) (l:=l) rounds m)
    (q : Fin rounds) (p : Pair n l) (a : Agent) :
    OK L f ⟨a,pollEv q p,.noValue⟩ := by
  have typed : ∃ old : Nat, (f.mem.cell (word q p)).readAs .nat = some old := by
    rw [signal_status run small]
    split
    · exact ⟨count q,by simp⟩
    · obtain ⟨old,hold,_⟩ := fresh q p; exact ⟨_,hold⟩
  obtain ⟨v,hv⟩ := typed
  refine wait _ _ _ _ _ v hv ?_
  intro s eq
  cases eq
  refine ⟨⟨trivial,.inr rfl⟩,fun flying => ?_⟩
  obtain ⟨t,b,i,eq,_⟩ := in_flight_packet run flying
  exact word_ne_addr _ _ _ _ _ _ _ eq


private theorem initiating (run : Run (launch n l rounds k4 width threads reach w)
    ((launch n l rounds k4 width threads reach w).initial m) cs f)
    (small : rounds ≤ 2) (fresh : Fresh (n:=n) (l:=l) rounds m)
    (q : Fin rounds) (p : Pair n l) {k}
    (at_ : f.pc (sender k4 q p) = some (.waiting
      ⟨sender k4 q p,.initiate (packet k4 width q p),.noValue⟩ [] k)) :
    OK L f ⟨sender k4 q p,.initiate (packet k4 width q p),.noValue⟩ := by
  have free (i : Fin width) :
      ¬ InFlight f.trace (addr width q (issuer k4 p) (src p) i) := by
    by_cases h : src p ≠ issuer k4 p
    · apply published_free run small q (firstHop k4 p h) i
      apply poll_published run small _ _ _ (b:=sender k4 q p)
      · rcases actual_cursor run (.put q p) with ⟨bad,_⟩|⟨j,_,hist,bad|⟨em,get,pos⟩⟩
        · simp [actor,at_] at bad
        · simp [actor,at_] at bad
        simp only [actor] at pos hist
        rw [at_] at pos; cases pos
        rw [hist]
        simp only [emits,relay,dif_pos h,gate] at get ⊢
        split_ifs at get ⊢
        all_goals
          cases j with
          | zero => simp [pollEv] at get
          | succ j =>
            cases j with
            | zero => simp [pollEv] at get
            | succ j => simp [List.take_succ_cons]
      · obtain ⟨old,read,ne⟩ := fresh q (firstHop k4 p h)
        rw [read]; exact fun eq => ne (Option.some.inj eq)
    · rw [← not_not.mp h]; exact self_free run q (src p) i
  have good : ∀ k a mo, (k,a,mo) ∈ (Event.initiate (packet k4 width q p)).accesses →
      AccessibleAt (L).symm (sender k4 q p) a ∧ ¬ InFlight f.trace a := by
    intro k a mo acc
    rw [Event.accesses] at acc
    split at acc
    · cases acc
    obtain ⟨_,hs,eq⟩ := List.mem_map.mp acc
    cases eq
    obtain ⟨i,hj,rfl⟩ := List.mem_map.mp hs
    exact ⟨⟨trivial,.inr rfl⟩,free ⟨i,List.mem_range.mp hj⟩⟩
  exact ⟨fun _ _ _ h => (good _ _ _ h).1,fun _ _ _ h => (good _ _ _ h).2,
    .inl ⟨_,_,_,.initiate _ _ (packet_sizes ..)⟩⟩

private theorem gateOk (run : Run (launch n l rounds k4 width threads reach w)
    ((launch n l rounds k4 width threads reach w).initial m) cs f)
    (zero : MarkerZero (n:=n) (l:=l) rounds m) {e a q r}
    (mem : e ∈ gate (rounds:=rounds) (n:=n) (l:=l) a q r) : OK L f e := by
  unfold gate at mem
  split at mem
  · cases List.mem_singleton.mp mem
    exact (marker run zero (.host _ r) a ⟨trivial,.inr rfl⟩).2 _
  · cases mem

private theorem waiting (run : Run (launch n l rounds k4 width threads reach w)
    ((launch n l rounds k4 width threads reach w).initial m) cs f)
    (small : rounds ≤ 2) (zero : MarkerZero (n:=n) (l:=l) rounds m)
    (fresh : Fresh (n:=n) (l:=l) rounds m)
    {i : Role n l rounds threads} {e k}
    (at_ : f.pc (actor k4 i) = some (.waiting e [] k)) (mem : e ∈ emits k4 width i) :
    OK L f e := by
  cases i with
  | put q p =>
    rcases List.mem_append.mp mem with before | last
    · rcases List.mem_append.mp before with early | rel
      · exact gateOk run zero early
      unfold relay at rel
      split at rel
      · simp only [List.mem_cons,List.not_mem_nil,or_false] at rel
        rcases rel with rfl|rfl|rfl
        · exact polling run small fresh _ _ _
        · exact add _ _ _ _ rfl (by intro _ eq; cases eq)
        · exact wait _ _ _ _ _ _ rfl (by intro _ eq; cases eq)
      · cases rel
    · simp only [List.mem_cons,List.not_mem_nil,or_false] at last
      rcases last with rfl|rfl
      · exact initiating run small fresh _ _ at_
      · exact (marker run zero (.host q (issuer k4 p)) _ ⟨trivial,.inr rfl⟩).1
  | wait q r =>
    rcases List.mem_append.mp mem with early|rest
    · exact gateOk run zero early
    simp only [List.mem_cons,List.not_mem_nil,or_false] at rest
    rcases rest with rfl|rfl|rfl
    · exact (marker run zero (.entry q r) (parent q r) ⟨rfl,trivial⟩).1
    · exact (marker run zero (.exit q r) (parent q r) ⟨rfl,trivial⟩).2 _
    · exact (marker run zero (.host q r) _ ⟨trivial,.inr rfl⟩).1
  | poll q r t =>
    rcases List.mem_append.mp mem with before|last
    · rcases List.mem_append.mp before with first|body
      · cases List.mem_singleton.mp first
        exact (marker run zero (.entry q r) (lane q r t) ⟨rfl,trivial⟩).2 _
      unfold lanePoll at body
      split at body
      · cases List.mem_singleton.mp body; exact polling run small fresh _ _ _
      · cases body
    · cases List.mem_singleton.mp last
      exact (marker run zero (.exit q r) (lane q r t) ⟨rfl,trivial⟩).1


private theorem pending (run : Run (launch n l rounds k4 width threads reach w)
    ((launch n l rounds k4 width threads reach w).initial m) cs f)
    {o} (ho : o ∈ f.pending) : ¬ PendingFault L f o := by
  obtain ⟨q,p,_,same⟩ := pending_packet run ho
  have global_ : ∀ kind a mode, (kind,a,mode) ∈ (Event.complete o.transfer).accesses →
      ∃ r, a.space = .global r := by
    rw [same]
    intro k a md mem
    rcases completion_cases mem with rfl|⟨_,rfl|rfl⟩ <;> exact ⟨_,rfl⟩
  rintro (bad|⟨k,a,md,mem,bad⟩|⟨b,h,op,_⟩|⟨b,a,h,sig,acc⟩)
  · apply bad
    intro k a md mem
    obtain ⟨r,hr⟩ := global_ k a md mem
    simp [AccessibleAt,hr,Accessible,launch]
  · obtain ⟨r,hr⟩ := global_ k a md mem
    rw [hr] at bad; exact bad trivial
  · rw [same] at h; cases h; cases op
  · rw [same] at h acc; cases h; cases sig
    obtain ⟨i,_,eq⟩ := List.mem_map.mp acc
    exact word_ne_addr _ _ _ _ _ _ _ eq.symm
end Safety

local notation "L" => launch n l rounds k4 width threads reach w

theorem no_fault (run : Run (launch n l rounds k4 width threads reach w)
    ((launch n l rounds k4 width threads reach w).initial m) cs f)
    (sound : SoundLaunch L)
    (small : rounds ≤ 2) (zero : MarkerZero (n:=n) (l:=l) rounds m)
    (fresh : Fresh (n:=n) (l:=l) rounds m) :
    ¬ Fault L f := by
  rintro (⟨a,c,pos,stuck,bad⟩|⟨o,mem,bad⟩)
  · cases c with
    | ready i => exact stuck ⟨_,.segment pos rfl rfl (by simp [launch]) rfl⟩
    | waiting h t k =>
      obtain ⟨rfl,i,rfl,mem⟩ := waiting_script run pos
      obtain ⟨access,free,good⟩ := Safety.waiting run small zero fresh pos mem
      obtain ⟨j,hj⟩ := List.mem_iff_getElem?.mp mem
      have owned := (sound.groups (actor k4 i) j f.mem h [] (fun _ => j+1)
        (by simp [launch,hj])).2
      apply bad
      refine ⟨owned,?_⟩
      by_cases fence : PendingFence f.toMachine h
      · exact ⟨[],h,[],_,_,rfl,.nil _,access,free,.inl fence⟩
      rcases good with ⟨_,_,_,fire⟩|blocked
      · exact (stuck ⟨_,.fire pos owned (.cons access free fence fire (.nil _))⟩).elim
      · exact ⟨[],h,[],_,_,rfl,.nil _,access,free,.inr blocked⟩
  · exact Safety.pending run mem bad

theorem can_complete (sound : SoundLaunch L)
    (small : rounds ≤ 2) (zero : MarkerZero (n:=n) (l:=l) rounds m)
    (fresh : Fresh (n:=n) (l:=l) rounds m) :
    CanCompleteFromEveryPrefix L m := by
  intro cs f run
  obtain ⟨ys,g,more,stop⟩ := terminal_exists run
  have both := link run more
  have idle := pending_nil_of_stopped both small stop
  refine ⟨ys,g,more,Drain.complete (n:=n) (l:=l) (rounds:=rounds) (k4:=k4)
    (width:=width) (threads:=threads) (reach:=reach) (w:=w) (m:=m)
    ⟨⟨_,both⟩,fun _ => stop _,no_fault both sound small zero fresh,idle,zero,sound.rosters _ _ _ both,?_⟩ (fun _ => stop _)⟩
  intro q p sent
  apply published_word both small q p
  by_contra bad
  obtain ⟨_,mem,_⟩ := pending_of_issued both q p sent bad
  simp [idle] at mem


#axiomsClean no_fault
#print_trust_assumptions no_fault
#axiomsClean can_complete
#print_trust_assumptions can_complete

end
end VeriTile.Bench.T03.RoundOrder.Grid
