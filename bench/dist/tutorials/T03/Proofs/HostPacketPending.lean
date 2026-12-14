import bench.dist.tutorials.T03.Proofs.HostPacketState
import bench.dist.tutorials.T03.Proofs.HostRaceCount

/-! Unsigned #1433. Each pending transfer remains deliverable. Distinct
physical slices are disjoint for adjacent calls, and the NBI completion
reads a self slice that no delivery writes. -/
namespace VeriTile.Bench.T03.RoundOrder.Grid
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.RegionHandoff
open Classical

variable {n l rounds threads width : Nat} {k4 : Bool} {reach : ShmemReach} {w : CellWrites}
  {m : DistState} {cs : Schedule} {f : Config Nat}

theorem pending_of_issued
    (run : Run (launch n l rounds k4 width threads reach w)
      ((launch n l rounds k4 width threads reach w).initial m) cs f)
    (q : Fin rounds) (p : Pair n l) (sent : issued k4 width q p f.history)
    (nd : ¬ published k4 width q p f.history) :
    ∃ o ∈ f.pending, o.owner = sender k4 q p ∧ o.transfer = packet k4 width q p := by
  let model := launch n l rounds k4 width threads reach w
  let ok (v : Config Nat) := issued k4 width q p v.history → ¬ published k4 width q p v.history →
    ∃ o ∈ v.pending, o.owner = sender k4 q p ∧ o.transfer = packet k4 width q p
  have go {s u ps ds} (seen : Run model (model.initial m) ps s)
      (r : Run model s ds u) (inv : ok s) : ok u := by
    induction r generalizing ps with
    | nil => exact inv
    | @cons old nxt _ _ _ st _ ih =>
      apply ih (run_snoc seen st)
      intro sent nd
      cases st with
      | segment =>
        apply inv
        · simpa [issued,actual] using sent
        · simpa [published] using nd
      | @fire a h t k final vs pos _ grp =>
        obtain ⟨rfl,i,_,valid⟩ := waiting_script seen pos
        obtain ⟨v,fire,hist⟩ := fire_single grp
        have before : ¬ published k4 width q p old.history := by simpa [published,hist] using nd
        have issue : issued k4 width q p old.history ∨ h.event = .initiate (packet k4 width q p) := by
          by_cases same : a = sender k4 q p
          · simpa [issued,actual,hist,same,eq_comm] using sent
          · exact .inl (by simpa [issued,actual,hist,same] using sent)
        have pending {s x mem os v} (fire : Fire model s x mem os v) :
            (∀ o ∈ s.pending, o ∈ os) ∧ (x.event = .initiate (packet k4 width q p) →
              ∃ o ∈ os, o.owner = x.actor ∧ o.transfer = packet k4 width q p) := by
          cases fire <;> simp
          exact ⟨fun _ mem => .inr mem,fun same => .inl same⟩
        rcases issue with prev|ev
        · obtain ⟨o,mem,who,tr⟩ := inv prev before
          exact ⟨_,(pending fire).1 o mem,who,tr⟩
        · obtain ⟨t,b,_,who,eq⟩ := emits_contains_packet valid ev
          obtain ⟨rfl,rfl⟩ := packet_inj eq
          obtain ⟨o,mem,own,tr⟩ := (pending fire).2 ev
          exact ⟨o,mem,own.trans who,tr⟩
      | @deliver pre post o z value eq bound =>
        obtain ⟨u,mem,who,tr⟩ := inv (by simpa [issued,actual] using sent)
          (fun ⟨j,h⟩ => nd ⟨j,List.mem_append_left _ h⟩)
        rw [eq] at mem
        refine ⟨u,?_,who,tr⟩
        rcases List.mem_append.mp mem with h|h
        · exact List.mem_append_left _ h
        rcases List.mem_cons.mp h with same|h
        · subst u
          exact (nd ⟨_,List.mem_append_right _ (by rw [who,tr]; exact .head _)⟩).elim
        · exact List.mem_append_right _ h
  exact go (.nil _) run (by simp [model,ok,Launch.initial,issued,actual]) sent nd

theorem in_flight_packet
    (run : Run (launch n l rounds k4 width threads reach w)
      ((launch n l rounds k4 width threads reach w).initial m) cs f)
    {a} (hit : InFlight f.trace a) :
    ∃ t : Fin rounds, ∃ b : Pair n l, ∃ j : Fin width,
      a = addr width t (dst b) (src b) j ∧ ¬ published k4 width t b f.history := by
  obtain ⟨tr,pos,mem⟩ := hit
  rw [Transfer.pending,packet_balance run,Nat.add_sub_cancel_left] at pos
  obtain ⟨o,pend,eq⟩ := List.countP_pos_iff.mp pos
  obtain ⟨t,b,_,same⟩ := pending_packet run pend
  have e : tr = packet k4 width t b := (of_decide_eq_true eq).symm.trans same
  subst tr
  obtain ⟨j,hj,rfl⟩ := List.mem_map.mp mem
  refine ⟨t,b,⟨j,List.mem_range.mp hj⟩,rfl,?_⟩
  rintro ⟨k,hk⟩
  have done : 0 < f.trace.countP (fun x => x.2 = .complete (packet k4 width t b)) :=
    List.countP_pos_iff.mpr ⟨_,List.mem_filterMap.mpr ⟨_,hk,rfl⟩, by simp⟩
  have once := initiated_once run t b
  rw [packet_balance run] at once
  omega

theorem self_free
    (run : Run (launch n l rounds k4 width threads reach w)
      ((launch n l rounds k4 width threads reach w).initial m) cs f)
    (q : Fin rounds) (r : PE n l) (i : Fin width) : ¬ InFlight f.trace (addr width q r r i) := by
  intro hit
  obtain ⟨t,b,j,eq,_⟩ := in_flight_packet run hit
  obtain ⟨_,hr,hs,_⟩ := addr_inj eq
  exact b.property (hs.symm.trans hr)

theorem published_free
    (run : Run (launch n l rounds k4 width threads reach w)
      ((launch n l rounds k4 width threads reach w).initial m) cs f)
    (small : rounds ≤ 2) (q : Fin rounds) (p : Pair n l) (i : Fin width)
    (hit : published k4 width q p f.history) :
    ¬ InFlight f.trace (addr width q (dst p) (src p) i) := by
  intro flying
  obtain ⟨t,b,j,eq,no⟩ := in_flight_packet run flying
  obtain ⟨bank,hr,hs,_⟩ := addr_inj eq
  exact no (by rw [← adjacent small bank,← pair_inj hs hr]; exact hit)

private theorem no_fence {i : Role n l rounds threads} {e mode}
    (mem : e ∈ emits k4 width i) : e.event ≠ .fence mode := by
  cases i <;> simp only [emits,gate,relay,lanePoll] at mem
  all_goals
    split_ifs at mem <;> simp at mem
    repeat' first | (rcases mem with mem|mem) | (subst e)
    all_goals simp [release,ctaEntry,ctaExit,threadEntry,threadExit,pollEv]

theorem completion_cases {q : Fin rounds} {p : Pair n l} {kind a mode}
    (mem : (kind,a,mode) ∈ (Event.complete (packet k4 width q p)).accesses) :
    a = word q p ∨ ∃ i : Fin width,
      a = addr width q (dst p) (src p) i ∨ a = addr width q (src p) (src p) i := by
  rcases List.mem_append.mp mem with h|h
  · right
    rcases List.mem_append.mp h with hd|hs
    · obtain ⟨v,hv,eq⟩ := List.mem_map.mp hd
      cases eq
      obtain ⟨j,hj,rfl⟩ := List.mem_map.mp hv
      exact ⟨⟨j,List.mem_range.mp hj⟩,.inl rfl⟩
    split at hs
    · rename_i nbi_
      obtain ⟨v,hv,eq⟩ := List.mem_map.mp hs
      cases eq
      obtain ⟨j,hj,rfl⟩ := List.mem_map.mp hv
      exact ⟨⟨j,List.mem_range.mp hj⟩,.inr (by rw [nbi_direct (k4:=k4) (p:=p) nbi_])⟩
    · contradiction
  · left
    simp [packet,signal,Bump.accesses] at h
    exact h.2.1

theorem delivery_enabled
    (run : Run (launch n l rounds k4 width threads reach w)
      ((launch n l rounds k4 width threads reach w).initial m) cs f)
    (small : rounds ≤ 2) {o} (mem : o ∈ f.pending) :
    ∃ t, step (launch n l rounds k4 width threads reach w) f (.delivery o.start) t := by
  obtain ⟨q,p,who,tr⟩ := pending_packet run mem
  obtain ⟨pre,post,eq⟩ := List.append_of_mem mem
  refine ⟨_,.deliver (b:=signal q p) (old:=0) eq (by rw [tr]; rfl)
    (by intro h; cases h) ?_ ?_ ?_ ?_⟩
  · rintro prior _ ⟨_,_,⟨a,i,mode,_,_,_,_,fence⟩,_⟩
    cases pos : f.history[i]? with
    | none => rw [pos] at fence; cases fence
    | some u =>
      rw [pos] at fence
      have hit := List.mem_of_getElem? pos
      cases u <;> simp [Occurrence.event?] at fence
      obtain ⟨role,_,ev⟩ := role_of_issued run hit
      exact no_fence ev fence.2
  · intro a word_ hit
    cases word_
    rw [tr] at hit
    obtain ⟨j,_,eq⟩ := List.mem_map.mp hit
    exact word_ne_addr q q p _ j _ _ eq.symm
  · rw [tr]
    intro kind a mode h
    rcases completion_cases h with rfl|⟨i,rfl|rfl⟩ <;>
      exact ⟨accessible_global _ _,.inr rfl⟩
  · rw [tr]
    intro kind a mode h other ho hd
    have otherMem : other ∈ f.pending := by
      rw [eq]
      rcases List.mem_append.mp ho with left|right
      · exact List.mem_append_left _ left
      · exact List.mem_append_right _ (.tail _ right)
    obtain ⟨t,b,_,tb⟩ := pending_packet run otherMem
    rw [tb] at hd
    obtain ⟨j,hj,rfl⟩ := List.mem_map.mp hd
    have hj' := List.mem_range.mp hj
    rcases completion_cases h with flag|⟨i,d|s⟩
    · exact word_ne_addr q t p _ j _ _ flag.symm
    · obtain ⟨bank,dest,src_,_⟩ := addr_inj (i:=⟨j,hj'⟩) d
      obtain rfl := adjacent small bank
      obtain rfl := pair_inj src_ dest
      have once := initiated_once run t b
      have second : 0 < (pre ++ post).countP (fun u => u.transfer = packet k4 width t b) :=
        List.countP_pos_iff.mpr ⟨_,ho,by simp [tb]⟩
      rw [packet_balance run,eq,List.countP_append,List.countP_cons] at once
      rw [List.countP_append] at second
      simp [tr] at once
      omega
    · obtain ⟨_,dest,src_,_⟩ := addr_inj (i:=⟨j,hj'⟩) s
      exact b.property (src_.trans dest.symm)

theorem pending_nil_of_stopped
    (run : Run (launch n l rounds k4 width threads reach w)
      ((launch n l rounds k4 width threads reach w).initial m) cs f)
    (small : rounds ≤ 2)
    (stop : ∀ d t, ¬ step (launch n l rounds k4 width threads reach w) f d t) :
    f.pending = [] := by
  cases eq : f.pending with
  | nil => rfl
  | cons o os =>
    obtain ⟨t,h⟩ := delivery_enabled run small (o:=o) (by rw [eq]; exact .head _)
    exact (stop _ t h).elim

#axiomsClean pending_of_issued
#print_trust_assumptions pending_of_issued
#axiomsClean self_free
#print_trust_assumptions self_free
#axiomsClean published_free
#print_trust_assumptions published_free
#axiomsClean delivery_enabled
#print_trust_assumptions delivery_enabled
#axiomsClean pending_nil_of_stopped
#print_trust_assumptions pending_nil_of_stopped

end VeriTile.Bench.T03.RoundOrder.Grid
