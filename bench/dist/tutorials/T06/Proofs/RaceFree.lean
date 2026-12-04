import bench.dist.tutorials.T06.Proofs.PhysicalValues

namespace VeriTile.Bench.T06.WorldBarrier
open VeriTile.Dist
open private fields appendRun from bench.dist.tutorials.T06.Proofs.BarrierSweep
open private everyPayload Payload uniqueDst separate from bench.dist.tutorials.T06.Proofs.PhysicalValues
open private balanced runBalance from bench.dist.tutorials.T06.CounterRuns
open private events idle from bench.dist.tutorials.T06.Proofs.WorldRun
open private Position keepPosition from bench.dist.tutorials.T06.Proofs.CompletedEvents

private inductive Here : Occurrence → Prop
  | segment (a : Agent) : Here (.segment a ∅ ∅)
  | source {a e} (src : SourceEvent a e) : Here (.issued a ⟨a,e,.noValue⟩)
  | delivery (a : Agent) (r : Fin 4) (n : Nat) : Here (.delivered a (transfer r) n)

private theorem historyHere {w : CellWrites} {init : DistState} {cs f}
    (run : Run (launch Bool.true w) ((launch Bool.true w).initial init) cs f) : ∀ o ∈ f.history, Here o := by
  have next {s t : Config Nat} {pre ch} (prefix_ : Run (launch Bool.true w) ((launch Bool.true w).initial init) pre s)
      (ok : ∀ o ∈ s.history, Here o) (one : step (launch Bool.true w) s ch t) : ∀ o ∈ t.history, Here o := by
    cases one with
    | segment _ code _ _ _ =>
      intro o mem
      rcases List.mem_append.mp mem with prev | last
      · exact ok _ prev
      · obtain rfl := List.mem_singleton.mp last
        rw [code]; exact .segment _
    | fire atPC _ group =>
      obtain ⟨e,src,rfl,rfl⟩ := waiting_own_event prefix_ atPC
      cases group with
      | cons _ _ _ _ rest =>
        cases rest
        intro o mem
        rcases List.mem_append.mp mem with prev | last
        · exact ok _ prev
        · obtain rfl := List.mem_singleton.mp last; exact .source src
    | @deliver pre' post' tok b old queue _ _ _ _ _ _ =>
      obtain ⟨_,snapshot,_⟩ := everyPayload prefix_
      obtain ⟨r,tr,_⟩ := snapshot tok (by simp [queue])
      intro o mem
      rcases List.mem_append.mp mem with prev | last
      · exact ok _ prev
      · obtain rfl := List.mem_singleton.mp last
        rw [tr]; exact .delivery _ _ _
  have go {s t : Config Nat} {pre acts} (prefix_ : Run (launch Bool.true w) ((launch Bool.true w).initial init) pre s)
      (steps : Run (launch Bool.true w) s acts t) (ok : ∀ o ∈ s.history, Here o) : ∀ o ∈ t.history, Here o := by
    induction steps generalizing pre with
    | nil => exact ok
    | cons one _ ih => exact ih (appendRun prefix_ (.cons one (.nil _))) (next prefix_ ok one)
  exact go (.nil _) run (by simp [Launch.initial])

private theorem uniqueTransfer {r q : Fin 4} (h : transfer r = transfer q) : r = q := by
  apply uniqueDst
  have hd := congrArg Transfer.dst h
  rw [(fields r).2.1,(fields q).2.1] at hd
  exact (List.cons.inj hd).1

private theorem uniqueIssuer {r q : Fin 4} (h : issuer r = issuer q) : r = q := by
  apply Fin.ext
  exact congrArg Agent.rankOf h

private theorem issuer_not_proxy (r q : Fin 4) : issuer r ≠ proxy q := by
  simp [issuer,proxy]

private def issueCount (h : History) (r : Fin 4) :=
  (h.filterMap Occurrence.event?).countP fun x => x.2 = .initiate (transfer r)

private theorem issueCount_eq (h : History) (r : Fin 4) (ok : ∀ o ∈ h, Here o) :
    issueCount h r = (programEvents h (issuer r)).length := by
  induction h with
  | nil => rfl
  | cons o os ih =>
    have tail := ih (fun x hx => ok x (List.mem_cons_of_mem _ hx))
    have entry := ok o (List.mem_cons_self ..)
    cases entry with
    | segment => exact tail
    | delivery a q n => simpa [issueCount,programEvents,Occurrence.event?,List.countP_cons] using tail
    | source src =>
      cases src with
      | initiate q eq =>
        subst eq
        by_cases same : q = r
        · subst q
          simpa [issueCount,programEvents,Occurrence.event?,List.countP_cons] using congrArg Nat.succ tail
        · have distinct : transfer q ≠ transfer r := fun h => same (uniqueTransfer h)
          have actors : issuer q ≠ issuer r := fun h => same (uniqueIssuer h)
          simpa [issueCount,programEvents,Occurrence.event?,List.countP_cons,distinct,actors] using tail
      | acquire q k eq =>
        subst eq
        simpa [issueCount,programEvents,Occurrence.event?,waitFor,List.countP_cons,Ne.symm (issuer_not_proxy r q)] using tail
      | arrive q eq =>
        subst eq
        simpa [issueCount,programEvents,Occurrence.event?,WorldBarrier.arrive,List.countP_cons,Ne.symm (issuer_not_proxy r q)] using tail
      | leave q eq =>
        subst eq
        simpa [issueCount,programEvents,Occurrence.event?,waitAll,List.countP_cons,Ne.symm (issuer_not_proxy r q)] using tail

private theorem issued_once {w : CellWrites} {init : DistState} {f cs}
    (run : Run (launch Bool.true w) ((launch Bool.true w).initial init) cs f) (r : Fin 4) : issueCount f.history r ≤ 1 := by
  let a := issuer r
  have start : (launch Bool.true w).start a = some 0 := by simp [a,launch,issuer,Agent.rankOf,r.isLt]
  have code : events Bool.true a = [.initiate (transfer r)] := by simp [a,events,issuer,Agent.rankOf]
  have go {s t : Config Nat} {acts} (steps : Run (launch Bool.true w) s acts t)
      (ok : Position (events Bool.true a) a (programEvents s.history a) (s.pc a)) :
      Position (events Bool.true a) a (programEvents t.history a) (t.pc a) := by
    induction steps with
    | nil => exact ok
    | cons one _ ih => exact ih (keepPosition ok one)
  have pos := go run (by simp [Position,Launch.initial,start,programEvents])
  rw [issueCount_eq _ _ (historyHere run)]
  change (programEvents f.history a).length ≤ 1
  rw [code] at pos
  cases where_ : f.pc a with
  | none => rw [where_] at pos; rw [show programEvents f.history a = _ from pos]; simp
  | some cur =>
    rw [where_] at pos
    cases cur with
    | ready n => rw [pos.2]; simp
    | waiting x xs k => obtain ⟨_,_,_,_,_,_,seen⟩ := pos; rw [seen]; simp


/-- At two different ordered indices, matching projections contribute at
least two counts even when other occurrences have no event projection. -/
private theorem twoCounts {α β} (g : α → Option β) (accepts : β → Bool)
    (h : List α) {i j : Nat} {x y : α} {a b : β} (lt : i < j) (left : h[i]? = some x)
    (right : h[j]? = some y) (ga : g x = some a) (gb : g y = some b)
    (ma : accepts a = Bool.true) (mb : accepts b = Bool.true) :
    2 ≤ (h.filterMap g).countP accepts := by
  induction h generalizing i j with
  | nil => simp at left
  | cons z zs ih =>
    cases j with
    | zero => omega
    | succ j =>
      simp only [List.getElem?_cons_succ] at right
      cases i with
      | zero =>
        simp only [List.getElem?_cons_zero,Option.some.injEq] at left
        subst z
        have mem : b ∈ zs.filterMap g := List.mem_filterMap.mpr ⟨y,List.mem_of_getElem? right,gb⟩
        have pos := List.countP_pos_iff.mpr ⟨b,mem,mb⟩
        rw [List.filterMap_cons,ga,List.countP_cons_of_pos ma]
        omega
      | succ i =>
        have bound := ih (Nat.lt_of_succ_lt_succ lt) (by simpa using left) right
        cases e : g z <;> simp [e,List.countP_cons] <;> omega

private theorem classifyAccess {o : Occurrence} {p k m} (ok : Here o) (access : o.access p k m) :
    (∃ r : Fin 4, p = srcOf r ∧ k = .load) ∨
    (∃ (r : Fin 4) (a : Agent), p = dstOf r ∧ o.event? = some (a,.complete (transfer r))) := by
  cases ok with
  | segment a => cases k <;> cases m <;> simp_all [Occurrence.access]
  | source src =>
    cases src with
    | initiate r who =>
      change (k,p,m) ∈ (Event.initiate (transfer r)).accesses at access
      simp [Event.accesses,(fields r).2.2.1,(fields r).1] at access
      obtain ⟨rfl,rfl,_⟩ := access
      exact Or.inl ⟨r,rfl,rfl⟩
    | acquire r q who => simp [Occurrence.access,waitFor,Event.accesses] at access
    | arrive r who => simp [Occurrence.access,WorldBarrier.arrive,Event.accesses,Bump.accesses] at access
    | leave r who => simp [Occurrence.access,waitAll,Event.accesses] at access
  | delivery a r n =>
    change (k,p,m) ∈ (Event.complete (transfer r)).accesses at access
    simp [Event.accesses,(fields r).2.2.1,(fields r).2.1,(fields r).2.2.2,Bump.accesses] at access
    obtain ⟨_,rfl,_⟩ := access
    exact Or.inr ⟨r,a,rfl,rfl⟩

/-- Race freedom includes every unfinished schedule of this K12/host GE4
phase. Its source and destination regions are distinct, each peer slot has a
unique issuer, and the actual cursor emits that issuer's operation at most
once. Balanced pending/delivery counts prevent repeated destination writes. -/
theorem phase_drf (w : CellWrites) (init : DistState) : DRF (launch Bool.true w) init := by
  intro cs f run race
  obtain ⟨i,j,x,y,p,k,k',m,m',lt,l,r,ax,ay,writes,_,_⟩ := race
  have one := classifyAccess (historyHere run x (List.mem_of_getElem? l)) ax
  have two := classifyAccess (historyHere run y (List.mem_of_getElem? r)) ay
  rcases one with ⟨a,rfl,rfl⟩ | ⟨a,owner,rfl,left⟩
  · rcases two with ⟨_,_,rfl⟩ | ⟨b,_,cross,_⟩
    · cases writes <;> contradiction
    · exact separate a b cross
  · rcases two with ⟨b,cross,_⟩ | ⟨b,actor,equal,right⟩
    · exact separate b a cross.symm
    · have same := uniqueDst equal
      subst b
      have lower := twoCounts Occurrence.event? (fun x => decide (x.2 = .complete (transfer a)))
        f.history lt l r left right (by simp) (by simp)
      have balance := runBalance run (transfer a) (by simp [balanced,Launch.initial,Machine.trace])
      have upper := issued_once run a
      change f.trace.countP (fun x => x.2 = .initiate (transfer a)) ≤ 1 at upper
      change 2 ≤ f.trace.countP (fun x => x.2 = .complete (transfer a)) at lower
      unfold balanced at balance
      omega

#axiomsClean phase_drf
#print_trust_assumptions phase_drf
end VeriTile.Bench.T06.WorldBarrier
