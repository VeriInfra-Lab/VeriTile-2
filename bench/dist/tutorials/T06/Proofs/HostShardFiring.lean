import bench.dist.tutorials.T06.Proofs.HostShardIssue

/-! Unsigned #1536. Firing witnesses in the actual combined history,
including every final CTA and the four world-barrier proxies. -/
namespace VeriTile.Bench.T06.HostShard.Shape
open VeriTile.Dist VeriTile.Triton WholeGrid
variable {g : Shape} {s t : Config Nat}

theorem fireHistory {l : Launch Nat} {a m u xs vs} (f : FireGroup l a m xs u vs) :
    u.history = m.history ++ xs.map (.issued a) := by
  induction f with
  | nil => simp
  | cons _ _ _ _ _ ih => rw [ih]; simp [List.append_assoc]

theorem past {cs} (r : Run g.launch s cs t) {o} (m : o ∈ s.history) : o ∈ t.history := by
  induction r with
  | nil => exact m
  | cons st _ ih =>
    apply ih
    cases st with
    | segment | deliver => exact List.mem_append.mpr (.inl m)
    | fire _ _ fg => rw [fireHistory fg]; exact List.mem_append.mpr (.inl m)

def due (g : Shape) (a : Agent) (j : Nat) (p : Option (Cursor Nat)) : Prop :=
  ∃ i, i ≤ j ∧ (p = some (.ready i) ∨ ∃ e, (script g.tma g.rows g.cols a)[i]? = some e ∧
    p = some (.waiting ⟨a,e,.noValue⟩ [] (fun _ => i+1)))

theorem occurs {cs} {a : Agent} {j : Nat} {e}
    (run : Run g.launch s cs t) (done_ : Complete t)
    (active : isActive g.tma g.rows g.cols a = Bool.true)
    (at_ : (script g.tma g.rows g.cols a)[j]? = some e)
    (due_ : g.due a j (s.pc a)) :
    .issued a ⟨a,e,.noValue⟩ ∈ t.history := by
  have program : g.launch.program a = g.suffix.program a := by
    rcases active_cases active with ⟨_,rfl⟩ | ⟨_,_,_,_,rfl⟩ | ⟨_,rfl⟩ <;> rfl
  induction run with
  | nil =>
    rw [done_.1] at due_
    simp [due] at due_
  | cons st tail ih =>
    cases st with
    | @segment b pc seg m pos code _ _ _ =>
      apply ih done_
      by_cases eq : a = b
      · subst eq
        obtain ⟨i,le,h⟩ := due_
        rw [pos] at h
        rcases h with h | ⟨_,_,bad⟩
        · cases h
          have lt := Nat.lt_of_le_of_lt le (List.getElem?_eq_some_iff.mp at_).choose
          have hi := List.getElem?_eq_getElem lt
          refine ⟨_,le,.inr ⟨_,hi,?_⟩⟩
          simp only [Function.update_self,program,suffix,WholeGrid.launch,hi,Next.cursor]
        · cases bad
      · simpa only [Function.update_of_ne eq] using due_
    | @fire b h xs k m vs pos own fg =>
      by_cases eq : a = b
      · subst eq
        obtain ⟨i,le,h⟩ := due_
        rw [pos] at h
        rcases h with bad | ⟨v,get,ok⟩
        · cases bad
        cases ok
        rcases Nat.lt_or_eq_of_le le with lt | rfl
        · apply ih done_
          exact ⟨i+1,lt,.inl (by simp)⟩
        · rw [get] at at_
          cases at_
          apply past tail
          rw [fireHistory fg]
          simp
      · apply ih done_; simpa only [Function.update_of_ne eq] using due_
    | deliver => exact ih done_ due_

def Fired (g : Shape) (h : History) : Prop :=
  (∀ (r : Fin 4) {pid}, pid < numReaders g.tma g.rows g.cols →
    .issued (ShardReaders.actor r pid) (acquire g.tma g.rows g.cols r pid) ∈ h) ∧
  (∀ r : Fin 4, let a := proxy g.tma g.rows g.cols r.val
    (∀ q : Fin 4, .issued a ⟨a,WorldBarrier.waitFor q,.noValue⟩ ∈ h) ∧
    .issued a ⟨a,WorldBarrier.waitAll,.noValue⟩ ∈ h) ∧
  ∀ r : Fin 4, .issued (Shard.sender r) (g.send r) ∈ h

theorem fired {m cs} (run : Run g.launch (g.launch.initial m) cs t) (done_ : Complete t) :
    g.Fired t.history := by
  have all {a} {j : Nat} {e : Event} (active : isActive g.tma g.rows g.cols a = Bool.true)
      (get : (script g.tma g.rows g.cols a)[j]? = some e) :
      .issued a ⟨a,e,.noValue⟩ ∈ t.history := by
    apply occurs run done_ active get
    refine ⟨0,Nat.zero_le _,.inl ?_⟩
    have start : g.launch.start a = g.suffix.start a := by
      rcases active_cases active with ⟨_,rfl⟩ | ⟨_,_,_,_,rfl⟩ | ⟨_,rfl⟩ <;> rfl
    simp [Launch.initial,start,suffix,WholeGrid.launch,active]
  refine ⟨fun r _ hp => all (isActive_reader _ _ _ r hp) (reader_acquire_at _ _ _ r hp),?_,
    fun r => all (isActive_sender _ _ _ r) (sender_script_head _ _ _ r)⟩
  intro r
  have h := isActive_proxy g.tma g.rows g.cols r
  constructor
  · intro q; apply all (j := q.val) h
    rw [script_proxy]
    fin_cases q <;> rfl
  · apply all (j := 5) h
    rw [script_proxy]; rfl

#axiomsClean fired
#print_trust_assumptions fired
end VeriTile.Bench.T06.HostShard.Shape
