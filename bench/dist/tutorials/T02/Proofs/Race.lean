import bench.dist.tutorials.T02.Proofs.Schedule
import VeriTile.Dist.Judgment
import Mathlib.Tactic.IntervalCases

namespace VeriTile.Bench.T02.RouteB
open VeriTile.Dist VeriTile.Triton

private def reads (j : Job n) (width : Nat) (p : Addr) : Prop := p ∈ chunk j.src j.src width
private def writes (j : Job n) (width : Nat) (p : Addr) : Prop :=
  p ∈ chunk j.dst j.src width ∨ p = flag j.dst j.src

private theorem no_payload_flag (d s r t : Nat) :
    flag r t ∉ chunk d s width := by simp [chunk,payload,flag]

private theorem chunk_key {d s d' s' : Nat} (h : p ∈ chunk d s width) (h' : p ∈ chunk d' s' width) :
    d = d' ∧ s = s' := by
  obtain ⟨i, hi, rfl⟩ := List.mem_map.mp h
  by_contra! ne
  have apart : d' ≠ d ∨ s' ≠ s := by tauto
  exact chunk_separate (⟨i,List.mem_range.mp hi⟩ : Fin width) d s apart h'

private theorem no_read_write (j k : Job n) : ¬ (reads j width p ∧ writes k width p) := by
  rintro ⟨read, written | rfl⟩
  · have eq := chunk_key read written
    exact k.remote (Fin.ext (eq.2.symm.trans eq.1))
  · exact no_payload_flag _ _ _ _ read

private theorem unique_writer {j k : Job n} (a : writes j width p) (b : writes k width p) : j = k := by
  rcases a with data | rfl <;> rcases b with data' | flag'
  · have eq := chunk_key data data'
    cases j; cases k
    simp_all [Fin.ext_iff]
  · subst p; exact False.elim (no_payload_flag _ _ _ _ data)
  · exact False.elim (no_payload_flag _ _ _ _ data')
  · cases j; cases k; simp_all [flag, Fin.ext_iff]

private theorem issued_shape (j : Job n) (h : (Occurrence.issued j.owner (j.emission width)).access p k m) :
    k = .load ∧ reads j width p := by
  change (_,p,_) ∈ (Event.initiate (transfer j.src j.dst width)).accesses at h
  simp [Event.accesses,transfer] at h
  exact ⟨h.2.1.symm,h.1⟩

private theorem delivered_shape (j : Job n) (ticket : Nat)
    (h : (Occurrence.delivered j.owner (transfer j.src j.dst width) ticket).access p k m) :
    k = .store ∧ writes j width p := by
  change (_,p,_) ∈ (Event.complete (transfer j.src j.dst width)).accesses at h
  simp [Event.accesses,transfer,Bump.accesses] at h
  rcases h with ⟨data,kind,_⟩ | ⟨kind,addr,_⟩
  · exact ⟨kind.symm, Or.inl data⟩
  · exact ⟨kind, Or.inr addr⟩

private theorem idle_no_access (a : Agent) : ¬ (Occurrence.segment a ∅ ∅).access p k m := by
  cases k <;> cases m <;> simp [Occurrence.access]

private theorem classified (j : Job n) (h : obs ∈ jobHistory j width ticket) (access : obs.access p k m) :
    (k = .load ∧ reads j width p) ∨ (k = .store ∧ writes j width p) := by
  simp only [jobHistory,List.mem_cons,List.not_mem_nil,or_false] at h
  rcases h with rfl | rfl | rfl | rfl
  · exact (idle_no_access _ access).elim
  · exact Or.inl (issued_shape j access)
  · exact Or.inr (delivered_shape j _ access)
  · exact (idle_no_access _ access).elim

private def NoConflict (h : History) : Prop :=
  ∀ {i j : Nat} {x y : Occurrence} {p : Addr} {k k' : AccessKind} {m m' : Mode}, i < j → h[i]? = some x → h[j]? = some y →
    x.access p k m → y.access p k' m' → (k.writes = Bool.true ∨ k'.writes = Bool.true) → False

private theorem cross_jobs (apart : j ≠ q) (hx : x ∈ jobHistory j width time)
    (hy : y ∈ jobHistory q width time') (ax : x.access p k m) (ay : y.access p k' m')
    (write : k.writes = Bool.true ∨ k'.writes = Bool.true) : False := by
  rcases classified j hx ax with ⟨rfl,rx⟩ | ⟨rfl,wx⟩ <;>
    rcases classified q hy ay with ⟨rfl,ry⟩ | ⟨rfl,wy⟩
  · cases write <;> contradiction
  · exact no_read_write j q ⟨rx,wy⟩
  · exact no_read_write q j ⟨ry,wx⟩
  · exact apart (unique_writer wx wy)

private theorem within_job (j : Job n) : NoConflict (jobHistory j width time) := by
  intro i q x y p k k' m m' lt hx hy ax ay write
  have top := (List.getElem?_eq_some_iff.mp hy).choose
  change q < 4 at top
  have hi := lt_trans lt top
  interval_cases q <;> interval_cases i <;> try omega
  all_goals
    simp only [jobHistory, List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq] at hx hy
    subst x; subst y
  all_goals first
    | exact idle_no_access _ ax
    | exact idle_no_access _ ay
    | exact no_read_write j j ⟨(issued_shape j ax).2, (delivered_shape j _ ay).2⟩

private theorem member_log (h : obs ∈ jobLog width start jobs) :
    ∃ j ∈ jobs, ∃ ticket, obs ∈ jobHistory j width ticket := by
  induction jobs generalizing start with
  | nil => simp [jobLog] at h
  | cons j js ih =>
    rcases List.mem_append.mp h with first | rest
    · exact ⟨j, List.mem_cons_self .., _, first⟩
    · obtain ⟨k,hk,t,found⟩ := ih rest
      exact ⟨k,List.mem_cons_of_mem _ hk,t,found⟩

private theorem safe_log (jobs : List (Job n)) (nd : jobs.Nodup) : NoConflict (jobLog width start jobs) := by
  induction jobs generalizing start with
  | nil => simp [jobLog, NoConflict]
  | cons j js ih =>
    intro i q x y p k k' m m' lt hx hy ax ay write
    change (jobHistory j width (start+1) ++ _)[i]? = some x at hx
    change (jobHistory j width (start+1) ++ _)[q]? = some y at hy
    by_cases earlier : q < (jobHistory j width (start+1)).length
    · rw [List.getElem?_append_left earlier] at hy
      rw [List.getElem?_append_left (lt_trans lt earlier)] at hx
      exact within_job j lt hx hy ax ay write
    · rw [List.getElem?_append_right (Nat.le_of_not_gt earlier)] at hy
      by_cases first : i < (jobHistory j width (start+1)).length
      · rw [List.getElem?_append_left first] at hx
        obtain ⟨k,hk,t,bag⟩ := member_log (List.mem_of_getElem? hy)
        exact cross_jobs (j := j) (q := k) (fun e => (List.nodup_cons.mp nd).1 (e.symm ▸ hk)) (List.mem_of_getElem? hx) bag ax ay write
      · rw [List.getElem?_append_right (Nat.le_of_not_gt first)] at hx
        exact ih (List.nodup_cons.mp nd).2 (by omega) hx hy ax ay write

theorem canonical_no_race (l : Launch P) (jobs : List (Job n)) (nd : jobs.Nodup) :
    ¬ DataRace l (jobLog width start jobs) := by
  rintro ⟨_,_,_,_,_,_,_,_,_,lt,hx,hy,ax,ay,w,_⟩
  exact safe_log jobs nd lt hx hy ax ay w

#axiomsClean canonical_no_race
end VeriTile.Bench.T02.RouteB
