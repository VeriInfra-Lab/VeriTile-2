import bench.dist.tutorials.T02.Proofs.AllSchedules
import Mathlib.Data.Fintype.Prod

namespace VeriTile.Bench.T02.RouteB
open VeriTile.Dist VeriTile.Triton

def balanced (m : Machine) : Prop := ∀ t : Transfer,
    m.trace.countP (fun x => x.2 = .initiate t) = m.trace.countP (fun x => x.2 = .complete t)

private theorem available (h : balanced m) : ¬ InFlight m.trace p := by
  rintro ⟨t, count, _⟩
  change 0 < m.trace.countP _ - m.trace.countP _ at count
  rw [h t] at count
  omega

def jobHistory (j : Job n) (width ticket : Nat) : List Occurrence :=
  [.segment j.owner ∅ ∅, .issued j.owner (j.emission width),
   .delivered j.owner (transfer j.src j.dst width) ticket, .segment j.owner ∅ ∅]

private def opened (f : Config (Option (Job n))) (j : Job n) (width : Nat) : Config (Option (Job n)) :=
  { f with
    history := f.history ++ [.segment j.owner ∅ ∅]
    pc := Function.update f.pc j.owner (some (beforePut j width)) }

private def token (f : Config (Option (Job n))) (j : Job n) (width : Nat) : Outstanding :=
  ⟨j.owner, transfer j.src j.dst width, f.history.length+1, some ((chunk j.src j.src width).map f.mem.cell)⟩

private def issued (f : Config (Option (Job n))) (j : Job n) (width : Nat) : Config (Option (Job n)) :=
  { f with
    history := (opened f j width).history ++ [.issued j.owner (j.emission width)]
    pending := [token f j width]
    pc := Function.update (opened f j width).pc j.owner (some (.ready none)) }

private theorem start_job (w : CellWrites) (f : Config (Option (Job n))) (j : Job n)
    (cursor : f.pc j.owner = some (.ready (some j))) (empty : f.pending = [])
    (bal : balanced f.toMachine) :
    Run (launch n width w) f [.agent j.owner,.agent j.owner] (issued f j width) := by
  apply Run.cons (t := opened f j width)
  · have st := @step.segment _ (launch n width w) f j.owner (some j) (idle j.owner) f.mem
      cursor rfl rfl (by simp [launch,idle]) rfl
    simpa [opened, launch, idle, Next.cursor, beforePut] using st
  apply Run.cons _ (.nil _)
  apply step.fire (a := j.owner) (h := j.emission width) (t := []) (k := fun _ => none)
    (final := (issued f j width).toMachine) (values := [none]) (by simp [opened,beforePut])
  · intro x h; simp at h; subst x; rfl
  apply FireGroup.cons
  · intro k p m h
    simp [Job.emission, Event.accesses, transfer, chunk] at h
    obtain ⟨i,_,_,rfl,_⟩ := h
    exact ⟨trivial, Or.inl rfl⟩
  · intro k p m _
    apply available (m := (opened f j width).toMachine)
    intro t
    simpa [Machine.trace, opened, Occurrence.event?] using bal t
  · rintro (⟨o,h,_⟩ | ⟨⟨_, _, ev⟩, _⟩)
    simp [opened,empty] at h
    all_goals first | (cases ev; done) | (simp_all; done)
  · exact Fire.initiate _ _ (by simp [transfer,chunk])
  · simpa [opened, issued, token, Job.emission, transfer, empty, List.append_assoc]
      using (FireGroup.nil (l := launch n width w) (program := j.owner) (issued f j width).toMachine)

private theorem finish_job (w : CellWrites) (f : Config (Option (Job n))) (j : Job n) :
    ∃ endState, Run (launch n width w) (issued f j width)
      [.delivery (f.history.length+1), .agent j.owner] endState ∧
      endState.pending = [] ∧ endState.pc = Function.update f.pc j.owner none ∧
      endState.history = f.history ++ jobHistory j width (f.history.length+1) := by
  let state := issued f j width
  let t := token f j width
  have deliver := @step.deliver _ (launch n width w) state [] [] t
    ⟨.word (flag j.dst j.src),.set,1,.shmem .release⟩ 0 (by rfl) (by rfl)
    (by intro eq; cases eq) (by simp) (by
      intro p eq; cases eq
      simp [t,token,transfer,chunk,flag,payload])
    (by
      intro k p m h
      simp [t,token,transfer,Event.accesses,Bump.accesses,chunk] at h
      rcases h with ⟨_,_,_,rfl,_⟩ | ⟨_,rfl,_⟩ <;> exact ⟨trivial,Or.inr rfl⟩)
    (by simp)
  refine ⟨_, .cons deliver (.cons (.segment (a := j.owner) (pc := none) (by simp [state,issued])
      rfl rfl (by simp [launch,idle]) rfl) (.nil _)), rfl, ?_, ?_⟩
  · simp [state, issued, opened, launch, Next.cursor]
  · simp [state, opened, issued, jobHistory, token, t, List.append_assoc, launch, idle]

private theorem runs_append {l : Launch P} (one : Run l f cs g) (two : Run l g ds h) :
    Run l f (cs ++ ds) h := by
  induction one with
  | nil => exact two
  | cons step _ ih => exact .cons step (ih two)

theorem run_job (w : CellWrites) (f : Config (Option (Job n))) (j : Job n)
    (cursor : f.pc j.owner = some (.ready (some j))) (empty : f.pending = [])
    (bal : balanced f.toMachine) :
    ∃ cs endState, Run (launch n width w) f cs endState ∧ endState.pending = [] ∧
      endState.pc = Function.update f.pc j.owner none ∧
      endState.history = f.history ++ jobHistory j width (f.history.length+1) := by
  obtain ⟨endState, second, h⟩ := finish_job (width := width) w f j
  exact ⟨_,endState,runs_append (start_job w f j cursor empty bal) second,h⟩

theorem jobAt_sound {a : Agent} {j : Job n} (h : jobAt n a = some j) : j.owner = a := by
  cases a with
  | cta c =>
    obtain ⟨r, list⟩ := c
    cases list with
    | nil => simp [jobAt] at h
    | cons p rest =>
      cases rest with
      | cons => simp [jobAt] at h
      | nil =>
        by_cases hr : r < n
        case neg => simp [jobAt,hr] at h
        by_cases hp : p < n-1
        case neg => simp [jobAt,hr,hp] at h
        simp only [jobAt, dif_pos hr, dif_pos hp, Option.some.injEq] at h
        subst j
        let src : Fin n := ⟨r,hr⟩
        let dst : Fin n := ⟨(r+p+1)%n, Nat.mod_lt _ (by omega)⟩
        have ne : src ≠ dst := fun e => active_excludes_self src p hp (congrArg Fin.val e.symm)
        obtain ⟨valid, same⟩ := routes_to_each_peer src dst ne
        have pid := active_peer_unique src valid hp same
        simp only [Job.owner]
        exact congrArg (fun t => Agent.cta ⟨r,[t]⟩) pid
  | _ => simp [jobAt] at h

noncomputable instance : Fintype (Job n) :=
  Fintype.ofEquiv {p : Fin n × Fin n // p.1 ≠ p.2}
    ⟨fun p => ⟨p.1.1,p.1.2,p.2⟩, fun j => ⟨(j.src,j.dst),j.remote⟩, fun _ => rfl, fun _ => rfl⟩

def jobLog (width pos : Nat) : List (Job n) → List Occurrence
  | [] => []
  | j :: tail => jobHistory j width (pos+1) ++ jobLog width (pos+4) tail

private theorem remainsBalanced {s t : Machine} (b : balanced s) (j : Job n)
    (history : t.history = s.history ++ jobHistory j width ticket) : balanced t := by
  intro tr
  have prior := b tr
  simp only [Machine.trace] at prior ⊢
  simp only [history, List.filterMap_append, List.countP_append, prior]
  by_cases eq : transfer j.src j.dst width = tr <;>
    simp [jobHistory, Occurrence.event?, Job.emission, eq]

private theorem run_jobs (w : CellWrites) (jobs : List (Job n)) (f : Config (Option (Job n)))
    (distinct : jobs.Nodup) (ready : ∀ j ∈ jobs, f.pc j.owner = some (.ready (some j)))
    (empty : f.pending = []) (bal : balanced f.toMachine) :
    ∃ cs g, Run (launch n width w) f cs g ∧ g.pending = [] ∧
      (∀ a, g.pc a = if ∃ j ∈ jobs, j.owner = a then none else f.pc a) ∧
      g.history = f.history ++ jobLog width f.history.length jobs := by
  classical
  induction jobs generalizing f with
  | nil =>
    exact ⟨[], f, .nil _, empty, by simp, by simp [jobLog]⟩
  | cons j js ih =>
    obtain ⟨first, mid, steps, cleared, cursor, history⟩ := run_job (width := width) w f j
      (ready j (List.mem_cons_self ..)) empty bal
    have rest : ∀ t ∈ js, mid.pc t.owner = some (.ready (some t)) := by
      intro t ht
      have neq : t.owner ≠ j.owner := by
        intro same
        have eq := congrArg (jobAt n) same
        have e : t = j := by simpa only [jobAt_owner, Option.some.injEq] using eq
        exact (List.nodup_cons.mp distinct).1 (e ▸ ht)
      rw [cursor, Function.update_of_ne neq]
      exact ready t (List.mem_cons_of_mem _ ht)
    obtain ⟨later, g, steps', empty', final, trace⟩ := ih mid (List.nodup_cons.mp distinct).2
      rest cleared (remainsBalanced bal j history)
    refine ⟨_,g,runs_append steps steps',empty', ?_, ?_⟩
    · intro a
      rw [final, cursor]
      by_cases inTail : ∃ q ∈ js, q.owner = a
      · obtain ⟨q,hq,ha⟩ := inTail
        have included : ∃ q ∈ j::js, q.owner=a := ⟨q,List.mem_cons_of_mem _ hq,ha⟩
        rw [if_pos included, if_pos (show ∃ q ∈ js, q.owner=a from ⟨q,hq,ha⟩)]
      · by_cases same : j.owner = a
        · subst a; simp [inTail]
        · have missing : ¬ ∃ q ∈ j::js, q.owner=a := by simpa [same] using inTail
          rw [if_neg inTail,if_neg missing,Function.update_of_ne (Ne.symm same)]
    · rw [trace, history]
      simp [jobLog, jobHistory, List.append_assoc]

/-- A concrete schedule exists for every rank count and chunk size, including
a single rank whose repaired dispatch has no active remote CTA. -/
theorem completed_run (w : CellWrites) (s : DistState) (n width : Nat) :
    ∃ cs f, Run (launch n width w) ((launch n width w).initial s) cs f ∧
      Complete f ∧ f.history = jobLog width 0 (Finset.univ : Finset (Job n)).toList := by
  classical
  obtain ⟨cs,f,run,empty,pcs,log⟩ := run_jobs (width := width) w
    (Finset.univ : Finset (Job n)).toList ((launch n width w).initial s) (Finset.nodup_toList _)
    (by intro j _; simp [Launch.initial,launch,jobAt_owner]) rfl (by intro t; rfl)
  refine ⟨cs,f,run,⟨?_, by simp [empty]⟩, by simpa [Launch.initial] using log⟩
  intro a; rw [pcs]
  cases h : jobAt n a with
  | none => simp [Launch.initial, launch,h]
  | some j =>
    have hit : ∃ j ∈ (Finset.univ : Finset (Job n)).toList, j.owner = a :=
      ⟨j, by simp, jobAt_sound h⟩
    rw [if_pos hit]

#axiomsClean run_job
#axiomsClean jobAt_sound
#axiomsClean completed_run

/-- Remove the requirement that the receiving host observe after communication
has completed. The sending CTA can return while the peer still contains its
old FP16 value. A signed load at that point is unavailable (InFlight).
The source has a final host-stream barrier, not an in-kernel signal wait. -/
theorem without_completion_before_read (w : CellWrites) (s : DistState) (j : Job n)
    (i : Fin width)
    (diff : s.cell (payload j.dst (j.src.val*width+i)) ≠ s.cell (payload j.src (j.src.val*width+i))) :
    ∃ cs mid, Run (launch n width w) ((launch n width w).initial s) cs mid ∧
      mid.pc j.owner = none ∧ ¬ Complete mid ∧
      mid.mem.cell (payload j.dst (j.src.val*width+i)) ≠ s.cell (payload j.src (j.src.val*width+i)) ∧
      ∀ reader final values, ¬ FireGroup (launch n width w) reader mid.toMachine
        [⟨reader,.access .load (payload j.dst (j.src.val*width+i)) .plain,.noValue⟩] final values := by
  let f := (launch n width w).initial s
  have first := start_job (width := width) w f j
    (by simp [f, Launch.initial,launch,jobAt_owner]) rfl (by intro t; rfl)
  have last := @step.segment _ (launch n width w) (issued f j width) j.owner none
    (idle j.owner) (issued f j width).mem (by simp [issued]) rfl rfl (by simp [idle]) rfl
  refine ⟨_,_,runs_append first (.cons last (.nil _)), ?_, ?_, diff, ?_⟩
  · simp [launch, Next.cursor]
  · intro complete
    have impossible := complete.2 (token f j width) (List.mem_cons_self ..)
    cases impossible
  · intro reader final values fires
    cases fires with
    | cons _ free _ _ _ =>
      apply free .load (payload j.dst (j.src.val*width+i)) .plain (by simp [Event.accesses])
      refine ⟨transfer j.src j.dst width, ?_, List.mem_map_of_mem (List.mem_range.mpr i.isLt)⟩
      simp [Machine.trace, issued, opened, f, Launch.initial, Occurrence.event?, Job.emission,
        Transfer.pending, idle]

#axiomsClean without_completion_before_read

end VeriTile.Bench.T02.RouteB
