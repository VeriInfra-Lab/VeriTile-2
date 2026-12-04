import bench.dist.tutorials.T02.Proofs.Launch

namespace VeriTile.Bench.T02.RouteB
open VeriTile.Dist VeriTile.Triton

private def Good (initial current : DistState) (j : Job n) (width : Nat) : Prop :=
  ∀ i : Fin width, current.cell (payload j.dst (j.src.val*width+i)) =
    initial.cell (payload j.src (j.src.val*width+i))

private def Carries (initial : DistState) (width : Nat) (j : Job n) (o : Outstanding) : Prop :=
  o.transfer = transfer j.src j.dst width ∧
  o.values = some ((chunk j.src j.src width).map initial.cell)

private def Awaiting (f : Config (Option (Job n))) (width : Nat) (j : Job n) : Prop :=
  f.pc j.owner = some (.ready (some j)) ∨ f.pc j.owner = some (beforePut j width)

private structure Invariant (initial : DistState) (width : Nat) (f : Config (Option (Job n))) : Prop where
  own : ∀ (src : Fin n) (i : Fin width), f.mem.cell (payload src (src.val*width+i)) =
    initial.cell (payload src (src.val*width+i))
  waiting : ∀ a h t k, f.pc a = some (.waiting h t k) →
    ∃ j : Job n, h = j.emission width ∧ t = [] ∧ k = fun _ => none
  pending : ∀ o ∈ f.pending, ∃ j : Job n, Carries initial width j o
  progress : ∀ j : Job n, Good initial f.mem j width ∨
    (∃ o ∈ f.pending, Carries initial width j o) ∨ Awaiting f width j

private theorem initial_inv (initial : DistState) (w : CellWrites) :
    Invariant initial width ((launch n width w).initial initial) := by
  refine ⟨fun _ _ => rfl, ?_, by simp [Launch.initial], ?_⟩
  · intro a h t k hp
    simp [Launch.initial] at hp
  · intro j
    exact Or.inr (Or.inr (Or.inl (by simp [Launch.initial, launch, jobAt_owner])))

private theorem prepare_inv {initial : DistState} {f : Config (Option (Job n))}
    (inv : Invariant initial width f) (a : Agent) (pc : Option (Job n)) (atPC : f.pc a = some (.ready pc)) :
    Invariant initial width { f with
      history := f.history ++ [.segment a ∅ ∅],
      pc := Function.update f.pc a (pc.bind (fun j => if j.owner = a then some (beforePut j width) else none)) } := by
  refine ⟨inv.own, ?_, inv.pending, ?_⟩
  · intro b h t k hb
    by_cases eq : b = a
    · subst b
      simp only [Function.update_self] at hb
      cases pc with
      | none => cases hb
      | some j =>
        by_cases owner : j.owner = a <;> simp [owner] at hb
        obtain ⟨rfl,rfl,rfl⟩ := hb
        exact ⟨j,rfl,rfl,rfl⟩
    · exact inv.waiting _ _ _ _ (by simpa [Function.update_of_ne eq] using hb)
  · intro j
    rcases inv.progress j with done | queued | (atStart | atWait)
    · exact Or.inl done
    · exact Or.inr (Or.inl queued)
    · right; right
      by_cases eq : j.owner = a
      · rw [← eq, atStart] at atPC
        cases atPC
        right; simp [eq]; rw [eq, Function.update_self]
      · left; simpa [Function.update_of_ne eq] using atStart
    · right; right; right
      by_cases eq : j.owner = a
      · rw [← eq, atWait] at atPC; cases atPC
      · simpa [Function.update_of_ne eq] using atWait

private def issued (f : Config (Option (Job n))) (a : Agent) (j : Job n) (width : Nat) :
    Config (Option (Job n)) :=
  { f with
    history := f.history ++ [.issued a (j.emission width)],
    pending := ⟨j.owner, transfer j.src j.dst width, f.history.length,
      some ((chunk j.src j.src width).map f.mem.cell)⟩ :: f.pending,
    pc := Function.update f.pc a (some (.ready none)) }

private theorem issue_inv {initial : DistState} {f : Config (Option (Job n))}
    (inv : Invariant initial width f) (a : Agent) (j : Job n) (atPC : f.pc a = some (beforePut j width)) :
    Invariant initial width (issued f a j width) := by
  have captured : (chunk j.src j.src width).map f.mem.cell = (chunk j.src j.src width).map initial.cell := by
    apply List.map_congr_left
    intro p hp
    obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hp
    exact inv.own j.src ⟨i,List.mem_range.mp hi⟩
  have fresh : Carries initial width j ⟨j.owner, transfer j.src j.dst width, f.history.length,
      some ((chunk j.src j.src width).map f.mem.cell)⟩ := ⟨rfl,congrArg some captured⟩
  refine ⟨inv.own, ?_, ?_, ?_⟩
  · intro b h t k hb
    by_cases eq : b = a
    · subst b; simp [issued] at hb
    · exact inv.waiting _ _ _ _ (by simpa [issued, Function.update_of_ne eq] using hb)
  · intro o ho
    rcases List.mem_cons.mp ho with rfl | h
    · exact ⟨j,fresh⟩
    · exact inv.pending o h
  · intro q
    rcases inv.progress q with done | ⟨o, ho, matched⟩ | (atStart | atWait)
    · exact Or.inl done
    · exact Or.inr (Or.inl ⟨o,List.mem_cons_of_mem _ ho,matched⟩)
    · by_cases eq : q.owner = a
      · rw [← eq, atStart] at atPC; cases atPC
      · exact Or.inr (Or.inr (Or.inl (by simpa [issued, Function.update_of_ne eq] using atStart)))
    · by_cases eq : q.owner = a
      · rw [← eq, atWait] at atPC
        have qj : q = j := by
          have actor : q.owner = j.owner := by
            injection atPC with c
            injection c with h
            exact congrArg Emission.actor h
          have := congrArg (jobAt n) actor
          simpa only [jobAt_owner, Option.some.injEq] using this
        subst q
        exact Or.inr (Or.inl ⟨_,List.mem_cons_self ..,fresh⟩)
      · exact Or.inr (Or.inr (Or.inr (by simpa [issued, Function.update_of_ne eq] using atWait)))

private def afterDelivery (w : CellWrites) (s : DistState) (j : Job n) (width : Nat) (initial : DistState) :=
  let data := (chunk j.src j.src width).map initial.cell
  let out := ((chunk j.dst j.src width).zip data).foldl (fun st x => w.put st x.1 x.2) s
  w.put out (flag j.dst j.src) (.of .nat 1)

private theorem correct_copy (w : CellWrites) (s initial : DistState) (j : Job n) :
    Good initial (afterDelivery w s j width initial) j width := by
  intro i
  unfold afterDelivery
  rw [w.read_other _ _ _ _ (by simp [payload, flag])]
  exact cells_after_copy w s initial j.src j.dst width i

private theorem correct_frame (w : CellWrites) (s initial : DistState) (j : Job n)
    (dst src : Fin n) (i : Fin width) (sep : j.dst.val ≠ dst.val ∨ j.src.val ≠ src.val) :
    (afterDelivery w s j width initial).cell (payload dst (src.val*width+i)) =
      s.cell (payload dst (src.val*width+i)) := by
  unfold afterDelivery
  rw [w.read_other _ _ _ _ (by simp [payload, flag])]
  exact copy_outside _ _ _ _ _ (chunk_separate i _ _ sep)

private theorem deliver_inv (w : CellWrites) {initial : DistState} {f : Config (Option (Job n))}
    (inv : Invariant initial width f) (pre post : List Outstanding) (o : Outstanding)
    (queued : f.pending = pre ++ o :: post) (j : Job n) (captured : Carries initial width j o) :
    Invariant initial width { f with
      mem := afterDelivery w f.mem j width initial
      pending := pre ++ post
      history := f.history ++ [.delivered o.owner o.transfer o.start] } := by
  constructor
  · intro r i
    have sep : j.dst.val ≠ r.val ∨ j.src.val ≠ r.val := by
      by_contra! eq
      exact j.remote (Fin.ext (eq.2.trans eq.1.symm))
    exact (correct_frame w _ _ j r r i sep).trans (inv.own r i)
  · exact inv.waiting
  · intro u hu
    apply inv.pending u
    rw [queued]
    rcases List.mem_append.mp hu with h | h
    · exact List.mem_append_left _ h
    · exact List.mem_append_right _ (List.mem_cons_of_mem _ h)
  · intro q
    by_cases eq : q = j
    · subst q; exact Or.inl (correct_copy w _ _ _)
    have sep : j.dst.val ≠ q.dst.val ∨ j.src.val ≠ q.src.val := by
      by_contra! h
      cases j; cases q
      simp_all [Fin.ext_iff]
    rcases inv.progress q with good | ⟨u, hu, info⟩ | before
    · exact Or.inl (fun i => (correct_frame w _ _ j _ _ i sep).trans (good i))
    · right; left
      rw [queued, List.mem_append, List.mem_cons] at hu
      rcases hu with prior | rfl | later
      · exact ⟨u,List.mem_append_left _ prior,info⟩
      · have same := congrArg Transfer.completion (captured.1.symm.trans info.1)
        exfalso
        rcases sep with diff | diff <;> simp_all [transfer, flag]
      · exact ⟨u,List.mem_append_right _ later,info⟩
    · exact Or.inr (Or.inr before)

private theorem step_inv (w : CellWrites) {initial : DistState} {f g : Config (Option (Job n))}
    {c : Choice} (inv : Invariant initial width f) (st : step (launch n width w) f c g) :
    Invariant initial width g := by
  cases st with
  | @segment a pc seg mem atPC code _ _ success =>
    subst seg
    change some f.mem = some mem at success
    cases success
    cases pc with
    | none => exact prepare_inv inv a none atPC
    | some j =>
      have next := prepare_inv inv a (some j) atPC
      by_cases owner : j.owner = a <;> simpa [launch, idle, Next.cursor, beforePut, owner] using next
  | @fire a h t k final vs hp _ group =>
    obtain ⟨j,rfl,rfl,rfl⟩ := inv.waiting _ _ _ _ hp
    cases group with
    | cons _ _ _ fire tail =>
      cases fire
      cases tail
      exact issue_inv inv a j hp
  | @deliver pre post o b old queue bound _ _ _ _ _ =>
    have member : o ∈ f.pending := by rw [queue]; simp
    obtain ⟨j,info⟩ := inv.pending o member
    rw [info.1] at bound
    cases bound
    have h := deliver_inv w inv pre post o queue j info
    convert h using 1
    congr 2
    change w.put ((o.transfer.dst.zip (o.values.getD (o.transfer.src.map f.mem.cell))).foldl
      (fun st x => w.put st x.1 x.2) f.mem) (flag j.dst j.src) (.of .nat 1) = _
    rw [info.2, info.1]
    rfl

private theorem run_inv (w : CellWrites) {initial : DistState} {f g : Config (Option (Job n))}
    {cs : Schedule} (inv : Invariant initial width f) (steps : Run (launch n width w) f cs g) :
    Invariant initial width g := by
  induction steps with
  | nil => exact inv
  | cons step _ ih => exact ih (step_inv w inv step)

/-- For every complete signed schedule of the repaired device-phase transfer
launch, each rank holds its S7 chunk in every output position. -/
theorem all_complete_schedules (w : CellWrites) {x : RankTensor n (Fin width × Unit)}
    {initial : DistState} (inputs : Inputs x initial) {cs : Schedule} {final}
    (run : Run (launch n width w) ((launch n width w).initial initial) cs final)
    (complete : Complete final) : Result x final.mem := by
  have inv := run_inv w (initial_inv initial w) run
  apply result_of_cells
  intro dst src i
  by_cases localRank : src = dst
  · subst dst
    exact (inv.own src i).trans (inputs src i)
  · let j : Job n := ⟨src,dst,localRank⟩
    rcases inv.progress j with good | ⟨o, ho, info⟩ | (start | waiting)
    · exact (good i).trans (inputs src i)
    · have empty := complete.2 o ho
      rw [info.1] at empty
      cases empty
    · rw [complete.1] at start; cases start
    · rw [complete.1] at waiting; cases waiting

#axiomsClean all_complete_schedules

end VeriTile.Bench.T02.RouteB
