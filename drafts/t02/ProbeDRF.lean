import bench.dist.tutorials.T02.Correct
import VeriTile.Dist.Judgment
/-! ADVISOR PROBE (not part of PR #910): all-schedule race freedom of the repaired T02 launch. -/
namespace VeriTile.Bench.T02.RouteB
open VeriTile.Dist VeriTile.Triton
open private reads writes no_read_write unique_writer issued_shape delivered_shape idle_no_access
  from bench.dist.tutorials.T02.Proofs.Race
open private jobAt_sound from bench.dist.tutorials.T02.Proofs.Schedule

private theorem owner_inj {j q : Job n} (h : j.owner = q.owner) : j = q := by
  have := congrArg (jobAt n) h
  simpa only [jobAt_owner, Option.some.injEq] using this

private theorem transfer_inj {j q : Job n} (h : transfer j.src j.dst width = transfer q.src q.dst width) : j = q := by
  have same := congrArg Transfer.completion h
  cases j; cases q
  simp_all [transfer, flag, Fin.ext_iff]

private def Awaits (f : Config (Option (Job n))) (width : Nat) (j : Job n) : Prop :=
  f.pc j.owner = some (.ready (some j)) ∨ f.pc j.owner = some (beforePut j width)

private structure HInv (width : Nat) (f : Config (Option (Job n))) : Prop where
  ready : ∀ a j, f.pc a = some (.ready (some j)) → j.owner = a
  waiting : ∀ a h t k, f.pc a = some (.waiting h t k) →
    ∃ j : Job n, j.owner = a ∧ h = j.emission width ∧ t = [] ∧ k = fun _ => none
  pend : ∀ o ∈ f.pending, ∃ j : Job n, o.owner = j.owner ∧ o.transfer = transfer j.src j.dst width
  nodup : (f.pending.map Outstanding.transfer).Nodup
  shape : ∀ obs ∈ f.history, (∃ a, obs = .segment a ∅ ∅) ∨
    (∃ j : Job n, obs = .issued j.owner (j.emission width)) ∨
    (∃ (j : Job n) (t : Nat), obs = Occurrence.delivered j.owner (transfer j.src j.dst width) t)
  fresh : ∀ j : Job n, Awaits f width j →
    transfer j.src j.dst width ∉ f.pending.map Outstanding.transfer ∧
    ∀ a t, Occurrence.delivered a (transfer j.src j.dst width) t ∉ f.history
  undelivered : ∀ o ∈ f.pending, ∀ a t, Occurrence.delivered a o.transfer t ∉ f.history
  once : ∀ (i i' : Nat) (a a' : Agent) (tr : Transfer) (t t' : Nat), f.history[i]? = some (Occurrence.delivered a tr t) →
    f.history[i']? = some (Occurrence.delivered a' tr t') → i = i'

private theorem initial_hinv (s : DistState) (w : CellWrites) :
    HInv width ((launch n width w).initial s) := by
  refine ⟨?_, ?_, by simp [Launch.initial], by simp [Launch.initial], by simp [Launch.initial],
    fun _ _ => ⟨by simp [Launch.initial], by simp [Launch.initial]⟩, by simp [Launch.initial],
    by simp [Launch.initial]⟩
  · intro a j hp
    simp only [Launch.initial, launch, Option.map_map] at hp
    cases h : jobAt n a with
    | none => simp [h] at hp
    | some q =>
      simp [h] at hp
      subst hp
      exact jobAt_sound h
  · intro a h t k hp
    simp only [Launch.initial, launch, Option.map_map] at hp
    cases h' : jobAt n a <;> simp [h'] at hp

private theorem getElem?_snoc {l : List α} {x y : α} {i : Nat} (h : (l ++ [x])[i]? = some y) :
    l[i]? = some y ∨ (i = l.length ∧ y = x) := by
  by_cases lt : i < l.length
  · left; rwa [List.getElem?_append_left lt] at h
  · right
    rw [List.getElem?_append_right (Nat.le_of_not_gt lt)] at h
    have : i - l.length = 0 := by
      by_contra ne
      have : (i - l.length) = (i - l.length - 1) + 1 := by omega
      rw [this] at h; simp at h
    rw [this] at h
    simp at h
    exact ⟨by omega, h.symm⟩

private theorem once_snoc {h : History} {x : Occurrence}
    (old : ∀ (i i' : Nat) (a a' : Agent) (tr : Transfer) (t t' : Nat), h[i]? = some (Occurrence.delivered a tr t) → h[i']? = some (Occurrence.delivered a' tr t') → i = i')
    (new : ∀ a tr t, x = Occurrence.delivered a tr t → ∀ a' t', Occurrence.delivered a' tr t' ∉ h) :
    ∀ (i i' : Nat) (a a' : Agent) (tr : Transfer) (t t' : Nat), (h ++ [x])[i]? = some (Occurrence.delivered a tr t) →
      (h ++ [x])[i']? = some (Occurrence.delivered a' tr t') → i = i' := by
  intro i i' a a' tr t t' hi hi'
  rcases getElem?_snoc hi with oi | ⟨rfl, ei⟩ <;> rcases getElem?_snoc hi' with oi' | ⟨rfl, ei'⟩
  · exact old _ _ _ _ _ _ _ oi oi'
  · exact (new _ _ _ ei'.symm _ _ (List.mem_of_getElem? oi)).elim
  · exact (new _ _ _ ei.symm _ _ (List.mem_of_getElem? oi')).elim
  · rfl

private theorem step_hinv (w : CellWrites) {f g : Config (Option (Job n))} {c : Choice}
    (inv : HInv width f) (st : step (launch n width w) f c g) : HInv width g := by
  cases st with
  | @segment a pc seg mem atPC code _ _ success =>
    subst seg
    have hist : ∀ obs ∈ f.history ++ [Occurrence.segment a ∅ ∅], ∀ a' tr t, obs = Occurrence.delivered a' tr t →
        obs ∈ f.history := by
      intro obs mem a' tr t e
      rcases List.mem_append.mp mem with h | h
      · exact h
      · simp at h; subst h; cases e
    refine ⟨?_, ?_, inv.pend, inv.nodup, ?_, ?_, ?_, ?_⟩
    · intro b j hb
      by_cases eq : b = a
      · subst b; cases pc <;> simp [launch, Next.cursor] at hb
      · exact inv.ready b j (by simpa [Function.update_of_ne eq] using hb)
    · intro b h t k hb
      by_cases eq : b = a
      · subst b
        cases pc with
        | none => simp [launch, Next.cursor] at hb
        | some j =>
          simp only [launch, Next.cursor, Function.update_self, Option.some.injEq, Cursor.waiting.injEq] at hb
          obtain ⟨rfl, rfl, rfl⟩ := hb
          exact ⟨j, inv.ready _ _ atPC, rfl, rfl, rfl⟩
      · exact inv.waiting b h t k (by simpa [Function.update_of_ne eq] using hb)
    · intro obs mem
      rcases List.mem_append.mp mem with h | h
      · exact inv.shape obs h
      · simp at h; subst h; exact Or.inl ⟨a, rfl⟩
    · intro j aw
      have before : Awaits f width j := by
        by_cases eq : j.owner = a
        · left
          cases pc with
          | none =>
            exfalso
            rcases aw with h | h <;> (rw [eq] at h; simp [launch, Next.cursor, beforePut] at h)
          | some q =>
            have := inv.ready _ _ atPC
            have : q = j := owner_inj (this.trans eq.symm)
            subst this; rw [eq]; exact atPC
        · rcases aw with h | h
          · exact Or.inl (by simpa [Function.update_of_ne eq] using h)
          · exact Or.inr (by simpa [Function.update_of_ne eq] using h)
      obtain ⟨np, nd⟩ := inv.fresh j before
      exact ⟨np, fun a' t mem => nd a' t (hist _ mem _ _ _ rfl)⟩
    · intro o ho a' t mem
      exact inv.undelivered o ho a' t (hist _ mem _ _ _ rfl)
    · exact once_snoc inv.once (fun a' tr t e => by cases e)
  | @fire a h t k final vs hp _ group =>
    obtain ⟨j, rfl, rfl, rfl, rfl⟩ := inv.waiting _ _ _ _ hp
    cases group with
    | cons _ _ _ fire tail =>
      cases fire
      cases tail
      have aw : Awaits f width j := Or.inr hp
      obtain ⟨np, nd⟩ := inv.fresh j aw
      have hist : ∀ obs ∈ f.history ++ [Occurrence.issued j.owner (j.emission width)], ∀ a' tr t,
          obs = Occurrence.delivered a' tr t → obs ∈ f.history := by
        intro obs mem a' tr t e
        rcases List.mem_append.mp mem with h | h
        · exact h
        · simp at h; subst h; cases e
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · intro b q hb
        by_cases eq : b = j.owner
        · subst b; simp at hb
        · exact inv.ready b q (by simpa [Function.update_of_ne eq] using hb)
      · intro b h t k hb
        by_cases eq : b = j.owner
        · subst b; simp at hb
        · exact inv.waiting b h t k (by simpa [Function.update_of_ne eq] using hb)
      · intro o ho
        rcases List.mem_cons.mp ho with rfl | h
        · exact ⟨j, rfl, rfl⟩
        · exact inv.pend o h
      · simpa [Job.emission] using And.intro (by simpa using np) inv.nodup
      · intro obs mem
        rcases List.mem_append.mp mem with h | h
        · exact inv.shape obs h
        · simp at h; subst h; exact Or.inr (Or.inl ⟨j, rfl⟩)
      · intro q awq
        have ne : q.owner ≠ j.owner := by
          intro eq
          rcases awq with h | h <;> (rw [eq] at h; simp [beforePut] at h)
        have before : Awaits f width q := by
          rcases awq with h | h
          · exact Or.inl (by simpa [Function.update_of_ne ne] using h)
          · exact Or.inr (by simpa [Function.update_of_ne ne] using h)
        obtain ⟨npq, ndq⟩ := inv.fresh q before
        refine ⟨?_, fun a' t mem => ndq a' t (hist _ mem _ _ _ rfl)⟩
        intro mem
        simp only [List.map_cons, List.mem_cons] at mem
        rcases mem with e | e
        · exact ne (congrArg Job.owner (transfer_inj (by simpa [Job.emission] using e)))
        · exact npq e
      · intro o ho a' t mem
        have old := hist _ mem _ _ _ rfl
        rcases List.mem_cons.mp ho with rfl | h
        · exact nd a' t (by simpa [Job.emission] using old)
        · exact inv.undelivered o h a' t old
      · exact once_snoc inv.once (fun a' tr t e => by cases e)
  | @deliver pre post o b old queue bound _ _ _ _ _ =>
    have member : o ∈ f.pending := by rw [queue]; simp
    obtain ⟨j, own, tr⟩ := inv.pend o member
    have nd := inv.nodup
    rw [queue] at nd
    simp only [List.map_append, List.map_cons] at nd
    have sub : ∀ u ∈ pre ++ post, u ∈ f.pending := by
      intro u hu; rw [queue]
      rcases List.mem_append.mp hu with h | h
      · exact List.mem_append_left _ h
      · exact List.mem_append_right _ (List.mem_cons_of_mem _ h)
    have other : ∀ u ∈ pre ++ post, u.transfer ≠ o.transfer := by
      intro u hu eq
      have parts := List.nodup_append.mp nd
      rcases List.mem_append.mp hu with h | h
      · exact parts.2.2 _ (List.mem_map_of_mem h) _ (List.mem_cons_self ..) eq
      · exact (List.nodup_cons.mp parts.2.1).1 (eq ▸ List.mem_map_of_mem h)
    refine ⟨inv.ready, inv.waiting, fun u hu => inv.pend u (sub u hu), ?_, ?_, ?_, ?_, ?_⟩
    · have parts := List.nodup_append.mp nd
      simp only [List.map_append]
      exact List.nodup_append.mpr ⟨parts.1, (List.nodup_cons.mp parts.2.1).2,
        fun x hx y hy => parts.2.2 x hx y (List.mem_cons_of_mem _ hy)⟩
    · intro obs mem
      rcases List.mem_append.mp mem with h | h
      · exact inv.shape obs h
      · simp at h; subst h; exact Or.inr (Or.inr ⟨j, o.start, by rw [own, tr]⟩)
    · intro q awq
      obtain ⟨npq, ndq⟩ := inv.fresh q awq
      refine ⟨fun mem => npq ?_, ?_⟩
      · obtain ⟨u, hu, e⟩ := List.mem_map.mp mem
        exact List.mem_map.mpr ⟨u, sub u hu, e⟩
      · intro a' t mem
        rcases List.mem_append.mp mem with h | h
        · exact ndq a' t h
        · simp at h
          exact npq (List.mem_map.mpr ⟨o, member, h.2.1.symm⟩)
    · intro u hu a' t mem
      rcases List.mem_append.mp mem with h | h
      · exact inv.undelivered u (sub u hu) a' t h
      · simp at h
        exact other u hu h.2.1
    · exact once_snoc inv.once (fun a' tr' t e => by
        cases e; exact fun a'' t'' => inv.undelivered o member a'' t'')

private theorem run_hinv (w : CellWrites) {f g : Config (Option (Job n))} {cs : Schedule}
    (inv : HInv width f) (steps : Run (launch n width w) f cs g) : HInv width g := by
  induction steps with
  | nil => exact inv
  | cons step _ ih => exact ih (step_hinv w inv step)

/-- ADVISOR PROBE: every run (including unfinished prefixes) of the repaired launch is race free. -/
theorem launch_drf (w : CellWrites) (s : DistState) (n width : Nat) : DRF (launch n width w) s := by
  intro cs f run
  have inv := run_hinv w (initial_hinv s w) run
  rintro ⟨i, i', x, y, p, k, k', m, m', lt, hx, hy, ax, ay, wr, _, _⟩
  rcases inv.shape x (List.mem_of_getElem? hx) with ⟨a, rfl⟩ | ⟨j, rfl⟩ | ⟨j, t, rfl⟩
  · exact idle_no_access _ ax
  · obtain ⟨rfl, rx⟩ := issued_shape j ax
    rcases inv.shape y (List.mem_of_getElem? hy) with ⟨a, rfl⟩ | ⟨q, rfl⟩ | ⟨q, t, rfl⟩
    · exact idle_no_access _ ay
    · obtain ⟨rfl, _⟩ := issued_shape q ay
      cases wr <;> contradiction
    · exact no_read_write j q ⟨rx, (delivered_shape q _ ay).2⟩
  · obtain ⟨rfl, wx⟩ := delivered_shape j _ ax
    rcases inv.shape y (List.mem_of_getElem? hy) with ⟨a, rfl⟩ | ⟨q, rfl⟩ | ⟨q, t', rfl⟩
    · exact idle_no_access _ ay
    · exact no_read_write q j ⟨(issued_shape q ay).2, wx⟩
    · have same := unique_writer wx (delivered_shape q _ ay).2
      subst same
      have := inv.once _ _ _ _ _ _ _ hx hy
      omega

theorem source_drf (w : CellWrites) (s : DistState) (n width : Nat) : DRF (sourceLaunch n width w) s := by
  rw [sourceLaunch_eq]; exact launch_drf w s n width

#print axioms launch_drf
#print axioms source_drf
end VeriTile.Bench.T02.RouteB
