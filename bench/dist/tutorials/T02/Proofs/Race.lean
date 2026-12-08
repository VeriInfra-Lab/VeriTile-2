import bench.dist.tutorials.T02.Proofs.Schedule
import VeriTile.Dist.Slice
import VeriTile.Dist.Judgment
import VeriTile.Dist.Roster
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

/-! Reachable histories contain each delivery at most once. Tracking all pending
transfers extends the disjoint-access argument to arbitrary scheduler prefixes. -/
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
      · subst b
        cases pc with
        | none => simp [launch, Next.cursor] at hb
        | some q => simp [launch, inv.ready _ _ atPC, Next.cursor] at hb
      · exact inv.ready b j (by simpa [Function.update_of_ne eq] using hb)
    · intro b h t k hb
      by_cases eq : b = a
      · subst b
        cases pc with
        | none => simp [launch, Next.cursor] at hb
        | some j =>
          simp [launch, inv.ready _ _ atPC, Next.cursor] at hb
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

#axiomsClean launch_drf

private theorem path_owner (inv : HInv width f) (hx : x ∈ f.history)
    (path : x.program? = some a) : x.owner = a := by
  rcases inv.shape x hx with ⟨q,rfl⟩ | ⟨j,rfl⟩ | ⟨j,t,rfl⟩
  · exact Option.some.inj path
  · exact Option.some.inj path
  · cases path

/-- The counter selects a job only for its physical CTA, even when a client
queries the program at an unreachable counter. Reachable program occurrences
therefore have a single actor along their entire source path. -/
theorem launch_sound (w : CellWrites) (n width : Nat) : SoundLaunch (launch n width w) := by
  constructor
  · intro a pc s t _ _; rfl
  · intro a pc
    constructor
    · intro s t h p _; cases h; rfl
    · intro s t h; cases h
      exact ⟨⟨s.view a, (s.setView_view a).symm⟩, fun _ _ _ => rfl⟩
    · intro s t _ localEq
      refine ⟨rfl,rfl,?_⟩
      intro u h; cases h
      exact ⟨t,rfl,fun _ hp => False.elim hp,localEq⟩
  · intro a c active ha
    cases eq : jobAt n a with
    | none => simp [launch,eq] at active
    | some j =>
      rw [← jobAt_sound eq] at ha
      cases ha; rfl
  · intro a pc s h t k emit
    cases pc with
    | none => cases emit
    | some j =>
      by_cases owner : j.owner = a
      · subst a
        simp [launch] at emit
        obtain ⟨rfl,rfl,rfl⟩ := emit
        exact ⟨Or.inl rfl, fun x hx => by cases List.mem_singleton.mp hx; rfl⟩
      · simp [launch,owner] at emit
  · intro s cs f run x hx y hy a px py
    have inv := run_hinv w (initial_hinv s w) run
    rw [path_owner inv hx px, path_owner inv hy py]
    left; cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]
  · intro s cs f run x hx y hy c g t ox oy a b px py
    have inv := run_hinv w (initial_hinv s w) run
    exact (path_owner inv hx px).symm.trans (ox.trans (oy.symm.trans (path_owner inv hy py)))
  · -- #818 B: the only emission is a put whose completion sets a word flag.
    refine Launch.BarrierFree.rosters fun x ⟨a, pc, σ, h, t, k, nx, hx⟩ => ?_
    rcases pc with _ | j
    · cases nx
    · by_cases owner : j.owner = a
      · simp only [launch, owner, if_true, Next.emitGroup.injEq] at nx
        obtain ⟨rfl, rfl, -⟩ := nx
        cases List.mem_singleton.mp hx
        refine And.intro ?_ (And.intro ?_ ?_)
        · intro b hb; simp [Job.emission, Event.bump?] at hb
        · intro _ _ _ _ hw; simp [Job.emission] at hw
        · intro tr b ht hb
          simp only [Job.emission, Event.initiate.injEq] at ht
          subst ht
          simp only [transfer, Option.some.injEq] at hb
          subst hb
          simp [Counter.IsBarrier]
      · simp [launch, owner] at nx

private theorem input_available {f : Config (Option (Job n))} (inv : HInv width f) (j : Job n) (rd : reads j width p) :
    ¬ InFlight f.trace p := by
  rintro ⟨tr,pend,dest⟩
  unfold Transfer.pending at pend
  have pos : 0 < f.trace.countP (fun x => x.2 = .initiate tr) := by omega
  obtain ⟨pair,member,issued⟩ := List.countP_pos_iff.mp pos
  obtain ⟨obs,hx,event⟩ := List.mem_filterMap.mp member
  have eventType : pair.2 = .initiate tr := by simpa using issued
  rcases inv.shape obs hx with ⟨a,rfl⟩ | ⟨q,rfl⟩ | ⟨q,t,rfl⟩
  · cases event
  · cases event; cases eventType; exact no_read_write j q ⟨rd, Or.inl dest⟩
  · cases event; cases eventType

/-- Every scheduled CTA with a live counter can take its own next step.
Remote puts never reserve any physical source cell read by another put. -/
theorem launch_no_fault (w : CellWrites) (s : DistState) {f : Config (Option (Job n))}
    (run : Run (launch n width w) ((launch n width w).initial s) cs f) : ¬ Fault (launch n width w) f := by
  rintro (⟨a,cursor,atPC,stuck,_⟩ | ⟨o,ho,bad⟩)
  swap
  · obtain ⟨j,own,tr⟩ := (run_hinv w (initial_hinv s w) run).pend o ho
    rcases bad with bad | ⟨k,p,m,h,dead⟩ | ⟨b,hb,add,_⟩ | ⟨b,p,hb,hw,hd⟩
    · apply bad; rw [tr]
      intro k p m h
      simp [Event.accesses, transfer, chunk, Bump.accesses] at h
      rcases h with ⟨i,_,_,rfl,_⟩ | ⟨_,rfl,_⟩ <;>
        exact ⟨accessible_global _ _, Or.inr (by simp [launch, payload, flag])⟩
    · rw [tr] at h
      simp [Event.accesses, transfer, chunk, Bump.accesses] at h
      apply dead
      rcases h with ⟨i,_,_,rfl,_⟩ | ⟨_,rfl,_⟩ <;> simp [payload, flag, Space.live]
    · rw [tr] at hb; simp [transfer] at hb; subst hb; simp at add
    · rw [tr] at hb hd; simp [transfer] at hb; subst hb; cases hw; simp [transfer, chunk, payload, flag] at hd
  apply stuck
  have inv := run_hinv w (initial_hinv s w) run
  cases cursor with
  | ready pc =>
    exact ⟨_, @step.segment _ (launch n width w) f a pc (idle a) f.mem atPC
      rfl rfl (by simp [idle]) rfl⟩
  | waiting h t k =>
    obtain ⟨j,rfl,rfl,rfl,rfl⟩ := inv.waiting _ _ _ _ atPC
    have fires := @Fire.initiate _ (launch n width w) f.toMachine j.owner (transfer j.src j.dst width)
      (by simp [transfer,chunk])
    refine ⟨_, step.fire atPC ?_ (FireGroup.cons ?_ ?_ ?_ fires (FireGroup.nil _))⟩
    · intro x hx; cases List.mem_singleton.mp hx; rfl
    · intro k p m h
      simp [Job.emission, Event.accesses, transfer, chunk] at h
      obtain ⟨i,_,_,rfl,_⟩ := h
      exact ⟨trivial, Or.inl rfl⟩
    · intro k p m h
      exact input_available inv j (issued_shape j h).2
    · rintro (⟨old,mem,i,mode,b,p,r,_,_,_,_,impossible,_⟩ | ⟨⟨_,_,impossible⟩,_⟩) <;>
        simp [Job.emission] at impossible

#axiomsClean launch_sound
#axiomsClean launch_no_fault

end VeriTile.Bench.T02.RouteB
