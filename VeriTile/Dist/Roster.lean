/- #818 B (user, 2026-12-01). Tools for the `SoundLaunch.rosters` field
(`RosterDiscipline`), and its consequence: under `SoundLaunch`, no member of a roster
is behind a member that passes its round-`k` wait (`SoundLaunch.no_lag`; the
lower bound only). Regressions and
instances: `tests/lean/dist/RosterPhaseLag.lean`. -/
import VeriTile.Dist.Judgment

namespace VeriTile.Dist

/-! ## Where trace entries come from -/

/-- `R` holds at every start and is kept by every continuation of an emitted
group: an over-approximation of the program states a run can reach. -/
def Launch.Closed (l : Launch P) (R : Agent → P → Prop) : Prop :=
  (∀ a pc, l.start a = some pc → R a pc) ∧
  ∀ a pc σ h t k, R a pc → (l.program a).next pc σ = .emitGroup h t k → ∀ vs, R a (k vs)

/-- An emission that a program of the launch issues from a program state in `R`. -/
def Launch.EmitsWithin (l : Launch P) (R : Agent → P → Prop) (x : Emission) : Prop :=
  ∃ a pc σ h t k, R a pc ∧ (l.program a).next pc σ = .emitGroup h t k ∧ x ∈ h :: t

/-- An emission that some program of the launch issues, from some program state
and memory. -/
def Launch.Emits (l : Launch P) (x : Emission) : Prop :=
  ∃ a pc σ h t k, (l.program a).next pc σ = .emitGroup h t k ∧ x ∈ h :: t

/-- A trace entry is an emission from `R`, or the completion of a transfer that
such an emission initiated, under the initiating actor. -/
def Launch.SourcesWithin (l : Launch P) (R : Agent → P → Prop) (y : Agent × Event) : Prop :=
  (∃ x, l.EmitsWithin R x ∧ y = (x.actor, x.event)) ∨
  ∃ x t, l.EmitsWithin R x ∧ x.event = .initiate t ∧ y = (x.actor, .complete t)

private def MInv (l : Launch P) (R : Agent → P → Prop) (m : Machine) : Prop :=
  (∀ o ∈ m.history, ∀ y ∈ o.event?, l.SourcesWithin R y) ∧
  ∀ o ∈ m.pending, ∃ x, l.EmitsWithin R x ∧ x.event = .initiate o.transfer ∧ x.actor = o.owner

private theorem FireGroup.minv {l : Launch P} {R : Agent → P → Prop} {a : Agent} {s final : Machine}
    {es vs} (g : FireGroup l a s es final vs) (inv : MInv l R s)
    (emits : ∀ x ∈ es, l.EmitsWithin R x) : MInv l R final := by
  induction g with
  | nil => exact inv
  | @cons s x mem pending v xs final vs _ _ _ fire _ ih =>
    apply ih ?_ (fun y hy => emits y (.tail _ hy))
    have hx := emits x (.head _)
    refine ⟨fun o ho y hy => ?_, fun o ho => ?_⟩
    · simp only [List.mem_append, List.mem_singleton] at ho
      rcases ho with ho | rfl
      · exact inv.1 o ho y hy
      · simp only [Occurrence.event?, Option.mem_def, Option.some.injEq] at hy
        subst hy; exact .inl ⟨x, hx, rfl⟩
    · cases fire with
      | initiate b t _ =>
        simp only [List.mem_cons] at ho
        rcases ho with rfl | ho
        · exact ⟨_, hx, rfl, rfl⟩
        · exact inv.2 o ho
      | _ => exact inv.2 o ho

private def CInv (l : Launch P) (R : Agent → P → Prop) (c : Config P) : Prop :=
  MInv l R c.toMachine ∧ (∀ a pc, c.pc a = some (.ready pc) → R a pc) ∧
  ∀ a h t k, c.pc a = some (.waiting h t k) →
    ∃ pc σ, R a pc ∧ (l.program a).next pc σ = .emitGroup h t k

private theorem CInv.step {l : Launch P} {R : Agent → P → Prop} (closed : l.Closed R)
    {s u : Config P} {ch : Choice} (inv : CInv l R s) (move : step l s ch u) : CInv l R u := by
  obtain ⟨⟨hist, pend⟩, readys, waits⟩ := inv
  cases move with
  | @segment a pc seg mem atPC _ _ _ _ =>
    refine ⟨⟨fun o ho y hy => ?_, pend⟩, fun b pc' atR => ?_, fun b h t k atW => ?_⟩
    · simp only [List.mem_append, List.mem_singleton] at ho
      rcases ho with ho | rfl
      · exact hist o ho y hy
      · simp [Occurrence.event?] at hy
    · by_cases hb : b = a
      · subst hb
        simp only [Function.update_self] at atR
        cases nx : (l.program b).next pc s.mem <;> simp [nx, Next.cursor] at atR
      · dsimp only at atR; rw [Function.update_of_ne hb] at atR
        exact readys b pc' atR
    · by_cases hb : b = a
      · subst hb
        simp only [Function.update_self] at atW
        cases nx : (l.program b).next pc s.mem with
        | finish => simp [nx, Next.cursor] at atW
        | emitGroup h' t' k' =>
          simp only [nx, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at atW
          obtain ⟨rfl, rfl, rfl⟩ := atW
          exact ⟨pc, s.mem, readys b pc atPC, nx⟩
      · dsimp only at atW; rw [Function.update_of_ne hb] at atW
        exact waits b h t k atW
  | @fire a h t k final values atPC _ events =>
    obtain ⟨pc, σ, r, nx⟩ := waits a h t k atPC
    refine ⟨FireGroup.minv events ⟨hist, pend⟩ (fun x hx => ⟨a, pc, σ, h, t, k, r, nx, hx⟩),
      fun b pc' atR => ?_, fun b h' t' k' atW => ?_⟩
    · by_cases hb : b = a
      · subst hb
        simp only [Function.update_self, Option.some.injEq, Cursor.ready.injEq] at atR
        subst atR
        exact closed.2 b pc σ h t k r nx values
      · dsimp only at atR; rw [Function.update_of_ne hb] at atR
        exact readys b pc' atR
    · by_cases hb : b = a
      · subst hb; simp at atW
      · dsimp only at atW; rw [Function.update_of_ne hb] at atW
        exact waits b h' t' k' atW
  | @deliver pre post o b old outstanding _ _ _ _ _ _ =>
    refine ⟨⟨fun o' ho y hy => ?_, fun o' ho => pend o' ?_⟩, readys, waits⟩
    · simp only [List.mem_append, List.mem_singleton] at ho
      rcases ho with ho | rfl
      · exact hist o' ho y hy
      · simp only [Occurrence.event?, Option.mem_def, Option.some.injEq] at hy
        subst hy
        obtain ⟨x, ex, init, actor⟩ := pend o (by rw [outstanding]; simp)
        exact .inr ⟨x, o.transfer, ex, init, by rw [actor]⟩
    · rw [outstanding]
      simp only [List.mem_append, List.mem_cons] at ho ⊢
      tauto

/-- Every entry of a reachable trace comes from an emission issued in `R`. -/
theorem Run.sources_within {l : Launch P} {R : Agent → P → Prop} (closed : l.Closed R)
    {σ : DistState} {sched : Schedule} {f : Config P}
    (run : Run l (l.initial σ) sched f) : ∀ y ∈ f.trace, l.SourcesWithin R y := by
  have go : ∀ {s t : Config P} {cs}, Run l s cs t → CInv l R s → CInv l R t := by
    intro s t cs r
    induction r with
    | nil => exact id
    | cons first _ ih => exact fun inv => ih (inv.step closed first)
  have inv := go run ⟨⟨by simp [Launch.initial], by simp [Launch.initial]⟩,
    fun a pc atR => by
      cases hs : l.start a <;> simp [Launch.initial, hs] at atR
      subst atR; exact closed.1 a _ hs,
    fun a h t k atW => by cases hs : l.start a <;> simp [Launch.initial, hs] at atW⟩
  intro y hy
  obtain ⟨o, ho, hy⟩ := List.mem_filterMap.1 hy
  exact inv.1.1 o ho y hy

/-- No emission issued in `R` writes a phase or rendezvous counter, waits on a
rostered one, or initiates a transfer whose completion writes one. -/
def Launch.BarrierFreeWithin (l : Launch P) (R : Agent → P → Prop) : Prop :=
  ∀ x, l.EmitsWithin R x →
    (∀ b, x.event.bump? = some b → ¬ b.counter.IsBarrier) ∧
    (∀ c cmp n m, x.event = .wait c cmp n m → c.IsBarrier → l.roster c = none) ∧
    (∀ t b, x.event = .initiate t → t.completion = some b → ¬ b.counter.IsBarrier)

/-- A launch without barrier writes from its reachable program states satisfies
the `rosters` field. -/
theorem Launch.BarrierFreeWithin.rosters {l : Launch P} {R : Agent → P → Prop}
    (closed : l.Closed R) (free : l.BarrierFreeWithin R) :
    ∀ s sched f, Run l (l.initial s) sched f → RosterDiscipline l f.trace := by
  intro s sched f run pre y post tr c barrier
  rcases Run.sources_within closed run y (by rw [tr]; simp) with
    ⟨x, ex, rfl⟩ | ⟨x, t, ex, init, rfl⟩
  · obtain ⟨nb, nw, -⟩ := free x ex
    refine ⟨fun b hb hc => absurd (hc ▸ barrier) (nb b hb), fun cmp n m members hw hr => ?_⟩
    rw [nw c cmp n m hw barrier] at hr; cases hr
  · obtain ⟨-, -, ni⟩ := free x ex
    exact ⟨fun b hb hc => absurd (hc ▸ barrier) (ni t b init (by simpa [Event.bump?] using hb)),
      fun _ _ _ _ hw => by cases hw⟩

/-- No emission of the launch writes a phase or rendezvous counter, waits on a
rostered one, or initiates a transfer whose completion writes one. -/
def Launch.BarrierFree (l : Launch P) : Prop :=
  ∀ x, l.Emits x →
    (∀ b, x.event.bump? = some b → ¬ b.counter.IsBarrier) ∧
    (∀ c cmp n m, x.event = .wait c cmp n m → c.IsBarrier → l.roster c = none) ∧
    (∀ t b, x.event = .initiate t → t.completion = some b → ¬ b.counter.IsBarrier)

/-- A launch without barrier writes satisfies the `rosters` field. -/
theorem Launch.BarrierFree.rosters {l : Launch P} (free : l.BarrierFree) :
    ∀ s sched f, Run l (l.initial s) sched f → RosterDiscipline l f.trace :=
  Launch.BarrierFreeWithin.rosters (R := fun _ _ => True) ⟨fun _ _ _ => trivial, fun _ _ _ _ _ _ _ _ _ => trivial⟩
    fun x ⟨a, pc, σ, h, t, k, _, nx, hx⟩ => free x ⟨a, pc, σ, h, t, k, nx, hx⟩

/-! ## A roster changes no step -/

/-- The roster determines `SoundLaunch.rosters` and the happens-before edges of a
barrier; the execution relation does not read it. -/
theorem FireGroup.withoutRoster {l : Launch P} {r : Counter → Option (List Agent)} {a : Agent}
    {s f : Machine} {es : List Emission} {vs : List (Option VeriTile.Triton.MemCell)}
    (group : FireGroup { l with roster := r } a s es f vs) : FireGroup l a s es f vs := by
  induction group with
  | nil s => exact .nil s
  | cons access available ordered fire _ tail =>
    refine .cons access available ordered ?_ tail
    cases fire with
    | load a p mode => exact .load a p mode
    | store a p mode v => exact .store a p mode v
    | update a p mode f => exact .update a p mode f
    | fence a mode => exact .fence a mode
    | wait a c cmp n mode old read enabled => exact .wait a c cmp n mode old read enabled
    | bump a b old read => exact .bump a b old read
    | discardAdd a p n mode old read => exact .discardAdd a p n mode old read
    | initiate a transfer sizes => exact .initiate a transfer sizes

theorem Run.withoutRoster {l : Launch P} {r : Counter → Option (List Agent)} {s f : Config P}
    {sched : Schedule} (run : Run { l with roster := r } s sched f) : Run l s sched f := by
  induction run with
  | nil _ => exact .nil _
  | cons step _ rest =>
    refine .cons ?_ rest
    cases step with
    | segment pc code owner access done => exact .segment pc code owner access done
    | fire pc owners group => exact .fire pc owners group.withoutRoster
    | deliver out bound count ordered disjoint access free =>
      exact .deliver out bound count ordered disjoint access free

/-! ## Checking the discipline one actor at a time -/

/-- The discipline of a trace holds on each of its prefixes. -/
theorem RosterDiscipline.of_prefix {l : Launch P} {tr tr' : Trace}
    (d : RosterDiscipline l tr') (h : tr <+: tr') : RosterDiscipline l tr := by
  obtain ⟨rest, rfl⟩ := h
  intro pre x post e
  exact d pre x (post ++ rest) (by simp [e])

/-- The discipline checked entry by entry, each against the entries before it:
for a concrete script this is one goal per position. -/
theorem RosterDiscipline.of_entries {l : Launch P} {tr : Trace}
    (each : ∀ i (h : i < tr.length), ∀ c, c.IsBarrier →
      (∀ b, tr[i].2.bump? = some b → b.counter = c →
        ∃ members m, l.roster c = some members ∧ members.Nodup ∧ l.initialCount c = 0 ∧
          tr[i].1 ∈ members ∧ b = ⟨c, .add, 1, m⟩ ∧
          (Trace.arrivals (tr.take i) tr[i].1 c = 0 ∨
            ∃ m', (tr[i].1, .wait c .ge (Trace.arrivals (tr.take i) tr[i].1 c * members.length) m') ∈ tr.take i)) ∧
      ∀ cmp n m members, tr[i].2 = .wait c cmp n m → l.roster c = some members →
        tr[i].1 ∈ members ∧ cmp = .ge ∧ 0 < Trace.arrivals (tr.take i) tr[i].1 c ∧
          n = Trace.arrivals (tr.take i) tr[i].1 c * members.length) :
    RosterDiscipline l tr := by
  intro pre x post e
  subst e
  have lt : pre.length < (pre ++ x :: post).length := by simp
  have hx : (pre ++ x :: post)[pre.length] = x := by simp
  have ht : (pre ++ x :: post).take pre.length = pre := by simp
  simpa only [hx, ht] using each pre.length lt

/-- A trace that writes no phase or rendezvous counter and waits on none
satisfies the discipline under any roster. -/
theorem RosterDiscipline.of_quiet {l : Launch P} {tr : Trace}
    (quiet : ∀ x ∈ tr, (∀ b, x.2.bump? = some b → ¬ b.counter.IsBarrier) ∧
      ∀ c cmp n m, x.2 = .wait c cmp n m → ¬ c.IsBarrier) : RosterDiscipline l tr := by
  intro pre x post e c barrier
  obtain ⟨nb, nw⟩ := quiet x (by rw [e]; simp)
  exact ⟨fun b hb hc => absurd (hc ▸ barrier) (nb b hb), fun cmp n m _ hw _ => absurd barrier (nw c cmp n m hw)⟩

/-- Entries that write and wait on no phase or rendezvous counter may follow a
trace without breaking its discipline. -/
theorem RosterDiscipline.append_quiet {l : Launch P} {tr rest : Trace} (d : RosterDiscipline l tr)
    (quiet : ∀ x ∈ rest, (∀ b, x.2.bump? = some b → ¬ b.counter.IsBarrier) ∧
      ∀ c cmp n m, x.2 = .wait c cmp n m → ¬ c.IsBarrier) : RosterDiscipline l (tr ++ rest) := by
  intro pre x post e c barrier
  by_cases hx : x ∈ rest
  · obtain ⟨nb, nw⟩ := quiet x hx
    exact ⟨fun b hb hc => absurd (hc ▸ barrier) (nb b hb), fun cmp n m _ hw _ => absurd barrier (nw c cmp n m hw)⟩
  · rcases List.append_eq_append_iff.1 e with ⟨_, -, h⟩ | ⟨_ | ⟨z, mid⟩, h1, h2⟩
    · exact absurd (by rw [h]; simp) hx
    · exact absurd (by rw [← List.nil_append rest, ← h2]; simp) hx
    · simp only [List.cons_append, List.cons.injEq] at h2
      obtain ⟨rfl, -⟩ := h2
      exact d pre x mid h1 c barrier

private theorem arrivals_filter (tr : Trace) (who : Agent) (c : Counter) :
    Trace.arrivals (tr.filter fun y => decide (y.1 = who)) who c = Trace.arrivals tr who c := by
  simp only [Trace.arrivals, List.countP_filter]
  congr 1; funext y
  by_cases h : y.1 = who <;> simp [h]

/-- R-a, R-b and R-c constrain each actor through its own entries only: the
discipline holds if it holds for the entries of every actor. -/
theorem RosterDiscipline.of_actors {l : Launch P} {tr : Trace}
    (each : ∀ x, RosterDiscipline l (tr.filter fun y => decide (y.1 = x))) :
    RosterDiscipline l tr := by
  intro pre y post e c barrier
  have e' : tr.filter (fun z => decide (z.1 = y.1)) =
      pre.filter (fun z => decide (z.1 = y.1)) ++ y :: post.filter (fun z => decide (z.1 = y.1)) := by
    simp [e]
  obtain ⟨bumps, waits⟩ := each y.1 _ y _ e' c barrier
  rw [arrivals_filter] at bumps waits
  refine ⟨fun b hb hc => ?_, waits⟩
  obtain ⟨ms, m, r, nd, init, mem, eb, after⟩ := bumps b hb hc
  exact ⟨ms, m, r, nd, init, mem, eb, after.imp id fun ⟨m', h⟩ => ⟨m', (List.mem_filter.1 h).1⟩⟩

/-! ## Every wait in a reachable trace held when it fired -/

private theorem splits_snoc {α : Type} {Q : List α → α → Prop} {tr : List α} {z : α} :
    (∀ pre y post, tr ++ [z] = pre ++ y :: post → Q pre y) ↔
    (∀ pre y post, tr = pre ++ y :: post → Q pre y) ∧ Q tr z := by
  constructor
  · intro h
    exact ⟨fun pre y post e => h pre y (post ++ [z]) (by simp [e]), h tr z [] (by simp)⟩
  · rintro ⟨h, hz⟩ pre y post e
    rcases List.eq_nil_or_concat post with rfl | ⟨post', w, rfl⟩
    · obtain ⟨rfl, rfl⟩ := List.append_inj' e rfl |>.imp id (fun e => by simpa using e.symm)
      exact hz
    · have e' : tr ++ [z] = (pre ++ y :: post') ++ [w] := by simpa using e
      obtain ⟨e1, -⟩ := List.append_inj' e' rfl
      exact h pre y post' e1

/-- The waits of a history on counters other than memory words, each with the
count it read. -/
private def WaitsHeld (init : Counter → Nat) (h : List Occurrence) : Prop :=
  ∀ pre y post, h.filterMap Occurrence.event? = pre ++ y :: post → ∀ c cmp n m,
    y.2 = .wait c cmp n m → (∀ p, c ≠ .word p) → cmp.holds (Counter.value init pre c) n

private theorem WaitsHeld.snoc {init : Counter → Nat} {h : List Occurrence} {o : Occurrence}
    (held : WaitsHeld init h)
    (last : ∀ y ∈ o.event?, ∀ c cmp n m, y.2 = .wait c cmp n m → (∀ p, c ≠ .word p) →
      cmp.holds (Counter.value init (h.filterMap Occurrence.event?) c) n) :
    WaitsHeld init (h ++ [o]) := by
  intro pre y post e
  cases ho : o.event? with
  | none =>
    simp only [List.filterMap_append, List.filterMap_cons, ho, List.filterMap_nil,
      List.append_nil] at e
    exact held pre y post e
  | some z =>
    simp only [List.filterMap_append, List.filterMap_cons, ho, List.filterMap_nil] at e
    exact (splits_snoc (Q := fun pre y => ∀ c cmp n m, y.2 = .wait c cmp n m →
      (∀ p, c ≠ .word p) → cmp.holds (Counter.value init pre c) n)).2 ⟨fun pre y post e => held pre y post e, last z ho⟩ pre y post e

private theorem FireGroup.waitsHeld {l : Launch P} {a : Agent} {s final : Machine} {es vs}
    (g : FireGroup l a s es final vs) (held : WaitsHeld l.initialCount s.history) :
    WaitsHeld l.initialCount final.history := by
  induction g with
  | nil => exact held
  | @cons s x mem pending v xs final vs _ _ _ fire _ ih =>
    refine ih (held.snoc fun y hy c cmp n m hw word => ?_)
    simp only [Occurrence.event?, Option.mem_def, Option.some.injEq] at hy
    subst hy
    cases fire with
    | wait b c' cmp' n' m' old read enabled =>
      simp only [Event.wait.injEq] at hw
      obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
      cases c' with
      | word p => exact absurd rfl (word p)
      | _ =>
        simp only [Machine.count?, Option.some.injEq] at read
        exact read ▸ enabled
    | _ => cases hw

private theorem Run.waitsHeld' {l : Launch P} {s f : Config P} {sched : Schedule}
    (run : Run l s sched f) (held : WaitsHeld l.initialCount s.history) :
    WaitsHeld l.initialCount f.history := by
  induction run with
  | nil => exact held
  | @cons s t u ch cs first _ ih =>
    apply ih
    cases first with
    | segment => exact held.snoc fun y hy => by simp [Occurrence.event?] at hy
    | fire _ _ events => exact FireGroup.waitsHeld events held
    | deliver =>
      refine held.snoc fun y hy c cmp n m hw _ => ?_
      simp only [Occurrence.event?, Option.mem_def, Option.some.injEq] at hy
      subst hy; cases hw

/-- Every wait of a reachable trace on a counter other than a memory word held,
on the count of the trace before it. -/
theorem Run.waits_held {l : Launch P} {σ : DistState} {sched : Schedule} {f : Config P}
    (run : Run l (l.initial σ) sched f) {pre post : Trace} {a : Agent} {c : Counter} {cmp : Cmp}
    {n : Nat} {m : Mode} (tr : f.trace = pre ++ (a, .wait c cmp n m) :: post)
    (word : ∀ p, c ≠ .word p) : cmp.holds (Counter.value l.initialCount pre c) n := by
  have held := Run.waitsHeld' run (fun pre y post e => by simp [Launch.initial] at e)
  unfold WaitsHeld at held
  exact held pre _ post tr c cmp n m rfl word

/-! ## No member is behind a waiter -/

private theorem arrivals_snoc (tr : Trace) (x : Agent × Event) (who : Agent) (c : Counter) :
    Trace.arrivals (tr ++ [x]) who c = Trace.arrivals tr who c +
      if x.1 = who ∧ x.2.bump?.map Bump.counter = some c then 1 else 0 := by
  simp [Trace.arrivals, List.countP_append]

private theorem arrivals_prefix {tr tr' : Trace} (h : tr <+: tr') (who : Agent) (c : Counter) :
    Trace.arrivals tr who c ≤ Trace.arrivals tr' who c :=
  h.sublist.countP_le

private theorem sum_indicator {members : List Agent} (nodup : members.Nodup) {a : Agent}
    (mem : a ∈ members) : (members.map fun z => if a = z then 1 else 0).sum = 1 := by
  induction members with
  | nil => cases mem
  | cons z zs ih =>
    rw [List.nodup_cons] at nodup
    simp only [List.map_cons, List.sum_cons]
    by_cases az : a = z
    · subst az
      have : (zs.map fun z => if a = z then 1 else 0).sum = 0 := by
        rw [List.sum_eq_zero_iff]; intro k hk
        obtain ⟨z, hz, rfl⟩ := List.mem_map.1 hk
        rw [if_neg (fun e => nodup.1 (by rw [e]; exact hz))]
      simp [this]
    · rw [if_neg az, ih nodup.2 ((List.mem_cons.1 mem).resolve_left az)]

/-- On a trace in which every write of `c` is an `add 1` by a member, the count
of `c` is its initial count plus the members' arrivals. -/
private theorem value_eq_sum {init : Counter → Nat} {c : Counter} {members : List Agent}
    (nodup : members.Nodup) {tr : Trace}
    (adds : ∀ x ∈ tr, ∀ b, x.2.bump? = some b → b.counter = c →
      x.1 ∈ members ∧ b.op = .add ∧ b.amount = 1) :
    Counter.value init tr c = init c + (members.map fun z => Trace.arrivals tr z c).sum := by
  induction tr using List.reverseRecOn with
  | nil => simp [Counter.value, Trace.arrivals]
  | append_singleton tr x ih =>
    have ih' := ih (fun y hy => adds y (by simp [hy]))
    have hv : Counter.value init (tr ++ [x]) c =
        match x.2.bump? with
        | some b => if b.counter = c then b.op.apply (Counter.value init tr c) b.amount
          else Counter.value init tr c
        | none => Counter.value init tr c := by
      unfold Counter.value; rw [List.foldl_append]; rfl
    rw [hv]
    simp only [arrivals_snoc, List.sum_map_add]
    cases hb : x.2.bump? with
    | none => simp [ih']
    | some b =>
      by_cases hc : b.counter = c
      · obtain ⟨mem, op, amount⟩ := adds x (by simp) b hb hc
        simp only [hc, if_true, Option.map_some, and_true, op, amount, SignalOp.apply]
        rw [sum_indicator nodup mem, ih']
        exact Nat.add_assoc _ _ _
      · simp [hc, ih']

private theorem sum_le {members : List Agent} {f : Agent → Nat} {k : Nat}
    (le : ∀ z ∈ members, f z ≤ k) : (members.map f).sum ≤ k * members.length := by
  induction members with
  | nil => simp
  | cons z zs ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.mul_succ]
    have := ih (fun u hu => le u (.tail _ hu)); have := le z (.head _); omega

private theorem sum_lt {members : List Agent} {f : Agent → Nat} {k : Nat} {y : Agent}
    (le : ∀ z ∈ members, f z ≤ k) (mem : y ∈ members) (lt : f y < k) :
    (members.map f).sum < k * members.length := by
  induction members with
  | nil => cases mem
  | cons z zs ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.mul_succ]
    have hz := le z (.head _)
    have rest := sum_le (fun u hu => le u (List.mem_cons_of_mem z hu))
    rcases List.mem_cons.1 mem with rfl | hy
    · omega
    · have := ih (fun u hu => le u (.tail _ hu)) hy; omega

/-- The arrival of `who` after which it has made exactly `k` arrivals before. -/
private theorem nth_arrival {tr : Trace} {who : Agent} {c : Counter} {k : Nat}
    (more : k < Trace.arrivals tr who c) :
    ∃ p1 x p2, tr = p1 ++ x :: p2 ∧ x.1 = who ∧ x.2.bump?.map Bump.counter = some c ∧
      Trace.arrivals p1 who c = k := by
  induction tr using List.reverseRecOn with
  | nil => simp [Trace.arrivals] at more
  | append_singleton tr x ih =>
    rw [arrivals_snoc] at more
    by_cases lt : k < Trace.arrivals tr who c
    · obtain ⟨p1, y, p2, rfl, h⟩ := ih lt
      exact ⟨p1, y, p2 ++ [x], by simp, h⟩
    · split_ifs at more with hx
      · exact ⟨tr, x, [], by simp, hx.1, hx.2, by omega⟩
      · omega

/-- #818 B, the positive consequence: under `SoundLaunch`, when a member passes its
round-`k` wait on a rostered phase or rendezvous counter, every member has made at
least `k` arrivals: no member is behind the waiter. This is the lower bound only; it
does not bound how far a member may be ahead. -/
theorem SoundLaunch.no_lag {l : Launch P} (sound : SoundLaunch l) {σ : DistState}
    {sched : Schedule} {f : Config P} (run : Run l (l.initial σ) sched f) {c : Counter}
    (barrier : c.IsBarrier) {members : List Agent} (roster : l.roster c = some members) :
    ∀ pre a cmp n m post, f.trace = pre ++ (a, .wait c cmp n m) :: post →
      ∀ y ∈ members, Trace.arrivals pre a c ≤ Trace.arrivals pre y c := by
  have disc := sound.rosters σ sched f run
  -- the rule for a write of `c` at a split of the trace
  have write : ∀ p1 x p2, f.trace = p1 ++ x :: p2 → ∀ b, x.2.bump? = some b → b.counter = c →
      members.Nodup ∧ l.initialCount c = 0 ∧ x.1 ∈ members ∧ b.op = .add ∧ b.amount = 1 ∧
        (Trace.arrivals p1 x.1 c = 0 ∨
          ∃ m', (x.1, .wait c .ge (Trace.arrivals p1 x.1 c * members.length) m') ∈ p1) := by
    intro p1 x p2 e b hb hc
    obtain ⟨ms, md, r, nd, init, mem, rfl, after⟩ := (disc p1 x p2 e c barrier).1 b hb hc
    rw [roster] at r; cases r
    exact ⟨nd, init, mem, rfl, rfl, after⟩
  intro pre
  induction h : pre.length using Nat.strong_induction_on generalizing pre with
  | _ len ih =>
  intro a cmp n m post tr y hy
  obtain ⟨ha, hcmp, pos, hn⟩ := (disc pre _ post tr c barrier).2 cmp n m members rfl roster
  simp only at ha pos hn
  subst hcmp
  have word : ∀ p, c ≠ .word p := by intro p h; subst h; exact barrier
  have held := Run.waits_held run tr word
  generalize hk : Trace.arrivals pre a c * members.length = k at hn
  subst hn
  have nodupInit : members.Nodup ∧ l.initialCount c = 0 := by
    obtain ⟨p1, x, p2, e, -, hx, -⟩ := nth_arrival pos
    obtain ⟨b, hb, hbc⟩ := Option.map_eq_some_iff.1 hx
    obtain ⟨nd, init, -⟩ := write p1 x (p2 ++ (a, .wait c .ge n m) :: post) (by simp [tr, e]) b hb hbc
    exact ⟨nd, init⟩
  by_contra lag
  have lt : Trace.arrivals pre y c < Trace.arrivals pre a c := Nat.lt_of_not_le lag
  have adds : ∀ x ∈ pre, ∀ b, x.2.bump? = some b → b.counter = c →
      x.1 ∈ members ∧ b.op = .add ∧ b.amount = 1 := by
    intro x hx b hb hc
    obtain ⟨p1, p2, e⟩ := List.append_of_mem hx
    obtain ⟨-, -, mem, op, amount, -⟩ := write p1 x (p2 ++ (a, .wait c .ge n m) :: post)
      (by simp [tr, e]) b hb hc
    exact ⟨mem, op, amount⟩
  rw [value_eq_sum nodupInit.1 adds, nodupInit.2, Nat.zero_add] at held
  -- some member is a full round ahead of `a`
  obtain ⟨z, -, ahead⟩ : ∃ z ∈ members, Trace.arrivals pre a c < Trace.arrivals pre z c := by
    by_contra none
    simp only [not_exists, not_and, Nat.not_lt] at none
    exact absurd (hk ▸ held) (Nat.not_le.2 (sum_lt none hy lt))
  obtain ⟨p1, x, p2, e, xz, xc, count⟩ := nth_arrival ahead
  obtain ⟨b, hb, hbc⟩ := Option.map_eq_some_iff.1 xc
  obtain ⟨-, -, -, -, -, after⟩ := write p1 x (p2 ++ (a, .wait c .ge n m) :: post)
    (by simp [tr, e]) b hb hbc
  rw [xz, count, hk] at after
  rcases after with zero | ⟨m', passed⟩
  · omega
  · -- `z` passed its round-`k` wait earlier, when every member had `k` arrivals
    obtain ⟨q1, q2, eq⟩ := List.append_of_mem passed
    have tq : f.trace = q1 ++ (z, .wait c .ge n m') :: (q2 ++ x :: p2 ++ (a, .wait c .ge n m) :: post) := by
      simp [tr, e, eq]
    have shorter : q1.length < len := by
      rw [← h, e, eq]; simp only [List.length_append, List.length_cons]; omega
    have zq : Trace.arrivals q1 z c = Trace.arrivals pre a c := by
      obtain ⟨zm, -, -, thr⟩ := (disc q1 _ _ tq c barrier).2 _ _ _ members rfl roster
      exact Nat.eq_of_mul_eq_mul_right (List.length_pos_of_mem zm) (thr.symm.trans hk.symm)
    have caught := ih q1.length shorter q1 rfl z .ge _ m' _ tq y hy
    rw [zq] at caught
    have mono := arrivals_prefix (tr := q1) (tr' := pre) ⟨(z, .wait c .ge n m') :: q2 ++ x :: p2, by simp [e, eq]⟩ y c
    omega

#axiomsClean Run.sources_within
#axiomsClean Launch.BarrierFreeWithin.rosters
#axiomsClean Launch.BarrierFree.rosters
#axiomsClean RosterDiscipline.of_actors
#axiomsClean RosterDiscipline.of_entries
#axiomsClean RosterDiscipline.of_quiet
#axiomsClean RosterDiscipline.append_quiet
#axiomsClean Run.withoutRoster
#axiomsClean Run.waits_held
#axiomsClean SoundLaunch.no_lag

end VeriTile.Dist
