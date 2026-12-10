-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/04-deepseek-infer-all2all.py:94-276
-- Licence: MIT
-- Changes: race freedom, fault freedom and completion of the whole lowered K6 launch, from the projection.
import bench.dist.tutorials.T04.Proofs.WholeSim

/-!
# T04 whole launch: race freedom, fault freedom and completion (#1373, step 5)

The whole lowered K6 launch (`WholeLaunch.launch`, staging segments included) is race free,
fault free and completes, for admissible inputs. Each property is carried over from the
projection (`HostReturnGrid.launch` from the staged state `stage σ`) along the lockstep
relation `Sim` of `WholeSim`:

* `race_transfer`: a race in a whole history is a race in the related projection history.
  Matched accesses keep their happens-before edges (`hb_transfer`; the b1 quiet's actor
  differs but stays on the same rank, and no projection write touches a staged cell, so
  release sequences and add-only prefixes carry over). A staging segment reads only its
  CTA's inputs, which no projection occurrence writes, and writes only its own staged cells,
  which only the deliveries of its own transfers read; the segment precedes the transfer's
  initiation in program order (`StagedFirst`) and the initiation happens before the delivery.
* `fault_transfer`: a whole fault is a projection fault (`step_bwd` for the missing step,
  `blocked_transfer` for blocked groups, the same pending list and running threads).
* completion and every-prefix completion by `whole_matched`, `proj_matched` and `run_bwd`.
* `whole_dispatch_spec` and `whole_combine_spec`: the S7 results of completed whole runs,
  relative to the staged send buffer `stage σ`.

`SoundLaunch` is not stated here: the launch runs the raw `agentProgram`, whose `prepare`
guard reads the rank count, which `NextLocal` does not allow (as for T01's `hostLaunch`).
-/

namespace VeriTile.Bench.T04.WholeCorrect
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Delivered (Route)
open WholePath WholeStage WholeInit WholeView WholeSim
open private tx_facts from bench.dist.tutorials.T04.Proofs.WholeSim
open private issued_mem_plan from bench.dist.tutorials.T04.Proofs.HostReturnGrid
noncomputable section

/-! ### Deliveries point back to their initiation -/

/-- Every pending transfer and every delivery points back to the occurrence that initiated it. -/
def StartInv (s : Machine) : Prop :=
  (∀ o ∈ s.pending, ∃ (prog : Agent) (x : Emission), s.history[o.start]? = some (Occurrence.issued prog x) ∧
      x.actor = o.owner ∧ x.event = Event.initiate o.transfer) ∧
  ∀ (k : Nat) (a : Agent) (t : Transfer) (st : Nat), s.history[k]? = some (Occurrence.delivered a t st) → st < k ∧
    ∃ (prog : Agent) (x : Emission), s.history[st]? = some (Occurrence.issued prog x) ∧ x.actor = a ∧
      x.event = Event.initiate t

theorem getElem?_snoc {α : Type} {l : List α} {i : Nat} {a b : α} (h : l[i]? = some a) :
    (l ++ [b])[i]? = some a := by
  rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp h).1]; exact h

theorem getElem?_snoc_cases {α : Type} {l : List α} {i : Nat} {a b : α} (h : (l ++ [b])[i]? = some a) :
    l[i]? = some a ∨ (i = l.length ∧ a = b) := by
  rcases Nat.lt_or_ge i l.length with hi | hi
  · rw [List.getElem?_append_left hi] at h; exact Or.inl h
  · have hlen : i < l.length + 1 := by
      have := (List.getElem?_eq_some_iff.mp h).1; simpa using this
    obtain rfl : i = l.length := by omega
    rw [List.getElem?_concat_length] at h
    exact Or.inr ⟨rfl, (Option.some.inj h).symm⟩

theorem StartInv.snoc {s : Machine} (h : StartInv s) {o : Occurrence} (ho : ∀ a t st, o ≠ .delivered a t st)
    (mem : DistState) : StartInv ⟨mem, s.history ++ [o], s.pending⟩ := by
  refine ⟨fun o' ho' => ?_, fun k a t st hk => ?_⟩
  · obtain ⟨prog, x, hx, ha, he⟩ := h.1 o' ho'
    exact ⟨prog, x, getElem?_snoc hx, ha, he⟩
  · rcases getElem?_snoc_cases hk with hk | ⟨-, e⟩
    · obtain ⟨lt, prog, x, hx, ha, he⟩ := h.2 k a t st hk
      exact ⟨lt, prog, x, getElem?_snoc hx, ha, he⟩
    · exact absurd e.symm (ho a t st)

theorem StartInv.fire {P : Type} {l : Launch P} {s : Machine} (h : StartInv s) {x : Emission} {mem : DistState}
    {ps : List Outstanding} {v : Option MemCell} (f : Fire l s x mem ps v) (prog : Agent) :
    StartInv ⟨mem, s.history ++ [.issued prog x], ps⟩ := by
  have base := StartInv.snoc h (o := .issued prog x) (by intro _ _ _ e; cases e) mem
  cases f with
  | initiate a t _ =>
    refine ⟨fun o ho => ?_, base.2⟩
    rcases List.mem_cons.mp ho with rfl | ho
    · exact ⟨prog, ⟨a, .initiate t, .noValue⟩, List.getElem?_concat_length, rfl, rfl⟩
    · exact base.1 o ho
  | _ => exact base

theorem StartInv.group {P : Type} {l : Launch P} {a : Agent} {s f : Machine} {xs : List Emission}
    {vs : List (Option MemCell)} (g : FireGroup l a s xs f vs) (h : StartInv s) : StartInv f := by
  induction g with
  | nil => exact h
  | cons _ _ _ fire _ ih => exact ih (h.fire fire a)

theorem StartInv.step {P : Type} {l : Launch P} {s s' : Config P} {ch : Choice} (st : step l s ch s')
    (h : StartInv s.toMachine) : StartInv s'.toMachine := by
  cases st with
  | segment => exact StartInv.snoc h (by intro _ _ _ e; cases e) _
  | fire _ _ events => exact StartInv.group events h
  | @deliver pre post o b old outstanding =>
    have ho : o ∈ s.pending := by rw [outstanding]; simp
    obtain ⟨prog, x, hx, ha, he⟩ := h.1 o ho
    refine ⟨fun o' ho' => ?_, fun k a t st hk => ?_⟩
    · have : o' ∈ s.pending := by
        rw [outstanding]
        rcases List.mem_append.mp ho' with h' | h'
        · exact List.mem_append_left _ h'
        · exact List.mem_append_right _ (List.mem_cons_of_mem _ h')
      obtain ⟨prog', x', hx', ha', he'⟩ := h.1 o' this
      exact ⟨prog', x', getElem?_snoc hx', ha', he'⟩
    · rcases getElem?_snoc_cases hk with hk | ⟨rfl, e⟩
      · obtain ⟨lt, prog', x', hx', ha', he'⟩ := h.2 k a t st hk
        exact ⟨lt, prog', x', getElem?_snoc hx', ha', he'⟩
      · simp only [Occurrence.delivered.injEq] at e
        obtain ⟨rfl, rfl, rfl⟩ := e
        exact ⟨(List.getElem?_eq_some_iff.mp hx).1, prog, x, getElem?_snoc hx, ha, he⟩

theorem StartInv.run {P : Type} {l : Launch P} {s f : Config P} {cs : Schedule} (r : Run l s cs f)
    (h : StartInv s.toMachine) : StartInv f.toMachine := by
  induction r with
  | nil => exact h
  | cons st _ ih => exact ih (h.step st)

theorem StartInv.initial {P : Type} (l : Launch P) (σ : DistState) : StartInv (l.initial σ).toMachine :=
  ⟨fun _ h => (by simp [Launch.initial] at h), fun _ _ _ _ h => (by simp [Launch.initial] at h)⟩

/-! ### Matched histories, position by position -/

variable {c : Bool} {bank roundCount : Nat} {count : Nat → Nat → Nat}

theorem rel_at {α β : Type} {R : α → β → Prop} {l₁ : List α} {l₂ : List β} (h : List.Forall₂ R l₁ l₂)
    {i : Nat} {y : β} (hy : l₂[i]? = some y) : ∃ x, l₁[i]? = some x ∧ R x y := by
  induction h generalizing i with
  | nil => simp at hy
  | cons r _ ih =>
    cases i with
    | zero => simp at hy; subst hy; exact ⟨_, rfl, r⟩
    | succ i => simpa using ih (by simpa using hy)

theorem rel_at' {α β : Type} {R : α → β → Prop} {l₁ : List α} {l₂ : List β} (h : List.Forall₂ R l₁ l₂)
    {i : Nat} {x : α} (hx : l₁[i]? = some x) : ∃ y, l₂[i]? = some y ∧ R x y := by
  induction h generalizing i with
  | nil => simp at hx
  | cons r _ ih =>
    cases i with
    | zero => simp at hx; subst hx; exact ⟨_, rfl, r⟩
    | succ i => simpa using ih (by simpa using hx)

theorem rel_mem {α β : Type} {R : α → β → Prop} {l₁ : List α} {l₂ : List β} (h : List.Forall₂ R l₁ l₂)
    {x : α} (hx : x ∈ l₁) : ∃ y ∈ l₂, R x y := by
  obtain ⟨i, hi⟩ := List.getElem?_of_mem hx
  obtain ⟨y, hy, r⟩ := rel_at' h hi
  exact ⟨y, List.mem_of_getElem? hy, r⟩

theorem hm_program {o o' : Occurrence} (h : HistMatch c bank count o o') : o.program? = o'.program? := by
  cases o <;> cases o' <;> simp only [HistMatch] at h <;> simp only [Occurrence.program?] <;> rw [h.1]

/-- Two events at the same position: the same, or the two b1 quiets on the same rank. -/
def EvRel (e₁ e₂ : Option (Agent × Event)) : Prop :=
  e₁ = e₂ ∨ ∃ a b d cmp n o, e₁ = some (a, .wait (.delivered d) cmp n (.shmem o)) ∧
    e₂ = some (b, .wait (.delivered d) cmp n (.shmem o)) ∧ a.rankOf = b.rankOf

theorem hm_event {o o' : Occurrence} (h : HistMatch c bank count o o') : EvRel o.event? o'.event? := by
  cases o <;> cases o' <;> simp only [HistMatch] at h
  · exact Or.inl rfl
  · obtain ⟨rfl, rfl | ⟨e, -, rk, d, cmp, n, m, wt⟩⟩ := h
    · exact Or.inl rfl
    · exact Or.inr ⟨_, _, d, cmp, n, m, by simp only [Occurrence.event?, wt],
        by simp only [Occurrence.event?, ← e, wt], rk⟩
  · obtain ⟨rfl, rfl, rfl⟩ := h; exact Or.inl rfl

/-- An event that is not a quiet's wait is the same at the same position. -/
theorem EvRel.eq {e₁ : Option (Agent × Event)} {b : Agent} {ev : Event} (h : EvRel e₁ (some (b, ev)))
    (hq : ∀ d cmp n o, ev ≠ .wait (.delivered d) cmp n (.shmem o)) : e₁ = some (b, ev) := by
  rcases h with h | ⟨a, b', d, cmp, n, o, -, h2, -⟩
  · exact h
  · simp only [Option.some.injEq, Prod.mk.injEq] at h2
    exact absurd h2.2 (hq d cmp n o)

theorem EvRel.some {e₁ : Option (Agent × Event)} {b : Agent} {ev : Event} (h : EvRel e₁ (some (b, ev))) :
    ∃ b', e₁ = some (b', ev) ∧ b'.rankOf = b.rankOf ∧
      (b' = b ∨ ∃ d cmp n o, ev = .wait (.delivered d) cmp n (.shmem o)) := by
  rcases h with h | ⟨a, b', d, cmp, n, o, h1, h2, hr⟩
  · exact ⟨b, h, rfl, Or.inl rfl⟩
  · simp only [Option.some.injEq, Prod.mk.injEq] at h2
    obtain ⟨rfl, rfl⟩ := h2
    exact ⟨a, h1, hr, Or.inr ⟨d, cmp, n, o, rfl⟩⟩

theorem ev_at {hw hp : List Occurrence} (h : List.Forall₂ (HistMatch c bank count) hw hp) (i : Nat) :
    EvRel (hw[i]? >>= Occurrence.event?) (hp[i]? >>= Occurrence.event?) := by
  induction h generalizing i with
  | nil => exact Or.inl rfl
  | cons r _ ih =>
    cases i with
    | zero => exact hm_event r
    | succ i => simpa using ih i

theorem evr {hw hp : List Occurrence} (h : List.Forall₂ (HistMatch c bank count) hw hp) {i : Nat}
    {ae : Agent × Event} (hae : (hp[i]? >>= Occurrence.event?) = some ae) :
    EvRel (hw[i]? >>= Occurrence.event?) (some ae) := hae ▸ ev_at h i

theorem bind_some {hp : List Occurrence} {i : Nat} {ae : Agent × Event}
    (h : (hp[i]? >>= Occurrence.event?) = some ae) : ∃ o, hp[i]? = some o ∧ o.event? = some ae := by
  cases ho : hp[i]? with
  | none => rw [ho] at h; simp at h
  | some o => rw [ho] at h; exact ⟨o, rfl, h⟩

theorem prog_at {hw hp : List Occurrence} (h : List.Forall₂ (HistMatch c bank count) hw hp) (i : Nat) :
    (hw[i]? >>= Occurrence.program?) = (hp[i]? >>= Occurrence.program?) := by
  induction h generalizing i with
  | nil => rfl
  | cons r _ ih =>
    cases i with
    | zero => exact hm_program r
    | succ i => simpa using ih i

/-- A matched access is the same access by the same owner, or it is a staging access. -/
theorem hm_access {o o' : Occurrence} (h : HistMatch c bank count o o') {p : Addr} {k : AccessKind} {m : Mode}
    (ha : o.access p k m) :
    (o'.access p k m ∧ o.owner = o'.owner) ∨
    ∃ q r w, o = .segment (Delivered.owner q) r w ∧ (r.Nonempty ∨ w.Nonempty) ∧
      ((k = .load ∧ Input q p) ∨ (k = .store ∧ p ∈ stageCells c bank count q)) := by
  cases o <;> cases o' <;> simp only [HistMatch] at h
  · obtain ⟨rfl, ⟨rfl, rfl⟩ | ⟨q, rfl, -, -, hr, hw⟩⟩ := h
    · exact Or.inl ⟨ha, rfl⟩
    · right
      refine ⟨q, _, _, rfl, ?_, ?_⟩
      · cases k <;> cases m <;> simp only [Occurrence.access] at ha
        · exact Or.inl ⟨p, ha⟩
        · exact Or.inr ⟨p, ha⟩
      · cases k <;> cases m <;> simp only [Occurrence.access] at ha
        · exact Or.inl ⟨rfl, hr p ha⟩
        · exact Or.inr ⟨rfl, hw p ha⟩
  · rename_i a x b y
    obtain ⟨rfl, rfl | ⟨e, -, -, d, cmp, n, mo, wt⟩⟩ := h
    · exact Or.inl ⟨ha, rfl⟩
    · simp [Occurrence.access, wt, Event.accesses] at ha
  · obtain ⟨rfl, rfl, rfl⟩ := h; exact Or.inl ⟨ha, rfl⟩

/-- An event's own access is an access of its occurrence. -/
theorem event_access {o : Occurrence} {ae : Agent × Event} (h : o.event? = some ae) {k : AccessKind} {p : Addr}
    {m : Mode} (hm : (k, p, m) ∈ ae.2.accesses) : o.access p k m := by
  cases o <;> simp only [Occurrence.event?, Option.some.injEq, reduceCtorEq] at h <;> subst h <;> exact hm

theorem op_writes (o : SignalOp) : o.kind.writes = Bool.true := by cases o <;> rfl

theorem release_word {e : Event} {r : Addr} {m : Mode} (h : e.releaseOf? = some (.word r, m)) :
    ∃ kd, (kd, r, m) ∈ e.accesses ∧ kd.writes = Bool.true := by
  cases e with
  | access kind p mode =>
    simp only [Event.releaseOf?] at h
    split at h
    · rename_i hk
      simp only [Option.some.injEq, Prod.mk.injEq, Counter.word.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      exact ⟨kind, by simp [Event.accesses], hk⟩
    · cases h
  | bump b =>
    simp only [Event.releaseOf?, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨hc, rfl⟩ := h
    exact ⟨b.op.kind, by simp [Event.accesses, Bump.accesses, hc], op_writes _⟩
  | complete t =>
    simp only [Event.releaseOf?] at h
    cases hb : t.completion with
    | none => rw [hb] at h; cases h
    | some b =>
      rw [hb] at h
      simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨hc, rfl⟩ := h
      exact ⟨b.op.kind, by simp [Event.accesses, Bump.accesses, hc, hb], op_writes _⟩
  | _ => simp [Event.releaseOf?] at h

theorem bump_word {e : Event} {b : Bump} (h : e.bump? = some b) {r : Addr} (hc : b.counter = .word r) :
    ∃ kd m, (kd, r, m) ∈ e.accesses ∧ kd.writes = Bool.true := by
  cases e with
  | bump b' =>
    simp only [Event.bump?, Option.some.injEq] at h; subst h
    exact ⟨b'.op.kind, b'.mode, by simp [Event.accesses, Bump.accesses, hc], op_writes _⟩
  | complete t =>
    simp only [Event.bump?] at h
    exact ⟨b.op.kind, b.mode, by simp [Event.accesses, Bump.accesses, hc, h], op_writes _⟩
  | _ => simp [Event.bump?] at h

theorem hm_onlyAdds {o o' : Occurrence} (h : HistMatch c bank count o o') {cn : Counter}
    (ns : ∀ r, cn = .word r → ∀ q, r ∉ stageCells c bank count q) (h' : o'.onlyAddsTo cn) : o.onlyAddsTo cn := by
  cases o <;> cases o' <;> simp only [HistMatch] at h
  · obtain ⟨rfl, ⟨rfl, rfl⟩ | ⟨q, rfl, -, -, -, hw⟩⟩ := h
    · exact h'
    · intro r hr hrw; exact ns r hr q (hw r hrw)
  · obtain ⟨rfl, rfl | ⟨e, -⟩⟩ := h
    · exact h'
    · simp only [Occurrence.onlyAddsTo] at h' ⊢; rw [e]; exact h'
  · obtain ⟨rfl, rfl, rfl⟩ := h; exact h'

theorem hm_extends {o o' : Occurrence} (h : HistMatch c bank count o o') {cn : Counter}
    (ns : ∀ r, cn = .word r → ∀ q, r ∉ stageCells c bank count q) (h' : o'.extendsRelease cn) :
    o.extendsRelease cn := by
  cases cn
  case word r =>
    intro kd m ha hw
    rcases hm_access h ha with ⟨ha', -⟩ | ⟨q, rs, ws, rfl, -, (⟨rfl, -⟩ | ⟨rfl, hs⟩)⟩
    · exact h' kd m ha' hw
    · simp [AccessKind.writes] at hw
    · exact absurd hs (ns r rfl q)
  all_goals
    simp only [Occurrence.extendsRelease] at h' ⊢
    intro e he b hb hbc
    rcases hm_event h with e' | ⟨a, b', d, cmp, n, mo, h1, -, -⟩
    · rw [e'] at he; exact h' e he b hb hbc
    · rw [h1] at he; cases he; simp [Event.bump?] at hb

theorem pairs_rank {reach : ShmemReach} {p : Addr} {a b b' : Agent} {m : Mode} {o : MemOrder}
    (h : Mode.Pairs reach p a b m (.shmem o)) (hr : b'.rankOf = b.rankOf) : Mode.Pairs reach p a b' m (.shmem o) := by
  cases m <;> simp only [Mode.Pairs] at h ⊢
  obtain ⟨h1, h2, h3⟩ := h
  exact ⟨h1, h2, by rw [hr]; exact h3⟩

/-- `Pairs` at an acquire that is the same, or the quiet's wait on the same rank. -/
theorem pairs_at {reach : ShmemReach} {p : Addr} {a b b' : Agent} {m m' : Mode} {ev : Event} {c' : Counter}
    (h : Mode.Pairs reach p a b m m') (hr : b'.rankOf = b.rankOf)
    (hb : b' = b ∨ ∃ d cmp n o, ev = .wait (.delivered d) cmp n (.shmem o))
    (hm : ev.acquireOf? = some (c', m') ∨ ∃ cc cmp n, ev = .wait cc cmp n m') :
    Mode.Pairs reach p a b' m m' := by
  rcases hb with rfl | ⟨d, cmp, n, o, rfl⟩
  · exact h
  · have : m' = .shmem o := by
      rcases hm with hm | ⟨cc, cmp', n', hm⟩
      · simp only [Event.acquireOf?, Option.some.injEq, Prod.mk.injEq] at hm; exact hm.2.symm
      · simp only [Event.wait.injEq] at hm; exact hm.2.2.2.symm
    subst this
    exact pairs_rank h hr

/-- The arrivals counted by `RoundEdge` are the same in matched histories. -/
theorem countP_take {hw hp : List Occurrence} (h : List.Forall₂ (HistMatch c bank count) hw hp)
    (P : Agent × Event → Bool) (hP : ∀ a d cmp n o, P (a, .wait (.delivered d) cmp n (.shmem o)) = Bool.false) (n : Nat) :
    ((hw.take n).filterMap Occurrence.event?).countP P = ((hp.take n).filterMap Occurrence.event?).countP P := by
  induction h generalizing n with
  | nil => simp
  | @cons x y xs ys r _ ih =>
    cases n with
    | zero => simp
    | succ n =>
      simp only [List.take_succ_cons, List.filterMap_cons]
      rcases hm_event r with e | ⟨a, b, d, cmp, k, o, h1, h2, -⟩
      · rw [e]
        cases y.event? with
        | none => exact ih n
        | some ae => simp only [List.countP_cons, ih n]
      · rw [h1, h2]
        simp only [List.countP_cons, hP, ih n]

/-! ### Happens-before carries over from the projection -/

section hb
variable {reach : ShmemReach} {w : CellWrites}

/-- The counters of the projection's releases and adds are not staged cells. -/
abbrev NoStage (c : Bool) (bank : Nat) (count : Nat → Nat → Nat) (hp : List Occurrence) : Prop :=
  ∀ (k : Nat) (o : Occurrence) (r : Addr) (kd : AccessKind) (m : Mode), hp[k]? = some o → o.access r kd m → kd.writes = Bool.true → ∀ q, r ∉ stageCells c bank count q

theorem ns_release {hp : List Occurrence} (ns : NoStage c bank count hp) {i : Nat} {ae : Agent × Event}
    (hae : (hp[i]? >>= Occurrence.event?) = some ae) {cn : Counter} {m : Mode} (hr : ae.2.releaseOf? = some (cn, m)) :
    ∀ r, cn = .word r → ∀ q, r ∉ stageCells c bank count q := by
  rintro r rfl q
  obtain ⟨o, ho, he⟩ := bind_some hae
  obtain ⟨kd, hk, hw⟩ := release_word hr
  exact ns i o r kd m ho (event_access he hk) hw q

theorem ns_bump {hp : List Occurrence} (ns : NoStage c bank count hp) {i : Nat} {ae : Agent × Event}
    (hae : (hp[i]? >>= Occurrence.event?) = some ae) {b : Bump} (hb : ae.2.bump? = some b) :
    ∀ r, b.counter = .word r → ∀ q, r ∉ stageCells c bank count q := by
  intro r hr q
  obtain ⟨o, ho, he⟩ := bind_some hae
  obtain ⟨kd, m, hk, hw⟩ := bump_word hb hr
  exact ns i o r kd m ho (event_access he hk) hw q

theorem reads_transfer {hw hp : List Occurrence} (h : List.Forall₂ (HistMatch c bank count) hw hp)
    {i j : Nat} {cn : Counter} (ns : ∀ r, cn = .word r → ∀ q, r ∉ stageCells c bank count q)
    (rf : ReadsFrom hp i j cn) : ReadsFrom hw i j cn := by
  refine ⟨rf.1, fun k x hik hkj hx => ?_, rf.2.2⟩
  obtain ⟨y, hy, r⟩ := rel_at' h hx
  exact hm_extends r ns (rf.2.1 k y hik hkj hy)

private theorem counting_transfer {P₁ P₂ : Type} {l₁ : Launch P₁} {l₂ : Launch P₂} (hr : l₁.reach = l₂.reach)
    {hw hp : List Occurrence} (h : List.Forall₂ (HistMatch c bank count) hw hp) (ns : NoStage c bank count hp)
    {p : Addr} {i j : Nat} (e : CountingEdge l₂ hp p i j) : CountingEdge l₁ hw p i j := by
  obtain ⟨a, event, b, cn, amount, m, cmp, n, m', hij, src, bump, dst, hcmp, nb, mid, pairs⟩ := e
  have src' := (evr h src).eq (by
    intro d cmp' n' o he; rw [he] at bump; simp [Event.bump?] at bump)
  obtain ⟨b', dst', hrk, hb'⟩ := (evr h dst).some
  have nsc := ns_bump ns src bump
  refine ⟨a, event, b', cn, amount, m, cmp, n, m', hij, src', bump, dst', hcmp, nb, fun k x hik hkj hx => ?_, ?_⟩
  · obtain ⟨y, hy, r⟩ := rel_at' h hx
    exact hm_onlyAdds r nsc (mid k y hik hkj hy)
  · rw [hr]; exact pairs_at (c' := cn) pairs hrk hb' (Or.inr ⟨cn, cmp, n, rfl⟩)

theorem round_transfer {P₁ P₂ : Type} {l₁ : Launch P₁} {l₂ : Launch P₂} (hr : l₁.reach = l₂.reach)
    (hro : l₁.roster = l₂.roster) (hi : l₁.initialCount = l₂.initialCount)
    {hw hp : List Occurrence} (h : List.Forall₂ (HistMatch c bank count) hw hp)
    {p : Addr} {i j : Nat} (e : RoundEdge l₂ hp p i j) : RoundEdge l₁ hw p i j := by
  obtain ⟨cn, a, b, m, m', members, k, kind, ros, nd, ha, hb, i0, hk, hij, evi, evj, tk, arr, pairs⟩ := e
  have notq : ∀ d cmp n o, Event.wait cn .ge (k * members.length) m' ≠ .wait (.delivered d) cmp n (.shmem o) := by
    intro d cmp n o he; simp only [Event.wait.injEq] at he; rw [he.1] at kind; exact kind
  have evi' := (evr h evi).eq (by intro _ _ _ _ he; cases he)
  have evj' := (evr h evj).eq notq
  have harr : ∀ n who, ((hw.take n).filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨cn, .add, 1, m⟩)) =
      ((hp.take n).filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨cn, .add, 1, m⟩)) := by
    intro n who
    exact countP_take h _ (fun _ _ _ _ _ => by simp [Event.bump?]) n
  refine ⟨cn, a, b, m, m', members, k, kind, by rw [hro]; exact ros, nd, ha, hb, by rw [hi]; exact i0, hk, hij,
    evi', evj', fun x hx ae hae bump hbump hc => ?_, ?_, by rw [hr]; exact pairs⟩
  · obtain ⟨y, hy, r⟩ := rel_mem (List.forall₂_take j h) hx
    rcases hm_event r with e | ⟨a', b', d, cmp, n, o, h1, -, -⟩
    · rw [e] at hae; exact tk y hy ae hae bump hbump hc
    · rw [h1] at hae; cases hae; simp [Event.bump?] at hbump
  · dsimp only at arr ⊢
    simp only [harr]; exact arr

theorem direct_transfer {hw hp : List Occurrence} (h : List.Forall₂ (HistMatch c bank count) hw hp)
    (ns : NoStage c bank count hp) {p : Addr} {i j : Nat}
    (e : DirectHB (projL Bool.true c bank roundCount count reach w) hp p i j) :
    DirectHB (wholeL Bool.true c bank roundCount count reach w) hw p i j := by
  have hro : (wholeL Bool.true c bank roundCount count reach w).roster = (projL Bool.true c bank roundCount count reach w).roster := rfl
  obtain ⟨x, y, hx, hy, hij, hcase⟩ := e
  obtain ⟨x', hx', rx⟩ := rel_at h hx
  obtain ⟨y', hy', ry⟩ := rel_at h hy
  refine ⟨x', y', hx', hy', hij, ?_⟩
  rcases hcase with ⟨a, pa, pb⟩ | round | ⟨a, t, hxe, rfl⟩ | ⟨a, b, cn, m, hxa, hyb, rel, rf, sync⟩ | count |
      ⟨a, t, s, r, n, o, hd, hsr, hr, round⟩ | ⟨a, t, s, q, r, b, o, e, hd, hdst, hcomp, cnt, hqr, hq, hr, hrank, hj, obs, pub⟩
  · left; exact ⟨a, by rw [hm_program rx]; exact pa, by rw [hm_program ry]; exact pb⟩
  · exact Or.inr (Or.inl (round_transfer rfl hro init_eq h round))
  · right; right; left
    refine ⟨a, t, ?_, ?_⟩
    · have hae : (hp[i]? >>= Occurrence.event?) = some (a, .initiate t) := by rw [hx]; exact hxe
      have := (evr h hae).eq (by intro _ _ _ _ he; cases he)
      rw [hx'] at this; exact this
    · cases y' <;> simp only [HistMatch] at ry
      obtain ⟨rfl, rfl, rfl⟩ := ry; rfl
  · right; right; right; left
    have hxa' : (hp[i]? >>= Occurrence.event?) = some a := by rw [hx]; exact hxa
    have hyb' : (hp[j]? >>= Occurrence.event?) = some b := by rw [hy]; exact hyb
    have nsc := ns_release ns hxa' rel
    have ea := (evr h hxa').eq (by
      intro d cmp n o he; rw [he] at rel; simp [Event.releaseOf?] at rel)
    obtain ⟨b', eb, hrk, hb'⟩ := (evr h hyb').some
    rw [hx'] at ea; rw [hy'] at eb
    obtain ⟨cc, mm, mm', r1, r2, pr⟩ := sync
    refine ⟨a, (b', b.2), cn, m, ea, eb, rel, reads_transfer h nsc rf, cc, mm, mm', r1, r2, ?_⟩
    exact pairs_at (c' := cc) pr hrk hb' (Or.inl r2)
  · right; right; right; right; left
    exact counting_transfer rfl h ns count
  · right; right; right; right; right; left
    refine ⟨a, t, s, r, n, o, ?_, hsr, ?_, round_transfer rfl hro init_eq h round⟩
    · rw [hx] at hd; cases hd
      cases x' <;> simp only [HistMatch] at rx
      obtain ⟨rfl, rfl, rfl⟩ := rx; exact hx'
    · exact (evr h hr).eq (by intro _ _ _ _ he; cases he)
  · right; right; right; right; right; right
    obtain ⟨o', ho', hrk, hb'⟩ := (evr h hj).some
    have hd' : hw[i]? = some (.delivered a t s) := by
      rw [hx] at hd; cases hd
      cases x' <;> simp only [HistMatch] at rx
      obtain ⟨rfl, rfl, rfl⟩ := rx; exact hx'
    refine ⟨a, t, s, q, r, b, o', e, hd', hdst, hcomp, counting_transfer rfl h ns cnt, hqr,
      by rw [prog_at h q]; exact hq, by rw [prog_at h r]; exact hr, hrank, ho', ?_, ?_⟩
    · rcases obs with obs | obs
      · exact Or.inl obs
      · exact Or.inr (by rw [hrk]; exact obs)
    · rcases pub with pub | ⟨rel, cn, m, hrel, rr, rf, sync⟩
      · exact Or.inl (counting_transfer rfl h ns pub)
      · right
        have nsc := ns_release ns hrel rr
        have er := (evr h hrel).eq (by
          intro d cmp n o he; rw [he] at rr; simp [Event.releaseOf?] at rr)
        obtain ⟨cc, mm, mm', r1, r2, pr⟩ := sync
        exact ⟨rel, cn, m, er, rr, reads_transfer h nsc rf, cc, mm, mm', r1, r2,
          pairs_at (c' := cc) pr hrk hb' (Or.inl r2)⟩

theorem hb_transfer {hw hp : List Occurrence} (h : List.Forall₂ (HistMatch c bank count) hw hp)
    (ns : NoStage c bank count hp) {p : Addr} {i j : Nat}
    (e : HB (projL Bool.true c bank roundCount count reach w) hp p i j) :
    HB (wholeL Bool.true c bank roundCount count reach w) hw p i j := by
  induction e with
  | single e => exact .single (direct_transfer h ns e)
  | tail _ e ih => exact .tail ih (direct_transfer h ns e)

end hb

/-! ### Races carry over from the whole launch to the projection -/

section race
variable {σ : DistState} {reach : ShmemReach} {w : CellWrites}

theorem host_not_input {d : Fin 2} {q : Route 2} {y : Addr}
    (h : y ∈ HostReturnGrid.hostReadSet (proj c bank roundCount count) d) : ¬ Input q y := by
  rcases h with ⟨s, hs⟩ | ⟨-, s, hs⟩
  · exact dst_not_input (Or.inl hs)
  · exact dst_not_input (Or.inr hs)

/-- In a projection run, no write touches an input cell. -/
theorem proj_write_not_input {init : DistState} {cs : Schedule} {f : Config Nat}
    (run : Run (projL Bool.true c bank roundCount count reach w) ((projL Bool.true c bank roundCount count reach w).initial init) cs f)
    {u : Occurrence} (hu : u ∈ f.history) {r : Addr} {kd : AccessKind} {m : Mode} (hacc : u.access r kd m)
    (hwr : kd.writes = Bool.true) (q : Route 2) : ¬ Input q r := by
  rcases occ_access run hu hacc with hs | ⟨d, hd⟩ | ⟨q', hd⟩ | ⟨rfl, -⟩
  · exact signal_not_input hs q
  · exact host_not_input hd
  · exact dst_not_input hd
  · simp [AccessKind.writes] at hwr

/-- A staging access and any other conflicting access: the staging comes first and happens
before it. -/
theorem staging_first (adm : Admissible c bank roundCount count σ w) {sw : Config WholeLaunch.PC}
    {sp : Config Nat} (hsim : Sim Bool.true c bank roundCount count σ sw sp) {init : DistState} {cs : Schedule}
    (reachP : Run (projL Bool.true c bank roundCount count reach w) ((projL Bool.true c bank roundCount count reach w).initial init) cs sp)
    {s t : Nat} (hst : s ≠ t) {q : Route 2} {rs ws : Set Addr}
    (hs : sw.history[s]? = some (.segment (Delivered.owner q) rs ws)) (hne : rs.Nonempty ∨ ws.Nonempty)
    {p : Addr} {k : AccessKind}
    (hk : (k = .load ∧ Input q p) ∨ (k = .store ∧ p ∈ stageCells c bank count q))
    {y : Occurrence} (hy : sw.history[t]? = some y) {k' : AccessKind} {m' : Mode} (ha : y.access p k' m')
    (hwr : k.writes = Bool.true ∨ k'.writes = Bool.true) :
    s < t ∧ HB (wholeL Bool.true c bank roundCount count reach w) sw.history p s t := by
  obtain ⟨y', hy', ry⟩ := rel_at' hsim.hist hy
  have hyp : y' ∈ sp.history := List.mem_of_getElem? hy'
  rcases hm_access ry ha with ⟨ha', -⟩ | ⟨q', rs', ws', rfl, hne', hk'⟩
  · rcases hk with ⟨rfl, hin⟩ | ⟨rfl, hst'⟩
    · simp only [AccessKind.writes, false_or, Bool.false_eq_true] at hwr
      exact absurd hin (proj_write_not_input reachP hyp ha' hwr q)
    · obtain ⟨rfl, tt, st, rfl, htx⟩ := proj_stage_access adm.fits reachP hyp ha' hst'
      obtain ⟨lt, prog, x, hx, hxa, hxe⟩ := (StartInv.initial _ init |>.run reachP).2 t _ tt st hy'
      have hxmem : Occurrence.issued prog x ∈ sp.history := List.mem_of_getElem? hx
      obtain ⟨q'', hprog, hxa', -⟩ := plan_initiate (issued_mem_plan reachP hxmem) hxe
      have hprog' : prog = Delivered.owner q := by rw [hprog, ← hxa', hxa]
      subst hprog'
      obtain ⟨xw, hxw, rx⟩ := rel_at hsim.hist hx
      have hxw' : xw = .issued (Delivered.owner q) x := by
        cases xw <;> simp only [HistMatch] at rx
        obtain ⟨rfl, rfl | ⟨e, -, -, d, cmp, n, o, wt⟩⟩ := rx
        · rfl
        · rw [e, hxe] at wt; cases wt
      subst hxw'
      have hyw : y = .delivered (Delivered.owner q) tt st := by
        cases y <;> simp only [HistMatch] at ry
        obtain ⟨rfl, rfl, rfl⟩ := ry; rfl
      subst hyw
      have hsst : s < st := by
        rcases Nat.lt_or_ge st s with h | h
        · exact ((hsim.order q s rs ws hs hne st h _ hxw) rfl).elim
        · rcases Nat.eq_or_lt_of_le h with h | h
          · subst h; rw [hs] at hxw; cases hxw
          · exact h
      refine ⟨by omega, .tail (.single ⟨_, _, hs, hxw, hsst, Or.inl ⟨Delivered.owner q, rfl, rfl⟩⟩) ?_⟩
      exact ⟨_, _, hxw, hy, lt, Or.inr (Or.inr (Or.inl ⟨Delivered.owner q, tt, by simp [Occurrence.event?, hxa, hxe], rfl⟩))⟩
  · exfalso
    by_cases e : q' = q
    · subst e
      rcases Nat.lt_or_ge s t with h | h
      · exact hsim.order _ t rs' ws' hy hne' s h _ hs rfl
      · exact hsim.order _ s rs ws hs hne t (by omega) _ hy rfl
    · rcases hk with ⟨rfl, hin⟩ | ⟨rfl, hst'⟩ <;> rcases hk' with ⟨rfl, hin'⟩ | ⟨rfl, hst''⟩
      · simp [AccessKind.writes] at hwr
      · exact stage_not_input hst'' hin
      · exact stage_not_input hst' hin'
      · exact stageCells_disjoint c bank roundCount count adm.fits e hst'' hst'

/-- **Races carry over.** A race in a whole history is a race in the related projection history. -/
theorem race_transfer (adm : Admissible c bank roundCount count σ w) {sw : Config WholeLaunch.PC}
    {sp : Config Nat} (hsim : Sim Bool.true c bank roundCount count σ sw sp) {init : DistState} {cs : Schedule}
    (reachP : Run (projL Bool.true c bank roundCount count reach w) ((projL Bool.true c bank roundCount count reach w).initial init) cs sp)
    (hrace : DataRace (wholeL Bool.true c bank roundCount count reach w) sw.history) :
    DataRace (projL Bool.true c bank roundCount count reach w) sp.history := by
  obtain ⟨i, j, x, y, p, k, k', m, m', hij, hx, hy, ax, ay, hwr, hat, hnhb⟩ := hrace
  have ns : NoStage c bank count sp.history := fun k o r kd m ho ha hw q hr =>
    absurd hw (by rw [(proj_stage_access adm.fits reachP (List.mem_of_getElem? ho) ha hr).1]; simp [AccessKind.writes])
  obtain ⟨x', hx', rx⟩ := rel_at' hsim.hist hx
  obtain ⟨y', hy', ry⟩ := rel_at' hsim.hist hy
  rcases hm_access rx ax with ⟨ax', ox⟩ | ⟨q, rs, ws, rfl, hne, hk⟩
  · rcases hm_access ry ay with ⟨ay', oy⟩ | ⟨q, rs, ws, rfl, hne, hk⟩
    · refine ⟨i, j, x', y', p, k, k', m, m', hij, hx', hy', ax', ay', hwr, by rw [← ox, ← oy]; exact hat, ?_⟩
      exact fun hb => hnhb (hb_transfer hsim.hist ns hb)
    · obtain ⟨lt, -⟩ := staging_first adm hsim reachP (Nat.ne_of_gt hij) hy hne hk hx ax hwr.symm
      omega
  · obtain ⟨-, hb⟩ := staging_first adm hsim reachP (Nat.ne_of_lt hij) hx hne hk hy ay hwr
    exact absurd hb hnhb

end race

/-! ### Faults carry over from the whole launch to the projection -/

section fault
variable {σ : DistState} {reach : ShmemReach} {w : CellWrites}

/-- A blocked group of one carries over from the projection to the whole launch. -/
theorem blocked_transfer {sw : Config WholeLaunch.PC} {sp : Config Nat} (hsim : Sim Bool.true c bank roundCount count σ sw sp)
    {a : Agent} {x y : Emission}
    (hxy : x = y ∨ (x.event = y.event ∧ x.data = y.data ∧ x.event.accesses = [] ∧
      ∃ cn cmp n m, x.event = .wait cn cmp n m))
    (hown : x.actor.within a ↔ y.actor.within a) (hag : ∀ z ∈ fireAddrs y, sw.mem.cell z = sp.mem.cell z)
    (hb : (∀ z ∈ [y], z.actor.within a) ∧ BlockedGroup (projL Bool.true c bank roundCount count reach w) a sp.toMachine [y]) :
    (∀ z ∈ [x], z.actor.within a) ∧ BlockedGroup (wholeL Bool.true c bank roundCount count reach w) a sw.toMachine [x] := by
  obtain ⟨hwy, pre, z, post, mid, vs, he, g, bm⟩ := hb
  obtain ⟨rfl, hzy, rfl⟩ : pre = [] ∧ z = y ∧ post = [] := by
    rcases pre with _ | ⟨p, rest⟩
    · simp only [List.nil_append, List.cons.injEq] at he; exact ⟨rfl, he.1.symm, he.2.symm⟩
    · simp at he
  subst z
  cases g
  refine ⟨fun z hz => ?_, [], x, [], sw.toMachine, [], rfl, .nil _, ?_⟩
  · rw [List.mem_singleton.mp hz]; exact hown.mpr (hwy y (List.mem_singleton_self y))
  obtain ⟨acc, avail, blk⟩ := bm
  have cnt : ∀ cn, (∀ p, cn = .word p → p ∈ fireAddrs y) →
      sw.count? (wholeL Bool.true c bank roundCount count reach w).initialCount cn =
      sp.count? (projL Bool.true c bank roundCount count reach w).initialCount cn := by
    intro cn hcn
    rw [init_eq]; exact count_congr hsim.mach.trace _ (fun p hp => hag p (hcn p hp))
  rcases hxy with rfl | ⟨e, d, hacc, cn, cmp, n, m, hw⟩
  · refine ⟨acc, fun k p m h => by rw [hsim.mach.inFlight]; exact avail k p m h, ?_⟩
    rcases blk with pf | ⟨cn, cmp, n, m, actual, hd, hev, hc, hn⟩
    · exact Or.inl ((hsim.mach.pendingFence x).mpr pf)
    · refine Or.inr ⟨cn, cmp, n, m, actual, hd, hev, ?_, hn⟩
      rw [cnt cn (fun p hp => by subst hp; simp [fireAddrs, hev])]; exact hc
  · refine ⟨fun k p m h => (by rw [hacc] at h; cases h), fun k p m h => (by rw [hacc] at h; cases h), ?_⟩
    rcases blk with pf | ⟨cn', cmp', n', m', actual, hd, hev, hc, hn⟩
    · exfalso
      rcases pf with ⟨_, _, _, _, _, _, _, _, _, _, _, hb, _⟩ | ⟨⟨_, _, hb⟩, _⟩
      · rw [← e, hw] at hb; cases hb
      · rw [← e, hw] at hb; cases hb
    · refine Or.inr ⟨cn', cmp', n', m', actual, by rw [d]; exact hd, by rw [e]; exact hev, ?_, hn⟩
      rw [cnt cn' (fun p hp => by subst hp; rw [e, hev] at hacc; simp [Event.accesses] at hacc)]; exact hc

theorem running_eq {sw : Config WholeLaunch.PC} {sp : Config Nat} (hsim : Sim Bool.true c bank roundCount count σ sw sp) :
    sw.Running = sp.Running := by
  funext cc tt
  simp only [Config.Running, ne_eq, hsim.pc_none]

/-- **Faults carry over.** A fault of a whole configuration is a fault of the related projection
configuration. -/
theorem fault_transfer (adm : Admissible c bank roundCount count σ w) {sw : Config WholeLaunch.PC}
    {sp : Config Nat} (hsim : Sim Bool.true c bank roundCount count σ sw sp) {init : DistState} {cs : Schedule}
    (reachP : Run (projL Bool.true c bank roundCount count reach w) ((projL Bool.true c bank roundCount count reach w).initial init) cs sp)
    (hf : Fault (wholeL Bool.true c bank roundCount count reach w) sw) : Fault (projL Bool.true c bank roundCount count reach w) sp := by
  rcases hf with ⟨a, cur, hpc, hno, hm⟩ | ⟨o, ho, hpf⟩
  · have hno' : ¬ ∃ next, step (projL Bool.true c bank roundCount count reach w) sp (.agent a) next := by
      rintro ⟨next, st⟩
      obtain ⟨sw', st', -⟩ := step_bwd adm hsim reachP st
      exact hno ⟨sw', st'⟩
    left
    rcases agent_cases a with ⟨q, rfl⟩ | ⟨d, rfl⟩ | ⟨h₁, h₂⟩
    · cases cur with
      | ready pc =>
        obtain ⟨i, hp⟩ := (hsim.cta q).ready_p hpc
        exact ⟨_, _, hp, hno', trivial⟩
      | waiting x t k =>
        obtain ⟨rfl, y, kp, hp⟩ := (hsim.cta q).waiting_p hpc
        refine ⟨_, _, hp, hno', fun hb => hm ?_⟩
        have hc := hsim.cta q
        rw [hpc, hp] at hc
        cases hc with
        | fire rest plan hy hmt =>
          obtain ⟨hown, hag, -, -⟩ := cta_fire_facts adm hsim hp hy hmt
          exact blocked_transfer hsim hmt.events hown hag hb
        | quietFire rest plan hy hmt =>
          obtain ⟨hown, hag, -, -⟩ := cta_fire_facts adm hsim hp hy hmt
          exact blocked_transfer hsim hmt.events hown hag hb
        | exitFire plan =>
          obtain ⟨hy, -⟩ := drop_head plan
          obtain ⟨hown, hag, -, -⟩ := cta_fire_facts adm hsim hp hy (Or.inl rfl)
          exact blocked_transfer hsim (Or.inl rfl) hown hag hb
    · cases cur with
      | ready pc =>
        obtain ⟨n, -, hp⟩ := (hsim.host d).ready_p hpc
        exact ⟨_, _, hp, hno', trivial⟩
      | waiting x t k =>
        obtain ⟨n, rfl, he, -, hp⟩ := (hsim.host d).waiting_p hpc
        refine ⟨_, _, hp, hno', fun hb => hm ?_⟩
        obtain ⟨hag, -, -⟩ := host_fire_facts hsim he
        exact blocked_transfer hsim (Or.inl rfl) Iff.rfl hag hb
    · exact absurd hpc (by rw [(hsim.other _ h₁ h₂).1]; simp)
  · right
    have ho' : o ∈ sp.pending := by rw [← hsim.mach.pend]; exact ho
    refine ⟨o, ho', ?_⟩
    obtain ⟨q, -, htx, -⟩ := proj_pending reachP ho'
    obtain ⟨-, hcomp⟩ := tx_facts htx
    rcases hpf with h | ⟨k, p, m, hk, hl⟩ | ⟨b, hb, hop, hn⟩ | h
    · exact Or.inl h
    · exact Or.inr (Or.inl ⟨k, p, m, hk, by rw [← running_eq hsim]; exact hl⟩)
    · refine Or.inr (Or.inr (Or.inl ⟨b, hb, hop, ?_⟩))
      rw [hcomp] at hb
      obtain rfl := (Option.some.inj hb).symm
      rw [← init_eq, ← count_congr hsim.mach.trace _ (fun p h => by cases h)]; exact hn
    · exact Or.inr (Or.inr (Or.inr h))

end fault

/-! ### The whole launch -/

section whole
variable {σ : DistState} {reach : ShmemReach} {w : CellWrites}

theorem projH : 0 < (proj c bank roundCount count).H := by show 0 < 128; decide

/-- **Race freedom of the whole launch.** -/
theorem whole_drf (adm : Admissible c bank roundCount count σ w) (reach : ShmemReach)
    (hfresh : HostReturnGrid.FreshSignals (proj c bank roundCount count) σ)
    (hjoin0 : HostReturnGrid.InitializedJoinWords 2 σ)
    (stream : Fin 2 → CurrentStreamOrder.StreamId) (launchAt readAt : Fin 2 → Nat)
    (orders : ∀ d : Fin 2,
      Assumption.same_rank_current_stream_order (HostReturnGrid.joinUse c d (stream d) (launchAt d) (readAt d))) :
    DRF (wholeL Bool.true c bank roundCount count reach w) σ := by
  intro cs sw run hrace
  obtain ⟨sp, runP, hsim, -⟩ := whole_matched adm reach run
  exact HostReturnGrid.drf (proj c bank roundCount count) rfl adm.fits projH reach w (stage c bank count σ)
    (stage_fresh c bank roundCount count σ hfresh) (stage_join c bank count σ hjoin0) stream launchAt readAt orders
    cs sp runP (race_transfer adm hsim runP hrace)

/-- **Fault freedom of the whole launch.** -/
theorem whole_no_fault (adm : Admissible c bank roundCount count σ w) (reach : ShmemReach)
    (hinit : (proj c bank roundCount count).InitializedSignals σ)
    (hfresh : HostReturnGrid.FreshSignals (proj c bank roundCount count) σ)
    (hjoin0 : HostReturnGrid.InitializedJoinWords 2 σ) :
    ∀ cs f, Run (wholeL Bool.true c bank roundCount count reach w) ((wholeL Bool.true c bank roundCount count reach w).initial σ) cs f →
      ¬ Fault (wholeL Bool.true c bank roundCount count reach w) f := by
  intro cs sw run hf
  obtain ⟨sp, runP, hsim, -⟩ := whole_matched adm reach run
  exact HostReturnGrid.no_fault (proj c bank roundCount count) rfl adm.fits projH reach w (stage c bank count σ)
    (stage_signals c bank roundCount count σ hinit) (stage_fresh c bank roundCount count σ hfresh)
    (stage_join c bank count σ hjoin0) cs sp runP (fault_transfer adm hsim runP hf)

/-- **Every prefix of the whole launch extends to completion.** -/
theorem whole_can_complete (adm : Admissible c bank roundCount count σ w) (reach : ShmemReach)
    (hjoin0 : HostReturnGrid.InitializedJoinWords 2 σ) :
    CanCompleteFromEveryPrefix (wholeL Bool.true c bank roundCount count reach w) σ := by
  intro cs sw run
  obtain ⟨sp, runP, hsim, -⟩ := whole_matched adm reach run
  obtain ⟨rest, g, rg, done⟩ := HostReturnGrid.can_complete_from_every_prefix (proj c bank roundCount count)
    adm.fits projH reach w (stage c bank count σ) (stage_join c bank count σ hjoin0) cs sp runP
  obtain ⟨sw', rw', hsim'⟩ := run_bwd adm rg hsim runP
  exact ⟨rest, sw', rw', hsim'.complete_iff.mpr done⟩

/-- **A race-free completing run of the whole launch exists.** -/
theorem whole_completes (adm : Admissible c bank roundCount count σ w) (reach : ShmemReach)
    (hfresh : HostReturnGrid.FreshSignals (proj c bank roundCount count) σ)
    (hjoin0 : HostReturnGrid.InitializedJoinWords 2 σ)
    (stream : Fin 2 → CurrentStreamOrder.StreamId) (launchAt readAt : Fin 2 → Nat)
    (orders : ∀ d : Fin 2,
      Assumption.same_rank_current_stream_order (HostReturnGrid.joinUse c d (stream d) (launchAt d) (readAt d))) :
    Completes (wholeL Bool.true c bank roundCount count reach w) σ := by
  obtain ⟨cs, sp, runP, done, norace⟩ := HostReturnGrid.completes (proj c bank roundCount count) rfl adm.fits projH
    reach w (stage c bank count σ) (stage_fresh c bank roundCount count σ hfresh) (stage_join c bank count σ hjoin0)
    stream launchAt readAt orders
  obtain ⟨sw, run, hsim, hc, -⟩ := proj_matched adm reach runP
  exact ⟨cs, sw, run, hc.mpr done, fun hr => norace (race_transfer adm hsim runP hr)⟩

theorem rel_mem' {α β : Type} {R : α → β → Prop} {l₁ : List α} {l₂ : List β} (h : List.Forall₂ R l₁ l₂)
    {y : β} (hy : y ∈ l₂) : ∃ x ∈ l₁, R x y := by
  obtain ⟨i, hi⟩ := List.getElem?_of_mem hy
  obtain ⟨x, hx, r⟩ := rel_at h hi
  exact ⟨x, List.mem_of_getElem? hx, r⟩

/-- A completed whole run, read off the related completed projection run: the same host read
segments and the same cells. -/
theorem whole_completed (adm : Admissible c bank roundCount count σ w) (reach : ShmemReach) {cs : Schedule}
    {sw : Config WholeLaunch.PC}
    (run : Run (wholeL Bool.true c bank roundCount count reach w) ((wholeL Bool.true c bank roundCount count reach w).initial σ) cs sw)
    (done : Complete sw) :
    ∃ sp, Run (projL Bool.true c bank roundCount count reach w)
        ((projL Bool.true c bank roundCount count reach w).initial (stage c bank count σ)) cs sp ∧ Complete sp ∧
      sw.mem.cell = sp.mem.cell ∧
      ∀ (d : Fin 2) (S : Set Addr), Occurrence.segment (HostReturnGrid.hostActor d) S ∅ ∈ sp.history →
        Occurrence.segment (HostReturnGrid.hostActor d) S ∅ ∈ sw.history := by
  obtain ⟨sp, runP, hsim, hc, hcell⟩ := whole_matched adm reach run
  refine ⟨sp, runP, hc.mp done, hcell done, fun d S hS => ?_⟩
  obtain ⟨x, hx, r⟩ := rel_mem' hsim.hist hS
  cases x <;> simp only [HistMatch] at r
  obtain ⟨rfl, ⟨rfl, rfl⟩ | ⟨q, e, -⟩⟩ := r
  · exact hx
  · exact absurd e (HostReturnGrid.hostActor_ne_owner d q)

theorem tensor_congr {H : Nat} {m₁ m₂ : DistState} (h : m₁.cell = m₂.cell) (r : VeriTile.Triton.RegionName) :
    Delivered.tensor (n := 2) (H := H) m₁ r = Delivered.tensor m₂ r := by
  unfold Delivered.tensor; rw [h]

theorem headerRead_congr {m₁ m₂ : DistState} (h : m₁.cell = m₂.cell) :
    Delivered.headerRead m₁ = Delivered.headerRead m₂ := by
  unfold Delivered.headerRead; rw [h]

/-- **Dispatch result of the whole launch.** Every completed run of the whole dispatch launch
executes each rank's host read and yields the S7 result relative to the staged send buffer. -/
theorem whole_dispatch_spec (adm : Admissible Bool.false bank roundCount count σ w) (reach : ShmemReach)
    {cs : Schedule} {sw : Config WholeLaunch.PC}
    (run : Run (wholeL Bool.true Bool.false bank roundCount count reach w) ((wholeL Bool.true Bool.false bank roundCount count reach w).initial σ) cs sw)
    (done : Complete sw) :
    (∀ d : Fin 2, Occurrence.segment (HostReturnGrid.hostActor d)
      (HostReturnGrid.hostReadSet (proj Bool.false bank roundCount count) d) ∅ ∈ sw.history) ∧
    AllToAllV (HostLayout.compact 2 1 count)
      (Delivered.tensor (H := 128) (stage Bool.false bank count σ) "src")
      (HostLayout.hostPacked 1 4 bank (Delivered.headerRead sw.mem) (Delivered.tensor sw.mem "dst")) := by
  obtain ⟨sp, runP, donep, hcell, hseg⟩ := whole_completed adm reach run done
  obtain ⟨segs, spec⟩ := HostReturnGrid.completed_dispatch_s7 (proj Bool.false bank roundCount count) rfl adm.fits
    projH reach w (stage Bool.false bank count σ) (stage_header bank roundCount count adm.fits σ) runP donep
  refine ⟨fun d => hseg d _ (segs d), ?_⟩
  rw [headerRead_congr hcell, tensor_congr hcell]
  exact spec

/-- **Combine result of the whole launch.** Given a completed run of the whole dispatch launch,
every completed run of the whole combine launch executes each rank's host read and yields the
transposed S7 result read from the dispatch's delivered headers, relative to the combine's
staged send buffer. -/
theorem whole_combine_spec {rcD rcC : Nat} {σD σC : DistState} {wD wC : CellWrites}
    (admD : Admissible Bool.false bank rcD count σD wD) (admC : Admissible Bool.true bank rcC count σC wC)
    (reachD reachC : ShmemReach) {csD csC : Schedule} {fD fC : Config WholeLaunch.PC}
    (runD : Run (wholeL Bool.true Bool.false bank rcD count reachD wD) ((wholeL Bool.true Bool.false bank rcD count reachD wD).initial σD) csD fD)
    (doneD : Complete fD)
    (runC : Run (wholeL Bool.true Bool.true bank rcC count reachC wC) ((wholeL Bool.true Bool.true bank rcC count reachC wC).initial σC) csC fC)
    (doneC : Complete fC) :
    (∀ d : Fin 2, Occurrence.segment (HostReturnGrid.hostActor d)
      (HostReturnGrid.hostReadSet (proj Bool.true bank rcC count) d) ∅ ∈ fC.history) ∧
    let L := HostLayout.combine 2 1 bank (Delivered.headerRead fD.mem)
    L = (HostLayout.compact 2 1 count).transpose ∧
    AllToAllV L
      (HostLayout.hostPacked 1 4 bank (Delivered.headerRead fD.mem)
        (Delivered.tensor (H := 128) (stage Bool.true bank count σC) "src"))
      (Delivered.tensor (H := 128) fC.mem "dst") := by
  obtain ⟨spD, runPD, donePD, hcellD, -⟩ := whole_completed admD reachD runD doneD
  obtain ⟨spC, runPC, donePC, hcellC, hsegC⟩ := whole_completed admC reachC runC doneC
  obtain ⟨segs, spec⟩ := HostReturnGrid.completed_combine_s7 (proj Bool.false bank rcD count)
    (proj Bool.true bank rcC count) rfl rfl rfl rfl rfl rfl rfl rfl (by show 0 < 1; decide) admD.fits projH reachD reachC wD wC
    (stage Bool.false bank count σD) (stage Bool.true bank count σC) (stage_header bank rcD count admD.fits σD)
    runPD donePD runPC donePC
  refine ⟨fun d => hsegC d _ (segs d), ?_⟩
  dsimp only at spec ⊢
  rw [headerRead_congr hcellD, tensor_congr hcellC]
  exact spec

end whole

#axiomsClean StartInv.run
#axiomsClean hb_transfer
#axiomsClean race_transfer
#axiomsClean blocked_transfer
#axiomsClean fault_transfer
#axiomsClean whole_drf
#axiomsClean whole_no_fault
#axiomsClean whole_can_complete
#axiomsClean whole_completes
#axiomsClean whole_completed
#axiomsClean whole_dispatch_spec
#axiomsClean whole_combine_spec
#print_trust_assumptions whole_drf
#print_trust_assumptions whole_no_fault
#print_trust_assumptions whole_can_complete
#print_trust_assumptions whole_completes
#print_trust_assumptions whole_dispatch_spec
#print_trust_assumptions whole_combine_spec

end
end VeriTile.Bench.T04.WholeCorrect
