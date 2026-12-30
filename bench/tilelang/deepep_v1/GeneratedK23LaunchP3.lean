import bench.tilelang.deepep_v1.GeneratedK23LaunchP2

/-! # #2597 K23: `GeneratedK23Launch`, part 3 of 4

Round 84 split (600 s guard): whole sections of `GeneratedK23Launch` moved here unchanged.
Import `bench.tilelang.deepep_v1.GeneratedK23Launch` for all of it. -/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap

/-! ## Round 21: the cursor invariant along every run (#2985 P17b)

`hinv` of `genK23_cta0_rosters5Y_init` (`K23NTInv` at every reachable ready cursor) holds along
every run from the start invariant (`genK23_start_inv`), through `Unroll.walk_rest`,
`Unroll.cutIn_todo`, `Unroll.walk_keeps_stores` and `Unroll.cutIn_names`, under one syntactic
obligation: the site a reachable walk stops at is a `namesCut` site (not `T.atom_add` and not
`T.put_warp`; `K23SiteNames`). The start code has no such statement at any depth
(`k23StartTodo_namesCut`, by `decide`); that every continuation keeps this is a code-shape fact
the P17b lemmas do not state (they track the store names only). -/

/-- Round 21. **The site obligation** (named, syntactic): at every reachable ready cursor of every
thread, the site at which the walk stops is a `namesCut` site. -/
def K23SiteNames (plan : Ops.FillPlan) (N E C T : Nat) (l : Dist.Launch (Except String Cursor)) : Prop :=
  ∀ r bx tx, r < N → bx < N + 1 → tx < 128 → ∀ (p : Cursor) σ fr,
    PCReach l (genAgent r bx tx) (.ready (.ok p)) →
    (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) = .ok fr →
    ∀ s ss, (Nested.resume p fr.2).rest = s :: ss → s.namesCut = Bool.true

/-- Round 21. The start code contains no `T.atom_add` and no `T.put_warp`, at any depth. -/
theorem k23StartTodo_namesCut (N E C A T r tx : Nat) :
    Macro.anyNestedList (fun s => !s.namesCut) (k23StartTodo N E C A T r tx) = Bool.false := by
  have e : Macro.anyNestedList (fun s => !s.namesCut) (k23StartTodo N E C A T r tx) =
      Macro.anyNestedList (fun s => !s.namesCut) (k23StartTodo 0 0 0 0 0 0 0) := rfl
  rw [e]
  decide +kernel

/-- CANDIDATE (round 21). **One program step keeps the cursor invariant**, at a cursor whose walk
stops at a `namesCut` site: every continuation stores only to names in `L` (`walk_rest`,
`cutIn_todo`), bound to buffers outside the `num_tokens_*` regions (`walk_keeps_stores`,
`cutIn_names`). -/
theorem genK23_next_inv (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {L : List Name} {p : Cursor}
    (σ : DistState) (hi : K23NTInv L p)
    (hsite : ∀ fr, (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) = .ok fr →
      ∀ s ss, (Nested.resume p fr.2).rest = s :: ss → s.namesCut = Bool.true) :
    Cursor.Conts (K23NTInv L) ((Unroll.program (genArgs N E C T r bx tx).worker
      (genArgs N E C T r bx tx).signalRegion (genLib plan N E C T r bx tx)).next (.ok p) σ) := by
  show Cursor.Conts _ (((Unroll.walk _ _ p _).run (p.frame σ) >>= fun fr =>
      Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
  cases hr : (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) with
  | error e => trivial
  | ok fr =>
    have hs : StoreHome L NotNT fr.1.names :=
      Unroll.walk_keeps_stores notNT_baseClosed notNT_local
        (threadLibraryAt_contractsStore notNT_baseClosed _ _ _ _ plan) _ p hi.1 hi.2 hr
    show Cursor.Conts _ ((Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
    cases hc : Unroll.cutIn (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (Nested.resume p fr.2) fr.1 with
    | error e => trivial
    | ok n =>
      have ht := Unroll.cutIn_todo (Unroll.walk_rest _ p hi.1 (p.frame σ) fr.1 fr.2 hr) hc
      have hn := Unroll.cutIn_names (hsite fr hr) hc
      cases n with
      | finish => trivial
      | emitGroup h t k => exact fun vs q hq => ⟨ht vs q hq, (hn vs q hq).storeHome hs⟩

/-- Round 21. The cursor invariant at a reachable program state: at a ready cursor, and at every
continuation of a waiting group. -/
def K23CurNT (L : List Name) : VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | .ready pc => ∀ p, pc = .ok p → K23NTInv L p
  | .waiting _ _ k => ∀ vs p, k vs = .ok p → K23NTInv L p

/-- CANDIDATE (round 21). **The cursor invariant at every reachable program state** of every
thread of every CTA, under the site obligation. -/
theorem genK23_reach_inv (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit)
    (hsite : K23SiteNames plan N E C T (genK23Launch plan env σ₀ N E C A T))
    {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128)
    {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (h : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) c) : K23CurNT k23StartNames c := by
  induction h with
  | start h => intro p hp; subst hp; exact genK23_start_inv plan env σ₀ hN hr hbx htx h
  | @next pc σ c hpc hc ih =>
    rw [genK23_program plan env σ₀ hr hbx htx] at hc
    cases pc with
    | error e =>
      change Next.cursor (Next.finish : Next (Except String Cursor)) = some c at hc
      cases hc
    | ok p =>
      have hg := genK23_next_inv plan N E C T r bx tx σ (ih p rfl)
        (fun fr hw => hsite r bx tx hr hbx htx p σ fr hpc hw)
      revert hc hg
      generalize (Unroll.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (genLib plan N E C T r bx tx)).next (.ok p) σ = n
      intro hc hg
      cases n with
      | finish => cases hc
      | emitGroup h t k =>
        cases hc
        exact hg
  | fire _ _ ih => exact fun p hp => ih _ _ hp

/-- CANDIDATE (round 21). **`hinv` discharged under the site obligation**: `K23NTInv` with the
start code's store names holds at every reachable ready cursor. -/
theorem genK23_hinv_of_sites (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit)
    (hsite : K23SiteNames plan N E C T (genK23Launch plan env σ₀ N E C A T)) :
    ∀ a p, PCReach (genK23Launch plan env σ₀ N E C A T) a (.ready (.ok p)) → K23NTInv k23StartNames p := by
  intro a p h
  obtain ⟨pc0, hs⟩ := pcReach_started h
  obtain ⟨r, bx, tx, hr, hbx, htx, rfl⟩ := genK23_start_some hs
  exact genK23_reach_inv plan env σ₀ hN hsite hr hbx htx h p rfl

/-- CANDIDATE (round 21). **The segment obligation `K23SegNT` under the site obligation.** -/
theorem genK23_segNT_of_sites (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit)
    (hsite : K23SiteNames plan N E C T (genK23Launch plan env σ₀ N E C A T)) :
    K23SegNT (genK23Launch plan env σ₀ N E C A T) :=
  genK23_segNT_of_inv plan env σ₀ (genK23_hinv_of_sites plan env σ₀ hN hsite)

/-! ## Round 21: the per-position walk premise (removes `h107`)

`UWalkYP` is `UWalkY` whose premise also sees the entry's position, as the length of the trace
after the entry. `K23SegPreN` reads part 3 (`K23SumsInt`) at the `DD:87` arrival only: there more
than `|k23Seg99| + 1` entries follow, and at the `DD:107` arrival (`k23Arr_at107`) fewer do. So the
`DD:107` piece `h107` of round 20 is not needed. The walk pieces are restated from round 17 with
the premise `K23SegPreN`; round 17's theorems are kept. -/

/-- Round 21. **The per-entry memory premise with the entry's position** (CANDIDATE, named). As
`K23SegPre`, but part 3 is read only where more than `|k23Seg99| + 1` entries follow the
arrival, so at the `DD:87` arrival and the patched `74` arrival, not at the `DD:107` arrival. -/
def K23SegPreN (N E A r tx n : Nat) (y : Agent × Event) (σ : DistState) : Prop :=
  (y = (genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ .plain) → tx < N →
     ∃ z, (σ.cell ⟨.global r, ⟨"num_tokens_per_rank"⟩, tx⟩).readAs .int = some z) ∧
  (∀ v < E / N, y = st68Tr N E r tx v → tx < N →
     ∃ z, (σ.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N) + v⟩).readAs .int = some z ∧
       -2^31 < (Int32.ofInt z).toInt) ∧
  (y = (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2) → (k23Seg99 N r tx).length + 1 < n →
     K23SumsInt N E A r tx σ)

/-- Round 21. `K23SegPreN` is weaker than `K23SegPre`, at every position. -/
theorem k23SegPreN_of_pre {N E A r tx n : Nat} {y : Agent × Event} {σ : DistState}
    (h : K23SegPre N E A r tx y σ) : K23SegPreN N E A r tx n y σ :=
  ⟨h.1, h.2.1, fun e _ => h.2.2 e⟩

/-- Round 21. The patched `72` and `105` acquire loads need no premise. -/
theorem k23SegPreN_ld72 (N E A r tx i n : Nat) (σ : DistState) :
    K23SegPreN N E A r tx n (genAgent r 0 tx, ld72Ev r i) σ :=
  ⟨fun h => by simp [ld72Ev] at h, fun _ _ h => by simp [ld72Ev, st68Tr] at h,
   fun h => by simp [ld72Ev, SyncCut.half] at h⟩

/-- Round 21. A nonempty extension is longer than `k23Seg99`. -/
theorem k23_len99 (N r tx : Nat) {z : Trace} (hz : z ≠ []) :
    (k23Seg99 N r tx).length < (k23Seg99 N r tx ++ z).length := by
  rw [List.length_append]
  have := List.length_pos_of_ne_nil hz
  omega

/-- Round 21 (positional copy of round 17). **A walk of one agent's own events with a premise per entry and position.** As
`UWalkY`, but the premise `G n y` also sees `n`, the number of entries after `y`. The
memory premise `G n y` of the head entry `y` is read only at the memory where the segment before `y`
runs; a stop finishes at every memory. -/
inductive UWalkYP {P : Type} (l : Launch P) (a : Agent) (G : Nat → Agent × Event → DistState → Prop) : P → Trace → Prop
  | nil (pc : P) : UWalkYP l a G pc []
  | cons {pc : P} {y : Agent × Event} {tr : Trace} (hni : ∀ t, y.2 ≠ .initiate t)
      (h : ∀ σ, G tr.length y σ → ∃ e k, (l.program a).next pc σ = .emitGroup e [] k ∧ e.actor = a ∧
        (e.actor, e.event) = y)
      (tail : ∀ σ e k vs, G tr.length y σ → (l.program a).next pc σ = .emitGroup e [] k → UWalkYP l a G (k vs) tr) :
      UWalkYP l a G pc (y :: tr)
  | stop {pc : P} {tr : Trace} (hf : ∀ σ, (l.program a).next pc σ = .finish) : UWalkYP l a G pc tr

/-- Round 21 (positional copy of round 17). A walk that needs no memory premise is a walk under any per-entry premise. -/
theorem UWalk.toYP {P : Type} {l : Launch P} {a : Agent} {G : Nat → Agent × Event → DistState → Prop}
    {pc : P} {tr : Trace} (w : UWalk l a (fun _ => True) pc tr) : UWalkYP l a G pc tr := by
  induction w with
  | nil pc => exact .nil pc
  | cons hni h _ ih => exact .cons hni (fun σ _ => h σ trivial) (fun σ e k vs _ hn => ih σ e k vs trivial hn)
  | stop hf => exact .stop fun σ => hf σ trivial

/-- Round 21 (positional copy of round 17). The link invariant of `Run.k23_ownWalkYP`. -/
def LinkInvYP {P : Type} (l : Launch P) (a : Agent) (G : Nat → Agent × Event → DistState → Prop) (tr : Trace) (c : Config P) : Prop :=
  (∀ b, c.pc b ≠ none → (l.start b).isSome) ∧
  (l.start a = none → c.pc a = none ∧ ownOf a c.trace = [] ∧ ∀ o ∈ c.pending, o.owner ≠ a) ∧
  (tr <+: ownOf a c.trace ∨
    ∃ done y rest, tr = done ++ y :: rest ∧ ownOf a c.trace = done ∧ (∀ o ∈ c.pending, o.owner ≠ a) ∧
      ((∃ pc, c.pc a = some (.ready pc) ∧ UWalkYP l a G pc (y :: rest)) ∨
       (∃ h k, c.pc a = some (.waiting h [] k) ∧ h.actor = a ∧ (h.actor, h.event) = y ∧
          (∀ t, y.2 ≠ .initiate t) ∧ ∀ vs, UWalkYP l a G (k vs) rest) ∨ c.pc a = none))

theorem LinkInvYP.step {P : Type} {l : Launch P} {a : Agent} {G : Nat → Agent × Event → DistState → Prop} {tr : Trace}
    (hthr : ∀ b, (l.start b).isSome → ∃ c g t, b = .thread c g t)
    {s u : Config P} {ch : Choice} (inv : LinkInvYP l a G tr s)
    (hG : ∀ pc, s.pc a = some (.ready pc) → ∀ y rest, ownOf a s.trace ++ y :: rest = tr → G rest.length y s.mem) (move : step l s ch u) :
    LinkInvYP l a G tr u := by
  obtain ⟨st, none_, main⟩ := inv
  cases move with
  | @segment b pc seg mem atPC _ _ _ _ =>
    have htr : ∀ (m : DistState) (o : Occurrence), o.event? = none →
        Machine.trace ⟨m, s.history ++ [o], s.pending⟩ = s.trace := fun m o ho => by
      simp [Machine.trace, List.filterMap_append, ho]
    refine ⟨fun b' hb' => ?_, fun hn => ?_, ?_⟩
    · by_cases e : b' = b
      · subst e; exact st b' (by rw [atPC]; simp)
      · simp only [Function.update_of_ne e] at hb'; exact st b' hb'
    · obtain ⟨h1, h2, h3⟩ := none_ hn
      have hb : b ≠ a := by rintro rfl; rw [h1] at atPC; cases atPC
      exact ⟨by simp only [Function.update_of_ne (Ne.symm hb)]; exact h1, by rw [htr _ _ rfl]; exact h2, h3⟩
    · show tr <+: ownOf a (Machine.trace _) ∨ _
      rw [htr _ _ rfl]
      rcases main with hp | ⟨done, y, rest, e1, e2, e3, hc⟩
      · exact .inl hp
      refine .inr ⟨done, y, rest, e1, e2, e3, ?_⟩
      by_cases e : b = a
      · subst e
        rcases hc with ⟨pc', h1, w⟩ | ⟨h, k, h1, -⟩ | h1 <;> rw [h1] at atPC <;> cases atPC
        have hGy := hG _ h1 y rest (by rw [e2, e1])
        cases w with
        | stop hf => exact .inr (.inr (by simp [hf s.mem, Next.cursor]))
        | cons hni hw tl =>
          obtain ⟨e', k, hn, ha, hy⟩ := hw s.mem hGy
          refine .inr (.inl ⟨e', k, ?_, ha, hy, hni, fun vs => tl s.mem e' k vs hGy hn⟩)
          simp [hn, Next.cursor]
      · simp only [Function.update_of_ne (Ne.symm e)]; exact hc
  | @fire b h t k final values atPC owned events =>
    obtain ⟨hh, hp⟩ := FireGroup.k23Shape events
    obtain ⟨c, g, t', rfl⟩ := hthr b (st b (by rw [atPC]; simp))
    have hact : ∀ x ∈ h :: t, x.actor = .thread c g t' := fun x hx => by
      have := owned x hx; simpa [Agent.within] using this
    have htr : Machine.trace final = s.trace ++ (h :: t).map (fun x => (x.actor, x.event)) := by
      rw [Machine.trace, hh, List.filterMap_append]
      simp [Machine.trace, Occurrence.event?, List.filterMap_map]
    have hu : ∀ x : Config P, x = { final with pc := Function.update s.pc (.thread c g t') (some (.ready (k values))) } →
        x.trace = final.trace := fun x hx => by subst hx; rfl
    refine ⟨fun b' hb' => ?_, fun hn => ?_, ?_⟩
    · by_cases e : b' = .thread c g t'
      · subst e; exact st _ (by rw [atPC]; simp)
      · simp only [Function.update_of_ne e] at hb'; exact st b' hb'
    · obtain ⟨h1, h2, h3⟩ := none_ hn
      have hb : Agent.thread c g t' ≠ a := by rintro rfl; rw [h1] at atPC; cases atPC
      refine ⟨by simp only [Function.update_of_ne (Ne.symm hb)]; exact h1, ?_, fun o ho => ?_⟩
      · rw [hu _ rfl, htr, ownOf_append, h2]
        simp only [ownOf, List.nil_append, List.filter_eq_nil_iff]
        intro y hy
        obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
        simp [hact x hx, hb]
      · rcases hp o ho with ho | ⟨x, hx, e, -⟩
        · exact h3 o ho
        · rw [← e, hact x hx]; exact hb
    · show tr <+: ownOf a (Machine.trace final) ∨ _
      rw [htr, ownOf_append]
      rcases main with hpre | ⟨done, y, rest, e1, e2, e3, hc⟩
      · exact .inl (hpre.trans (List.prefix_append _ _))
      by_cases e : Agent.thread c g t' = a
      · subst e
        rcases hc with ⟨pc', h1, -⟩ | ⟨h', k', h1, ha, hy, e4, hk⟩ | h1 <;> rw [h1] at atPC <;> cases atPC
        have hnew : ownOf (.thread c g t') ([h].map fun x => (x.actor, x.event)) = [y] := by
          simp [ownOf, ha, ← hy]
        rw [hnew, e2]
        cases rest with
        | nil => exact .inl (by rw [e1])
        | cons y' rest' =>
          have hw := hk values
          refine .inr ⟨done ++ [y], y', rest', by rw [e1]; simp, rfl, fun o ho => ?_, ?_⟩
          · rcases hp o ho with ho | ⟨x, hx, e, tt, he⟩
            · exact e3 o ho
            · simp only [List.mem_singleton] at hx; subst hx
              exact absurd (by rw [← hy]; exact he) (e4 tt)
          · exact .inl ⟨_, by simp, hw⟩
      · have hnew : ownOf a ((h :: t).map fun x => (x.actor, x.event)) = [] := by
          simp only [ownOf, List.filter_eq_nil_iff]
          intro y hy
          obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
          simp [hact x hx, e]
        rw [hnew, List.append_nil]
        refine .inr ⟨done, y, rest, e1, e2, fun o ho => ?_, ?_⟩
        · rcases hp o ho with ho | ⟨x, hx, e', -⟩
          · exact e3 o ho
          · rw [← e', hact x hx]; exact e
        · simp only [Function.update_of_ne (Ne.symm e)]; exact hc
  | @deliver pre post o b old outstanding _ _ _ _ _ _ =>
    have ho : o ∈ s.pending := by rw [outstanding]; simp
    have hsub : ∀ o' ∈ pre ++ post, o' ∈ s.pending := fun o' h' => by
      rw [outstanding]; simp only [List.mem_append, List.mem_cons] at h' ⊢; tauto
    have htr : ∀ m : DistState, Machine.trace ⟨m, s.history ++ [.delivered o.owner o.transfer o.start],
        pre ++ post⟩ = s.trace ++ [(o.owner, .complete o.transfer)] := fun m => by
      simp [Machine.trace, Occurrence.event?, List.filterMap_append]
    refine ⟨st, fun hn => ?_, ?_⟩
    · obtain ⟨h1, h2, h3⟩ := none_ hn
      refine ⟨h1, ?_, fun o' h' => h3 o' (hsub o' h')⟩
      show ownOf a (Machine.trace _) = []
      rw [htr, ownOf_append, h2]; simp [ownOf, h3 o ho]
    · show tr <+: ownOf a (Machine.trace _) ∨ _
      rw [htr, ownOf_append]
      rcases main with hpre | ⟨done, y, rest, e1, e2, e3, hc⟩
      · exact .inl (hpre.trans (List.prefix_append _ _))
      · refine .inr ⟨done, y, rest, e1, ?_, fun o' h' => e3 o' (hsub o' h'), hc⟩
        rw [e2]; simp [ownOf, e3 o ho]

/-- CANDIDATE (round 21, positional copy of round 17). **`Run.k23_ownWalk` with the premise read per entry, where the segment
runs**: if every start of `a` walks `tr` with per-entry premises `G` (`UWalkYP`), and in every run,
whenever `a` is ready to run the segment before its next walked entry `y`, `G y` holds at that
memory, then the entries of `a` are a prefix of `tr` or extend it. -/
theorem Run.k23_ownWalkYP {P : Type} {l : Launch P} {a : Agent} {G : Nat → Agent × Event → DistState → Prop} {tr : Trace}
    {σ : DistState} (hthr : ∀ b, (l.start b).isSome → ∃ c g t, b = .thread c g t)
    (hwalk : ∀ pc, l.start a = some pc → UWalkYP l a G pc tr)
    (hG : ∀ sched c, Run l (l.initial σ) sched c → ∀ pc, c.pc a = some (.ready pc) →
      ∀ y rest, ownOf a c.trace ++ y :: rest = tr → G rest.length y c.mem)
    {sched : Schedule} {f : Config P} (run : Run l (l.initial σ) sched f) :
    (ownOf a f.trace <+: tr ∨ tr <+: ownOf a f.trace) ∧ (l.start a = none → ownOf a f.trace = []) := by
  have go : ∀ {s u : Config P} {cs pre}, Run l (l.initial σ) pre s → Run l s cs u →
      LinkInvYP l a G tr s → LinkInvYP l a G tr u := by
    intro s u cs pre r0 r
    induction r generalizing pre with
    | nil => exact id
    | cons first _ ih =>
      exact fun inv => ih (k23Run_snoc r0 first) (inv.step hthr (hG _ _ r0) first)
  have h0 : (l.initial σ).trace = [] := rfl
  have inv0 : LinkInvYP l a G tr (l.initial σ) := by
    refine ⟨fun b hb => ?_, fun hn => ⟨by simp [Launch.initial, hn], by rw [h0]; rfl, by simp [Launch.initial]⟩, ?_⟩
    · cases hs : l.start b <;> simp_all [Launch.initial]
    · cases tr with
      | nil => exact .inl (List.nil_prefix)
      | cons y rest =>
        cases hs : l.start a with
        | none => exact .inr ⟨[], y, rest, rfl, by rw [h0]; rfl, by simp [Launch.initial],
            .inr (.inr (by simp [Launch.initial, hs]))⟩
        | some pc =>
          exact .inr ⟨[], y, rest, rfl, by rw [h0]; rfl, by simp [Launch.initial],
              .inl ⟨pc, by simp [Launch.initial, hs], hwalk pc hs⟩⟩
  have inv := go (.nil _) run inv0
  obtain ⟨-, hnone, main⟩ := inv
  refine ⟨?_, fun hn => (hnone hn).2.1⟩
  rcases main with hp | ⟨done, y, rest, e1, e2, -⟩
  · exact .inr hp
  · exact .inl (by rw [e2, e1]; exact List.prefix_append _ _)

/-- Round 21 (positional copy of round 17). `genK23_uwalk_itersG` with the per-entry premise `K23SegPre`. -/
theorem genK23_uwalk_itersYP (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hE : E < 2^31)
    (σ σ' σ'' : DistState) (z66 : Int) {R : List Statement} {tl : Trace}
    (hk : ∀ vl wl σl, vl < E / N → -2^31 < wl → wl < 2^31 →
      UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPreN N E A r tx)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σl) vl [rb68 wl] [] R)) tl) :
    ∀ (vs : List Nat) (v : Nat) (w : Int) (σa : DistState), v < E / N → -2^31 < w → w < 2^31 →
      (∀ v' ∈ vs, v' < E / N) →
      UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPreN N E A r tx)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σa) v [rb68 w] vs R))
        (vs.map (st68Tr N E r tx) ++ tl)
  | [], v, w, σa, hv, hw0, hw1, _ => hk v w σa hv hw0 hw1
  | v' :: vs, v, w, σa, hv, hw0, hw1, hvs => by
    have hv' : v' < E / N := hvs v' (List.mem_cons_self ..)
    refine .cons (fun _ h => by cases h) (fun σ₁ hG => ?_) (fun σ₁ e k _ hG hn => ?_)
    · obtain ⟨z, hz, hw⟩ := hG.2.1 v' hv' rfl hlt
      exact ⟨_, _, genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw, rfl, rfl⟩
    · obtain ⟨z, hz, hw⟩ := hG.2.1 v' hv' rfl hlt
      rw [genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw] at hn
      cases hn
      exact genK23_uwalk_itersYP plan env σ₀ hr htx hlt hE σ σ' σ'' z66 hk vs v' _ σ₁ hv' hw (Int32.toInt_lt _)
        (fun x hx => hvs x (List.mem_cons_of_mem _ hx))

/-- Round 21 (positional copy of round 17). `genK23_uwalk_lt_tlG` with the per-entry premise `K23SegPre`. -/
theorem genK23_uwalk_lt_tlYP (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hlt : tx < N)
    (hNE : N ≤ E) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ₂ σ₃ σ₄ x, UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx)
      (K23SegPreN N E A r tx) (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄)) tl) :
    UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPreN N E A r tx) (.ok p)
      (k23Own N r tx (k23Mid N E r tx) ++ tl) := by
  have hE : E < 2^31 := hS.2.2.1
  have hk0 : 0 < E / N := Nat.div_pos hNE hS.1
  have e : k23Own N r tx (k23Mid N E r tx) ++ tl =
      (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0) ::
      (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1) ::
      (genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ .plain) ::
      st68Tr N E r tx 0 :: ((List.range (E / N)).tail.map (st68Tr N E r tx) ++
        ((genAgent r 0 tx, BlocksCut.wordRelease (view r "barrier_signal" [N]).base 1 r tx) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: tl)) := by
    rw [k23Own, k23Mid, if_pos hlt, range_cons hk0]
    simp
  rw [e]
  have hc := fun σ σ' => genK23_cta0_chain k23ScalarPin plan env σ₀ hS hr htx hs σ σ' σ'
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, (hc σ σ).1, rfl, rfl⟩)
    (fun σ e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ).1)
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ' _ => ⟨_, _, (hc σ σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ').2.1)
  refine .cons (fun _ h => by cases h) (fun σ'' hG => ?_) (fun σ'' e k _ hG hn => ?_)
  · obtain ⟨z, hz⟩ := hG.1 rfl hlt
    exact ⟨_, _, genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz, rfl, rfl⟩
  obtain ⟨z66, hz66⟩ := hG.1 rfl hlt
  cases hn.symm.trans (genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz66)
  have h0 : ∀ (n : Nat) (σ₁ : DistState), K23SegPreN N E A r tx n (st68Tr N E r tx 0) σ₁ → ∃ z,
      (σ₁.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N)⟩).readAs .int = some z ∧
        -2^31 < (Int32.ofInt z).toInt := fun _ σ₁ hG => by
    obtain ⟨z, hz, hw⟩ := hG.2.1 0 hk0 rfl hlt
    exact ⟨z, by simpa using hz, hw⟩
  refine .cons (fun _ h => by cases h) (fun σ₁ hG => ?_) (fun σ₁ e k _ hG hn => ?_)
  · obtain ⟨z, hz, hw⟩ := h0 _ σ₁ hG
    exact ⟨_, _, genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw, rfl, rfl⟩
  obtain ⟨z, hz, hw⟩ := h0 _ σ₁ hG
  rw [genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw] at hn
  cases hn
  refine genK23_uwalk_itersYP plan env σ₀ hr htx hlt hE σ σ' σ'' z66 (fun vl wl σl hvl hwl0 hwl1 => ?_)
    (List.range (E / N)).tail 0 _ σ₁ hk0 hw (Int32.toInt_lt _)
    (fun x hx => List.mem_range.1 (List.mem_of_mem_tail hx))
  have h5 := fun σr => genK23_dd68_last_lt plan env σ₀ (C := C) (A := A) (T := T) hr htx hlt hE σ σ' σ'' σl σr
    hvl hwl0 hwl1 (z66 := z66)
  refine .cons (fun _ h => by simp [BlocksCut.wordRelease] at h) (fun σr _ => ⟨_, _, h5 σr, rfl, rfl⟩)
    (fun σr e k _ _ hn => ?_)
  cases hn.symm.trans (h5 σr)
  have h6 := fun σa => genK23_dd70_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σl σa
    (.integer (Int32.ofInt z66).toInt) (bx0 Bool.true).tail.tail.tail
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σa _ => ⟨_, _, h6 σa, rfl, rfl⟩)
    (fun σa e k _ _ hn => ?_)
  cases hn.symm.trans (h6 σa)
  have h7 := fun σb => genK23_dd70_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σl σa σb
    (.integer (Int32.ofInt z66).toInt)
  exact .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σb _ => ⟨_, _, h7 σb, rfl, rfl⟩)
    (fun σb e k _ _ hn => by cases hn.symm.trans (h7 σb); exact hk σ σ' σl σa σb _)

/-- Round 21 (positional copy of round 17). `genK23_uwalk_geG` with the per-entry premise `K23SegPre`. -/
theorem genK23_uwalk_geYP (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hge : N ≤ tx)
    {p : Cursor} (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ'' σ₄ σ₅ σ₆, UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPreN N E A r tx)
      (.ok ((Cursor.start ((q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
        σ' σ'' σ₄ σ₅).frame σ₆) ((bx0 Bool.true).drop 6) []).barrierNext sync 1)) tl) :
    UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPreN N E A r tx) (.ok p)
      (k23Own2 N E r tx ++ tl) := by
  rw [k23Own2, k23Sync, k23Mid, if_neg (by omega), if_neg (by omega)]
  have hc := fun σ σ' σ'' => genK23_cta0_dd70_ge plan env σ₀ hS hr htx hge hs σ σ' σ''
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, (hc σ σ σ).1, rfl, rfl⟩)
    (fun σ e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ σ).1)
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ' _ => ⟨_, _, (hc σ σ' σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ').2.1)
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ'' _ => ⟨_, _, (hc σ σ' σ'').2.2, rfl, rfl⟩)
    (fun σ'' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ'').2.2)
  have h4 := fun σb => genK23_dd70_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σb
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ₄ _ => ⟨_, _, h4 σ₄, rfl, rfl⟩)
    (fun σ₄ e k _ _ hn => ?_)
  cases hn.symm.trans (h4 σ₄)
  have h5 := fun σ₅ => genK23_sync74_arrive_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hge σ σ' σ'' σ₄ σ₅
  refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₅ _ => ⟨_, _, h5 σ₅, rfl, rfl⟩)
    (fun σ₅ e k _ _ hn => ?_)
  cases hn.symm.trans (h5 σ₅)
  have h6 := fun σ₆ => genK23_sync74_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σ₄ σ₅ σ₆
  exact .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h6 σ₆, rfl, rfl⟩)
    (fun σ₆ e k _ _ hn => by cases hn.symm.trans (h6 σ₆); exact hk σ σ' σ'' σ₄ σ₅ σ₆)

/-- Round 21 (positional copy of round 17). `genK23_uwalk87G` with the per-entry premise: `K23SumsInt` is read only at the
memory where the `DD:73`–`DD:86` segment runs, before its in-place prefix rewrite. -/
theorem genK23_uwalk87YP (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hN : N < 2^31)
    (p : Cursor) (htodo : p.todo = (bx0 Bool.true).drop 6) (hsig : p.signals = []) (hpend : p.pending = none)
    (hterm : p.terminal = none) (hL : SegNames N E A r tx p.names) (hi : p.fixed.contains `i = Bool.false)
    (hph : p.names.lookup SyncCut.phaseName = some (.integer 2)) {tl : Trace}
    (hlen : (k23Seg99 N r tx).length < tl.length)
    (hk : UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPreN N E A r tx) (.ok (q88 N E C T r tx p)) tl) :
    UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPreN N E A r tx) (.ok p) (k23Seg87 r tx ++ tl) := by
  have h1 := fun σ (hσ : K23SegPreN N E A r tx ((genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 3) :: tl).length
      (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2) σ) => genK23_sync87_arrive plan env σ₀ (C := C) (T := T) hr htx hN p htodo hsig hpend hterm
    hL hi hph σ (hσ.2.2 rfl (by simp only [List.length_cons]; omega))
  refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ hσ => ⟨_, _, h1 σ hσ, rfl, rfl⟩)
    (fun σ e k vs hσ hn => ?_)
  cases hn.symm.trans (h1 σ hσ)
  have h2 := fun σ' => genK23_sync87_return plan env σ₀ (C := C) (A := A) (T := T) hr htx p hL σ'
  exact .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ' _ => ⟨_, _, h2 σ', rfl, rfl⟩)
    (fun σ' e k vs _ hn => by cases hn.symm.trans (h2 σ'); exact hk)

/-- Round 21 (positional copy of round 17). `genK23_uwalk71_lt5` with the per-entry premise `K23SegPre`. -/
theorem genK23_uwalk71_lt5YP (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hN : N < 2^31) (hP : K23Plan plan N C)
    (σ σ' σ₂ σ₃ σ₄ : DistState) (x : Expr.Scalar) (z : Trace) (hz : z ≠ []) :
    UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPreN N E A r tx)
      (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄))
      (k23Sync3 N r tx ++ (k23Seg87 r tx ++ (k23Seg99 N r tx ++ z))) := by
  rw [k23Sync3, if_pos hlt]
  have h1 := fun σ₅ => genK23_ld72_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σ₂ σ₃ σ₄ σ₅ x
  refine .cons (fun _ h => by simp [ld72Ev] at h) (fun σ₅ _ => ⟨_, _, h1 σ₅, rfl, rfl⟩) (fun σ₅ e k vs _ hn => ?_)
  cases hn.symm.trans (h1 σ₅)
  rcases k72_spec (q72 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅) vs
    with ⟨e, he⟩ | ⟨i, h0, h1', he⟩
  · rw [he]; exact .stop fun σ₆ => genK23_next_error plan env σ₀ hr htx e σ₆
  · rw [he]
    have h2 := fun σ₆ => genK23_sync74_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₆ x h0 h1'
    refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h2 σ₆, rfl, rfl⟩)
      (fun σ₆ e k vs _ hn => ?_)
    cases hn.symm.trans (h2 σ₆)
    have h3 := fun σ₇ => genK23_sync74_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₇ x
    exact .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₇ _ => ⟨_, _, h3 σ₇, rfl, rfl⟩)
      (fun σ₇ e k vs _ hn => by
        cases hn.symm.trans (h3 σ₇)
        have hs := segNames_lt plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇
        exact genK23_uwalk87YP plan env σ₀ hr htx hN
          (p74lt N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇) rfl rfl rfl rfl hs.1 hs.2 rfl (k23_len99 N r tx hz)
          (UWalk.toYP (genK23_uwalk99 (G := fun _ => True) plan env σ₀ hr htx hP _ rfl rfl rfl rfl
            (names91_q88 (names91_lt plan σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇)) rfl z)))

/-- CANDIDATE (round 21, positional copy of round 17). **`genK23_uwalk5` with the per-entry premise `K23SegPre`**: the
`DD:66` cell is read only where the `DD:65`–`DD:66` segment runs, each `DD:68` cell only where its
iteration runs, and `K23SumsInt` only where the `DD:73`–`DD:86` segment runs. -/
theorem genK23_uwalk5YP (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) (pc : Except String Cursor)
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc) (z : Trace) (hz : z ≠ []) :
    UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPreN N E A r tx) pc
      (k23Own5 N E r tx ++ z) := by
  have hN : N < 2^31 := by have := hS.2.1; omega
  cases pc with
  | error e => exact .stop fun σ => genK23_next_error plan env σ₀ hr htx e σ
  | ok p =>
    by_cases hlt : tx < N
    · simp only [k23Own5, k23Own4, k23Own3, List.append_assoc]
      exact genK23_uwalk_lt_tlYP plan env σ₀ hS hr htx hlt hNE hs _
        (fun σ σ' σ₂ σ₃ σ₄ x => genK23_uwalk71_lt5YP plan env σ₀ hr htx hlt hN hP σ σ' σ₂ σ₃ σ₄ x z hz)
    · simp only [k23Own5, k23Own4, k23Own3_ge (show N ≤ tx by omega), List.append_assoc]
      exact genK23_uwalk_geYP plan env σ₀ hS hr htx (by omega) hs _ (fun σ σ' σ'' σ₄ σ₅ σ₆ =>
        genK23_uwalk87YP plan env σ₀ hr htx hN
          (p74ge N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ'' σ₄ σ₅ σ₆) rfl rfl rfl rfl
          (segNames_ge plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ'' σ₄ σ₅ σ₆).1
          (segNames_ge plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ'' σ₄ σ₅ σ₆).2 rfl (k23_len99 N r tx hz)
          (UWalk.toYP (genK23_uwalk99 (G := fun _ => True) plan env σ₀ hr htx hP _ rfl rfl rfl rfl
            (names91_q88 (names91_ge plan σ σ' σ'' σ₄ σ₅ σ₆)) rfl z)))

/-- CANDIDATE (round 21, positional copy of round 17). **The run-to-trace link for CTA 0 with the premise where each segment
runs**: in every run, the entries of a CTA 0 thread are a prefix of `k23Own5`, if in every run,
whenever the thread is ready to run the segment before its next walked entry `y`, `K23SegPre y`
holds at that memory. -/
theorem genK23_cta0_link5YP (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) {σ : DistState}
    (hSeg : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      ∀ y w, ownOf (genAgent r 0 tx) c.trace ++ y :: w = k23Own5 N E r tx → K23SegPreN N E A r tx (w.length + 1) y c.mem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    ownOf (genAgent r 0 tx) f.trace <+: k23Own5 N E r tx := by
  have h := fun i => (Run.k23_ownWalkYP (genK23_threads plan env σ₀ N E C A T)
    (fun pc hs => genK23_uwalk5YP plan env σ₀ hS hP hr htx hNE pc hs [(genAgent r 0 tx, ld72Ev r i)] (by simp))
    (fun sched c hc pc hpc y rest hy => by
      rcases List.eq_nil_or_concat rest with rfl | ⟨w, x, rfl⟩
      · have hy' : y = (genAgent r 0 tx, ld72Ev r i) := by simpa using congrArg List.getLast? hy
        rw [hy']; exact k23SegPreN_ld72 N E A r tx i _ c.mem
      · have e : (ownOf (genAgent r 0 tx) c.trace ++ y :: w) ++ [x] =
            k23Own5 N E r tx ++ [(genAgent r 0 tx, ld72Ev r i)] := by simpa using hy
        rw [List.length_concat]
        exact hSeg sched c hc pc hpc y w (List.append_inj' e rfl).1) run).1
  exact prefix_of_ext (y₁ := (genAgent r 0 tx, ld72Ev r 0)) (y₂ := (genAgent r 0 tx, ld72Ev r 1))
    (by simp [ld72Ev]) (h 0) (h 1)

/-- CANDIDATE (round 21, positional copy of round 17). **The roster discipline of the CTA 0 entries of every run, with the memory
premise read where each segment runs**: as `genK23_cta0_rosters5`, with the run invariant `hG`
(`K23G4` at every reachable memory) weakened to `hSeg` (`K23SegPre` of the next walked entry at each
memory where the thread is ready to run the segment before it). `genK23_cta0_rosters5_of_YP` shows
that `hG` implies `hSeg`. Possibly vacuous (hSeg): `hSeg` is a premise on the runs of the launch,
not on the input, and no instance discharges it. Not covered: the CTAs `bx ≥ 1` (`K23BxRestRoster`,
held for #2887). -/
theorem genK23_cta0_rosters5YP (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hSeg : ∀ r tx, r < N → tx < 128 → ∀ sched c,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      ∀ y w, ownOf (genAgent r 0 tx) c.trace ++ y :: w = k23Own5 N E r tx → K23SegPreN N E A r tx (w.length + 1) y c.mem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    RosterDiscipline (genK23Launch plan env σ₀ N E C A T) (f.trace.filter fun y => cta0Agent y.1) := by
  apply RosterDiscipline.of_actors
  intro a
  have hff : (f.trace.filter fun y => cta0Agent y.1).filter (fun y => decide (y.1 = a)) =
      if cta0Agent a then ownOf a f.trace else [] := by
    rw [List.filter_filter]
    split
    · exact List.filter_congr (fun y _ => by by_cases e : y.1 = a <;> simp_all)
    · exact List.filter_eq_nil_iff.2 (fun y _ => by by_cases e : y.1 = a <;> simp_all)
  rw [hff]
  cases hs : (genK23Launch plan env σ₀ N E C A T).start a with
  | none =>
    have := (Run.k23_ownWalk (G := fun _ => True) (tr := []) (genK23_threads plan env σ₀ N E C A T)
      (fun pc h => by rw [hs] at h; cases h) (fun _ _ _ => trivial) run).2 hs
    split
    · rw [this]; exact RosterDiscipline.of_quiet (by simp)
    · exact RosterDiscipline.of_quiet (by simp)
  | some pc =>
    obtain ⟨r, bx, tx, hr, -, htx, rfl⟩ := genK23_start_some hs
    cases bx with
    | zero =>
      have e : cta0Agent (genAgent r 0 tx) = Bool.true := rfl
      rw [if_pos e]
      exact (k23Own5_disc hr htx hro).of_prefix
        (genK23_cta0_link5YP plan env σ₀ hS hP hr htx hNE (hSeg r tx hr htx) run)
    | succ b =>
      have e : cta0Agent (genAgent r (b + 1) tx) = Bool.false := rfl
      rw [if_neg (by simp [e])]
      exact RosterDiscipline.of_quiet (by simp)


/-- CANDIDATE (round 21). **The positional `hSeg` from the frames, with no `DD:107` piece.** Under
the two `num_tokens_*` frame obligations, the column obligations, the input premises `K23NTIn` and
`K23MixIn`, `K23SegPreN` holds at every walked entry where a CTA 0 thread is ready: part 3 is read
only where more than `|k23Seg99| + 1` entries follow, so with at most `|k23Own3|` own entries
(`genK23_sums_pre87`). -/
theorem genK23_hSegN_of (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} {σ : DistState} {sv : Addr → VeriTile.Triton.MemCell}
    (hseg : K23SegNT (genK23Launch plan env σ₀ N E C A T))
    (hgrp : K23GrpNT (genK23Launch plan env σ₀ N E C A T))
    (hin : ∀ r tx, r < N → tx < 128 → K23NTIn N E r tx σ)
    (hsc : ∀ r tx, r < N → tx < 128 → K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ)
    (hgc : ∀ r tx, r < N → tx < 128 → K23GrpColR N E r tx sv (genK23Launch plan env σ₀ N E C A T) σ)
    (hmix : ∀ r tx, r < N → tx < 128 → K23MixIn N E A r tx sv σ) :
    ∀ r tx, r < N → tx < 128 → ∀ sched c,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      ∀ y w, ownOf (genAgent r 0 tx) c.trace ++ y :: w = k23Own5 N E r tx →
        K23SegPreN N E A r tx (w.length + 1) y c.mem := by
  intro r tx hr htx sched c run pc hpc y w hy
  have fr := fun q hq => genK23_nt_frame plan env σ₀ hseg hgrp run (q := q) hq
  refine ⟨fun _ hlt => ?_, fun v hv _ hlt => ?_, fun _ hl => ?_⟩
  · rw [fr _ (not_notNT_rank r tx)]; exact (hin r tx hr htx).1 hlt
  · rw [fr _ (not_notNT_expert r _)]; exact (hin r tx hr htx).2 v hv hlt
  · have hlen := congrArg List.length hy
    simp only [List.length_append, List.length_cons, k23Own5, k23Own4, k23Seg87, List.length_nil] at hlen
    exact genK23_sums_pre87 plan env σ₀ hgrp (hsc r tx hr htx) (hgc r tx hr htx) (hmix r tx hr htx) run hpc
      (by omega)

/-- CANDIDATE (round 21). **The CTA 0 rosters with `hinv` and `h107` gone.** As
`genK23_cta0_rosters5Y_init`, with `hinv` replaced by the syntactic site obligation `K23SiteNames`
(`genK23_segNT_of_sites`) and with no `DD:107` piece (the positional walk `UWalkYP`). Remaining
premises: `K23SiteNames`, the group obligations `K23GrpNT` and `K23GrpColR`, the column segment
obligation `K23SegCol`, and the input premises `K23NTIn` and `K23MixIn`. Possibly vacuous
(hsite, hgrp, hsc, hgc: not shown at any instance). Not covered: the CTAs `bx ≥ 1` (held for
#2887). -/
theorem genK23_cta0_rosters5YP_init (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    {sv : Addr → VeriTile.Triton.MemCell}
    (hsite : K23SiteNames plan N E C T (genK23Launch plan env σ₀ N E C A T))
    (hgrp : K23GrpNT (genK23Launch plan env σ₀ N E C A T))
    (hsc : ∀ r tx, r < N → tx < 128 → K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ)
    (hgc : ∀ r tx, r < N → tx < 128 → K23GrpColR N E r tx sv (genK23Launch plan env σ₀ N E C A T) σ)
    (hin : ∀ r tx, r < N → tx < 128 → K23NTIn N E r tx σ)
    (hmix : ∀ r tx, r < N → tx < 128 → K23MixIn N E A r tx sv σ)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    RosterDiscipline (genK23Launch plan env σ₀ N E C A T) (f.trace.filter fun y => cta0Agent y.1) :=
  genK23_cta0_rosters5YP plan env σ₀ hS hP hNE hro
    (genK23_hSegN_of plan env σ₀
      (genK23_segNT_of_sites plan env σ₀ (by have := hS.2.1; unfold int32Limit; omega) hsite)
      hgrp hin hsc hgc hmix) run

/-- CANDIDATE (round 21). **`genK23_cta0_rosters5YP_init` at `N = 2`**: the input premises are
discharged (`k23N2_inputs`); `hinv` and `h107` of round 20 are gone. What remains are
`K23SiteNames`, `hgrp`, `hsc` and `hgc`; none is shown at this instance. Possibly vacuous (hsite,
hgrp, hsc, hgc). -/
theorem genK23_cta0_rosters5YP_init_N2 (e : Dist.Launch Unit) (σ₀ : DistState)
    (hsite : K23SiteNames k23N2Plan 2 2 1 1 (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1))
    (hgrp : K23GrpNT (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1))
    (hsc : ∀ r tx, r < 2 → tx < 128 → K23SegCol 2 2 r tx (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem)
    (hgc : ∀ r tx, r < 2 → tx < 128 → K23GrpColR 2 2 r tx (fun _ => k23Zero) (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched f) :
    RosterDiscipline (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) (f.trace.filter fun y => cta0Agent y.1) :=
  genK23_cta0_rosters5YP_init k23N2Plan (k23N2Env e) σ₀ (by norm_num [K23Sizes]) (k23Plan_sat 2 1 1) (by norm_num)
    (k23N2_roster_sat e σ₀) hsite hgrp hsc hgc (fun r tx _ _ => (k23N2_inputs r tx).1)
    (fun r tx _ _ => (k23N2_inputs r tx).2) run

#axiomsClean genBody_noReturn
#axiomsClean k23StartTodo_namesCut
#axiomsClean genK23_next_inv
#axiomsClean genK23_reach_inv
#axiomsClean genK23_hinv_of_sites
#axiomsClean genK23_segNT_of_sites
#axiomsClean k23SegPreN_of_pre
#axiomsClean k23SegPreN_ld72
#axiomsClean k23_len99
#axiomsClean UWalk.toYP
#axiomsClean LinkInvYP.step
#axiomsClean Run.k23_ownWalkYP
#axiomsClean genK23_uwalk_itersYP
#axiomsClean genK23_uwalk_lt_tlYP
#axiomsClean genK23_uwalk_geYP
#axiomsClean genK23_uwalk87YP
#axiomsClean genK23_uwalk71_lt5YP
#axiomsClean genK23_uwalk5YP
#axiomsClean genK23_cta0_link5YP
#axiomsClean genK23_cta0_rosters5YP
#axiomsClean genK23_hSegN_of
#axiomsClean genK23_cta0_rosters5YP_init
#axiomsClean genK23_cta0_rosters5YP_init_N2

#print axioms genBody_noReturn
#print axioms k23StartTodo_namesCut
#print axioms genK23_next_inv
#print axioms genK23_reach_inv
#print axioms genK23_hinv_of_sites
#print axioms genK23_segNT_of_sites
#print axioms k23SegPreN_of_pre
#print axioms k23SegPreN_ld72
#print axioms k23_len99
#print axioms UWalk.toYP
#print axioms LinkInvYP.step
#print axioms Run.k23_ownWalkYP
#print axioms genK23_uwalk_itersYP
#print axioms genK23_uwalk_lt_tlYP
#print axioms genK23_uwalk_geYP
#print axioms genK23_uwalk87YP
#print axioms genK23_uwalk71_lt5YP
#print axioms genK23_uwalk5YP
#print axioms genK23_cta0_link5YP
#print axioms genK23_cta0_rosters5YP
#print axioms genK23_hSegN_of
#print axioms genK23_cta0_rosters5YP_init
#print axioms genK23_cta0_rosters5YP_init_N2

/-! ## Round 22: no `T.atom_add` and no `T.put_warp` along every run (`K23SiteNames`)

`NCL l`: no statement of `l`, nested ones included, is `T.atom_add` or `T.put_warp` (the sites
that are not `namesCut`). `walk_clean` and `cutIn_clean` restate `Unroll.walk_rest` and
`Unroll.cutIn_todo` (#2804 P17b) for this predicate instead of store names: a walk leaves
statements, and every continuation of the cut keeps statements, of the cursor's code (loop bodies
as unit iterations, replayed bindings, branch and `while` arms, a loaded literal). The start code
satisfies it (`k23StartTodo_namesCut`, by `decide`), so every reachable cursor does, and the walk
stops at a `namesCut` site: `K23SiteNames` holds (`genK23_siteNames`). These are K23-local
restatements; they change no front-end definition or lemma. -/

/-- Round 22. No `T.atom_add` and no `T.put_warp` in `l`, at any depth. -/
def NCL (l : List Statement) : Prop := Macro.anyNestedList (fun s => !s.namesCut) l = Bool.false

theorem ncl_nil : NCL [] := rfl

theorem ncl_cons {s : Statement} {l : List Statement} :
    NCL (s :: l) ↔ Macro.anyNested (fun s => !s.namesCut) s = Bool.false ∧ NCL l := by
  simp only [NCL, Macro.anyNestedList, Bool.or_eq_false_iff]

theorem ncl_tail {s : Statement} {l : List Statement} (h : NCL (s :: l)) : NCL l := (ncl_cons.1 h).2

theorem ncl_append : ∀ {l m : List Statement}, NCL (l ++ m) ↔ NCL l ∧ NCL m
  | [], m => by simp [ncl_nil]
  | s :: ss, m => by
    rw [List.cons_append, ncl_cons, ncl_cons, ncl_append]
    exact and_assoc.symm

theorem anyNested_false_self {q : Statement → Bool} {s : Statement}
    (h : Macro.anyNested q s = Bool.false) : q s = Bool.false := by
  cases s <;> simp only [Macro.anyNested, Bool.or_eq_false_iff] at h <;>
    first | exact h | exact h.1 | exact h.1.1

/-- Round 22. A statement with no `T.atom_add` and no `T.put_warp` in it is a `namesCut` statement. -/
theorem nc_head {s : Statement} (h : Macro.anyNested (fun s => !s.namesCut) s = Bool.false) :
    s.namesCut = Bool.true := by
  simpa using anyNested_false_self h

theorem ncl_unit {i : Name} {v : Nat} {B : List Statement} :
    Macro.anyNested (fun s => !s.namesCut) (Unroll.unit i v B) =
      Macro.anyNestedList (fun s => !s.namesCut) B := by
  simp [Unroll.unit, Macro.anyNested, Statement.namesCut]

theorem ncl_units {i : Name} {B : List Statement} (hB : NCL B) : ∀ vs, NCL (Unroll.units i B vs)
  | [] => ncl_nil
  | v :: vs => show NCL (Unroll.unit i v B :: Unroll.units i B vs) from
      ncl_cons.2 ⟨by rw [ncl_unit]; exact hB, ncl_units hB vs⟩

theorem ncl_replayable : ∀ {l : List Statement}, l.all Unroll.replayable = Bool.true → NCL l
  | [], _ => ncl_nil
  | s :: ss, h => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    refine ncl_cons.2 ⟨?_, ncl_replayable h.2⟩
    obtain ⟨n, v, rfl, hv⟩ := replayable_shape h.1
    cases v <;> first
      | (obtain ⟨rfl, rfl⟩ := hv _ _ rfl; rfl)
      | simp [Macro.anyNested, Statement.namesCut]

theorem ncl_dynamic {cells signals : List Name} {s : Statement} {l : LoopForm} {i : Name}
    {B : List Statement} (h : Unroll.dynamicCells? cells signals s = some (l, i, B))
    (hs : Macro.anyNested (fun s => !s.namesCut) s = Bool.false) : NCL B := by
  cases s with
  | loop bs it args body =>
    simp only [Unroll.dynamicCells?] at h
    repeat' split at h
    all_goals (try cases h)
    all_goals (simp only [Macro.anyNested, Bool.or_eq_false_iff] at hs; exact hs.2)
  | _ => simp [Unroll.dynamicCells?] at h

theorem ncl_branch {c : Value} {yes no : List Statement}
    (h : Macro.anyNested (fun s => !s.namesCut) (.branch c yes no) = Bool.false) : NCL yes ∧ NCL no := by
  simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
  exact ⟨h.1.2, h.2⟩

theorem ncl_dropWhile (p : Statement → Bool) : ∀ {l : List Statement}, NCL l → NCL (l.dropWhile p)
  | [], h => h
  | s :: ss, h => by
    simp only [List.dropWhile]
    split
    · exact ncl_dropWhile p (ncl_tail h)
    · exact h

theorem conts_mono' {P P' : Cursor → Prop} {n : Next (Except String Cursor)}
    (h : ∀ x, P x → P' x) (hn : Cursor.Conts P n) : Cursor.Conts P' n := by
  cases n with
  | finish => trivial
  | emitGroup _ _ k => exact fun vs x hx => h x (hn vs x hx)

/-! ### One cut keeps `NCL` (restating `Cursor.resolveCut_todo`) -/

theorem resolveSt_clean {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (tl : NCL q.todo) (h : q.resolveSt a args = .ok n) :
    Cursor.Conts (fun q' => NCL q'.todo) n := by
  obtain ⟨x, rfl, -⟩ := resolveSt_writes h
  intro vs y hy
  cases hy
  exact tl

theorem resolveLd_clean {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (tl : NCL q.todo) (h : q.resolveLd a args = .ok n) :
    Cursor.Conts (fun q' => NCL q'.todo) n := by
  obtain ⟨-, -, -, -, -, dn, cs, -, k, -, -, -, -, -, -, rfl, hk, -⟩ := Cursor.resolveLd_spec h
  intro vs x hx
  obtain ⟨cell, v, -, hl, rfl⟩ := hk vs x hx
  obtain ⟨i, rfl⟩ := Cursor.loadValue_literal hl
  refine ncl_cons.2 ⟨?_, tl⟩
  unfold MemCut.literal
  split <;> rfl

theorem resolveWait_clean {q : Cursor} {a : Agent} {rel : Comm.Relation}
    {args : List Argument} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {n : Next (Except String Cursor)} (tl : NCL q.todo) (h : q.resolveWait a rel args layout = .ok n) :
    Cursor.Conts (fun q' => NCL q'.todo) n := by
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, rfl⟩ := Cursor.resolveWait_spec h
  intro vs x hx
  cases hx
  exact tl

theorem resolveBlockBarrier_clean {q : Cursor} {s : Statement} {a : Agent}
    {n : Next (Except String Cursor)} (hN : NCL (s :: q.todo)) (tl : NCL q.todo)
    (h : q.resolveBlockBarrier s a = .ok n) : Cursor.Conts (fun q' => NCL q'.todo) n := by
  obtain ⟨-, -, -, -, k, -, -, -, -, rfl⟩ := Cursor.resolveBlockBarrier_spec h
  intro vs x hx
  cases hx
  show NCL (if k % 2 = 0 then s :: q.todo else q.todo)
  split
  · exact hN
  · exact tl

theorem resolveRendezvous_clean {q : Cursor} {s : Statement} {a : Agent} {release : Bool}
    {m : Name} {n : Next (Except String Cursor)} (hN : NCL (s :: q.todo)) (tl : NCL q.todo)
    (h : q.resolveRendezvous s a release m = .ok n) : Cursor.Conts (fun q' => NCL q'.todo) n := by
  obtain ⟨x, -, -, ⟨e, -, rfl⟩ | ⟨-, rfl⟩⟩ := Cursor.resolveRendezvous_spec h
  · intro vs y hy
    cases hy
    exact hN
  · intro vs y hy
    cases hy
    show NCL (if x.phase % 2 = 0 then s :: q.todo else q.todo)
    split
    · exact hN
    · exact tl

theorem guardCut_clean {q : Cursor} {s : Statement} {a : Agent} {p : Addr}
    {reading : Frontend.SignalRegion.Reading} {mode : Dist.Mode}
    {n : Next (Except String Cursor)} (hN : NCL (s :: q.todo)) (h : q.guardCut s a p reading mode = .ok n) :
    Cursor.Conts (fun q' => NCL q'.todo) n := by
  obtain ⟨-, c, yes, no, hform, rfl⟩ := Cursor.guardCut_eq h
  obtain ⟨kg, he, hk, -⟩ := Cursor.signalGuard_shape a p mode (q.guardValue p reading c)
    (fun b => .ok {q with todo := (if b then yes else no) ++ q.todo})
  rw [he]
  intro vs x hx
  obtain ⟨b, hb⟩ := hk vs x hx
  cases hb
  obtain ⟨h1, tl⟩ := ncl_cons.1 hN
  refine ncl_append.2 ⟨?_, tl⟩
  rcases hform with ⟨y, n', rfl, rfl, rfl⟩ | ⟨body, rfl, rfl, rfl⟩
  · obtain ⟨hy, hn⟩ := ncl_branch h1
    cases b
    · simpa using hn
    · simpa using hy
  · have hb : NCL body := by
      have h2 := h1
      simp only [Macro.anyNested, Bool.or_eq_false_iff] at h2
      exact h2.2
    cases b
    · simpa using ncl_nil
    · simpa using ncl_append.2 ⟨hb, ncl_cons.2 ⟨h1, ncl_nil⟩⟩

/-- CANDIDATE (round 22). **One cut keeps `NCL`**: every continuation of a cut at a site `s`
keeps no `T.atom_add` and no `T.put_warp` if `s` and the rest have none. The `T.atom_add` and
`T.put_warp` arms are excluded by the premise itself. -/
theorem resolveCut_clean {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {n : Next (Except String Cursor)}
    (hN : NCL (s :: q.todo)) (h : q.resolveCut s a layout = .ok n) :
    Cursor.Conts (fun q' => NCL q'.todo) n := by
  have tl := ncl_tail hN
  have hs := nc_head (ncl_cons.1 hN).1
  unfold Cursor.resolveCut at h
  split at h
  all_goals first
    | (simp [Statement.namesCut] at hs; done)
    | with_reducible exact (Cursor.resolveGuard_guardCut h).elim fun _ ⟨_, _, hg⟩ => guardCut_clean hN hg
    | with_reducible exact resolveSt_clean tl h
    | with_reducible exact resolveLd_clean tl h
    | with_reducible exact resolveWait_clean tl h
    | with_reducible exact resolveBlockBarrier_clean hN tl h
    | with_reducible exact resolveRendezvous_clean hN tl h
    | cases h

theorem cutAfter_clean {ctx : Worker} {p : Cursor} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {f : Expr.Frame} {n : Next (Except String Cursor)}
    (hN : NCL p.todo) (h : p.cutAfter ctx layout f = .ok n) :
    Cursor.Conts (fun q' => NCL q'.todo) n := by
  unfold Cursor.cutAfter at h
  split at h
  · cases h
    trivial
  · rename_i s ss _ hr
    refine resolveCut_clean ?_ h
    rw [Cursor.todo_split] at hN
    have h2 := (ncl_append.1 hN).2
    rw [hr] at h2
    exact h2
  · cases h
  · obtain ⟨ops, -, hk⟩ := Expr.bind_ok h
    cases hk
    exact conts_mono' (fun x hx => by rw [hx.1]; exact ncl_nil) (Cursor.emitActions_todo _ ops)

/-! ### One walk keeps `NCL` (restating `Unroll.walk_rest`) -/

/-- Round 22. The statements a walk leaves have no `T.atom_add` and no `T.put_warp`. -/
def WalkClean (W : Walk) : Prop := ∀ f g r, W.run f = .ok (g, r) → NCL r

theorem dynK_clean {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit} {i : Name} {B : List Statement}
    {Wb : Walk} {after : List Statement} {K : Walk} (hK : WalkClean K)
    (hB : WalkClean Wb) (hBc : NCL B) (hA : NCL after) :
    ∀ vs, WalkClean (Unroll.dynK ctx signals chk i B Wb after K vs)
  | [] => hK
  | v :: vs => by
    intro f g r h
    obtain ⟨⟨g0, r0⟩, hgr, hk⟩ := Expr.bind_ok h
    have h0 := hB _ _ _ hgr
    cases r0 with
    | nil => exact dynK_clean hK hB hBc hA vs _ _ _ hk
    | cons t S =>
      simp only [Unroll.iterCont] at hk
      split at hk
      · obtain ⟨B', hB', hl⟩ := Expr.bind_ok hk
        obtain ⟨-, -, hr⟩ := Walk.map_ok hl
        cases hr
        obtain ⟨Rb, -, rfl, hR, -⟩ := Unroll.scopeStop_spec hB'
        refine ncl_cons.2 ⟨?_, ncl_append.2 ⟨ncl_units hBc vs, hA⟩⟩
        rw [ncl_unit]
        exact ncl_append.2 ⟨ncl_replayable hR, h0⟩
      · cases hk

/-- CANDIDATE (round 22). **A walk keeps `NCL`**: the statements a walk of `p` leaves have no
`T.atom_add` and no `T.put_warp` if `p.todo` has none. -/
theorem walk_clean {ctx : Worker} {lib : Ops.Library} (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (hN : NCL p.todo) : WalkClean (Unroll.walk ctx layout p lib) := by
  have leafR : ∀ chk (r : List Statement), NCL r → WalkClean (Walk.leaf chk r) := fun chk r hr f g r' h => by
    obtain ⟨-, -, he⟩ := Walk.map_ok h
    cases he
    exact hr
  have nilR : ∀ chk, WalkClean (Walk.leaf chk []) := fun chk => leafR chk [] ncl_nil
  unfold Unroll.walk
  split
  · intro f g r h
    obtain ⟨f0, -, h1⟩ := Expr.bind_ok h
    refine Unroll.walkL_rec ctx p.signals (Unroll.check ctx layout p) lib
      (fun W l => NCL l → WalkClean W)
      (fun s after _ hN' => leafR _ _ hN')
      (fun e _ _ f0 _ _ h => by cases h)
      (fun s _ K hK hN' f0 g r h => by
        obtain ⟨f1, -, h1⟩ := Expr.bind_ok h
        exact hK (ncl_tail hN') f1 g r h1)
      (fun c yes no after K k hb hv hP hN' f0 g r h => ?_)
      (fun s after K l i B hd hK hB hN' f0 g r h => ?_)
      (fun _ => nilR _)
      p.todo [] _ (fun _ => nilR _) (by simpa using hN) f0 g r h1
    · obtain ⟨v, -, hk⟩ := Expr.bind_ok h
      by_cases hv' : ∃ b : Bool, v = .boolean b
      · obtain ⟨b, rfl⟩ := hv'
        rw [hb] at hk
        obtain ⟨h1, h2⟩ := ncl_cons.1 hN'
        obtain ⟨hy, hn⟩ := ncl_branch h1
        refine hP b (ncl_append.2 ⟨?_, h2⟩) f0 g r hk
        cases b
        · simpa using hn
        · simpa using hy
      · rw [hv v fun b h => hv' ⟨b, h⟩] at hk
        cases hk
    · obtain ⟨vs, -, hk⟩ := Expr.bind_ok h
      obtain ⟨h1, h2⟩ := ncl_cons.1 hN'
      have hBc := ncl_dynamic hd h1
      exact dynK_clean (hK h2) (hB hBc) hBc h2 vs f0 g r hk
  · intro f g r h
    have h' : (fun x => (x, p.rest)) <$> (p.checkedEffect ctx layout lib).run f = .ok (g, r) := h
    cases hc : (p.checkedEffect ctx layout lib).run f with
    | error e => rw [hc] at h'; cases h'
    | ok g0 =>
    rw [hc] at h'
    cases h'
    rw [Cursor.todo_split] at hN
    exact (ncl_append.1 hN).2

/-- Round 84. The nested cut of main's `Unroll.cutIn` (#2804 P5 1A) is on a smaller `todo`. -/
theorem cutIn_nested_lt {i : Name} {v : Nat} {Rb S ss : List Statement} {t : Statement} :
    sizeOf (t :: S) < sizeOf (Unroll.unit i v (Rb ++ t :: S) :: ss) := by
  have hle : ∀ R : List Statement, sizeOf (t :: S) ≤ sizeOf (R ++ t :: S) := by
    intro R
    induction R with
    | nil => simp
    | cons a as ih => simp only [List.cons_append, List.cons.sizeOf_spec] at ih ⊢; omega
  have := hle Rb
  have h2 : sizeOf (Rb ++ t :: S) < sizeOf (Unroll.unit i v (Rb ++ t :: S)) := by
    unfold Unroll.unit
    simp only [Statement.loop.sizeOf_spec]
    omega
  have h3 : sizeOf (Unroll.unit i v (Rb ++ t :: S)) < sizeOf (Unroll.unit i v (Rb ++ t :: S) :: ss) := by
    simp only [List.cons.sizeOf_spec]
    omega
  omega

open private mapNext from VeriTile.TileLang.Scale.CursorLoop in
/-- CANDIDATE (round 22). **One cut of the walk keeps `NCL`**, also a unit iteration's. -/
theorem cutIn_clean {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f : Expr.Frame} {n : Next (Except String Cursor)}
    (hN : NCL p.todo) (h : Unroll.cutIn ctx layout p f = .ok n) :
    Cursor.Conts (fun q' => NCL q'.todo) n := by
  induction hsz : sizeOf p.todo using Nat.strong_induction_on generalizing p f n with
  | _ kk ih =>
  unfold Unroll.cutIn at h
  split at h
  · rename_i s ss _ hp
    split at h
    · rename_i i v Rb t S hu
      obtain ⟨rfl, hR, -⟩ := Unroll.unitHead_spec hu
      rw [hp] at hN
      obtain ⟨h1, hss⟩ := ncl_cons.1 hN
      rw [ncl_unit] at h1
      have hs : NCL (t :: S) := (ncl_append.1 h1).2
      split at h
      · cases h
      · split at h
        · rename_i g _
          obtain ⟨n0, h0, rfl⟩ := Walk.map_ok h
          have hc : Cursor.Conts (fun q' => NCL q'.todo) n0 := by
            split at h0
            · exact ih _ (by show sizeOf (t :: S) < kk; rw [← hsz, hp]; exact cutIn_nested_lt) hs h0 rfl
            · exact resolveCut_clean (q := Cursor.start g S p.signals) hs h0
          cases n0 with
          | finish => trivial
          | emitGroup e es k =>
            intro vs x hx
            obtain ⟨c, hc', hx⟩ := Expr.bind_ok hx
            have hct := hc vs c hc'
            unfold Unroll.exitAt at hx
            split at hx
            · cases hx
              exact ncl_cons.2 ⟨by rw [ncl_unit]; exact ncl_append.2 ⟨ncl_replayable hR, hct⟩, hss⟩
            · cases hx
        · cases h
    · exact cutAfter_clean hN h
  · exact cutAfter_clean hN h

/-! ### `K23SiteNames` along every run -/

/-- CANDIDATE (round 22). **The start code of every thread has no `T.atom_add` and no
`T.put_warp`** (`k23StartTodo_namesCut`). -/
theorem genK23_start_clean (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx tx : Nat} (hN : N < int32Limit) (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128)
    {p : Cursor} (h : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p)) :
    NCL p.todo := by
  obtain ⟨fr, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx h
  exact k23StartTodo_namesCut N E C A T r tx

/-- CANDIDATE (round 22). **One program step keeps `NCL`** (`walk_clean`, `cutIn_clean`). -/
theorem genK23_next_clean (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {p : Cursor}
    (σ : DistState) (hi : NCL p.todo) :
    Cursor.Conts (fun q => NCL q.todo) ((Unroll.program (genArgs N E C T r bx tx).worker
      (genArgs N E C T r bx tx).signalRegion (genLib plan N E C T r bx tx)).next (.ok p) σ) := by
  show Cursor.Conts _ (((Unroll.walk _ _ p _).run (p.frame σ) >>= fun fr =>
      Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
  cases hr : (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) with
  | error e => trivial
  | ok fr =>
    show Cursor.Conts _ ((Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
    cases hc : Unroll.cutIn (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (Nested.resume p fr.2) fr.1 with
    | error e => trivial
    | ok n =>
      have hn := cutIn_clean (walk_clean _ p hi (p.frame σ) fr.1 fr.2 hr) hc
      cases n with
      | finish => trivial
      | emitGroup h t k => exact hn

/-- Round 22. `NCL` at a reachable program state: at a ready cursor, and at every continuation of
a waiting group. -/
def K23CurClean : VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | .ready pc => ∀ p, pc = .ok p → NCL p.todo
  | .waiting _ _ k => ∀ vs p, k vs = .ok p → NCL p.todo

/-- CANDIDATE (round 22). **`NCL` at every reachable program state** of every thread of every
CTA, with no premise. -/
theorem genK23_reach_clean (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (h : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) c) : K23CurClean c := by
  induction h with
  | start h => intro p hp; subst hp; exact genK23_start_clean plan env σ₀ hN hr hbx htx h
  | @next pc σ c hpc hc ih =>
    rw [genK23_program plan env σ₀ hr hbx htx] at hc
    cases pc with
    | error e =>
      change Next.cursor (Next.finish : Next (Except String Cursor)) = some c at hc
      cases hc
    | ok p =>
      have hg := genK23_next_clean plan N E C T r bx tx σ (ih p rfl)
      revert hc hg
      generalize (Unroll.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (genLib plan N E C T r bx tx)).next (.ok p) σ = n
      intro hc hg
      cases n with
      | finish => cases hc
      | emitGroup h t k =>
        cases hc
        exact hg
  | fire _ _ ih => exact fun p hp => ih _ _ hp

/-- CANDIDATE (round 22). **`K23SiteNames` holds**: at every reachable ready cursor of every
thread of every CTA, the walk stops at a `namesCut` site, because the statements it leaves have no
`T.atom_add` and no `T.put_warp` (`walk_clean`). No premise but the size bound. -/
theorem genK23_siteNames (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) :
    K23SiteNames plan N E C T (genK23Launch plan env σ₀ N E C A T) := by
  intro r bx tx hr hbx htx p σ fr hpc hw s ss hs
  have h1 := genK23_reach_clean plan env σ₀ hN hr hbx htx hpc p rfl
  have h2 := walk_clean _ p h1 _ fr.1 fr.2 hw
  have h3 : NCL (Nested.resume p fr.2).rest :=
    ncl_dropWhile (fun s => !Cursor.site (Nested.resume p fr.2).signals s) h2
  rw [hs] at h3
  exact nc_head (ncl_cons.1 h3).1

/-- CANDIDATE (round 22). **`hinv` with no premise**: `K23NTInv` with the start code's store
names at every reachable ready cursor (`genK23_hinv_of_sites`, `genK23_siteNames`). -/
theorem genK23_hinv (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) :
    ∀ a p, PCReach (genK23Launch plan env σ₀ N E C A T) a (.ready (.ok p)) → K23NTInv k23StartNames p :=
  genK23_hinv_of_sites plan env σ₀ hN (genK23_siteNames plan env σ₀ hN)

/-- CANDIDATE (round 22). **The segment obligation `K23SegNT` with no premise.** -/
theorem genK23_segNT (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) : K23SegNT (genK23Launch plan env σ₀ N E C A T) :=
  genK23_segNT_of_sites plan env σ₀ hN (genK23_siteNames plan env σ₀ hN)

/-- CANDIDATE (round 22). **`genK23_cta0_rosters5YP_init` without the site obligation**
(`genK23_siteNames`). What remains are `K23GrpNT`, `K23SegCol`, `K23GrpColR` and the input premises
`K23NTIn` and `K23MixIn`. Possibly vacuous (hgrp, hsc, hgc: not shown at any instance). Not
covered: the CTAs `bx ≥ 1` (held for #2887). -/
theorem genK23_cta0_rosters5YP_initS (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    {sv : Addr → VeriTile.Triton.MemCell}
    (hgrp : K23GrpNT (genK23Launch plan env σ₀ N E C A T))
    (hsc : ∀ r tx, r < N → tx < 128 → K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ)
    (hgc : ∀ r tx, r < N → tx < 128 → K23GrpColR N E r tx sv (genK23Launch plan env σ₀ N E C A T) σ)
    (hin : ∀ r tx, r < N → tx < 128 → K23NTIn N E r tx σ)
    (hmix : ∀ r tx, r < N → tx < 128 → K23MixIn N E A r tx sv σ)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    RosterDiscipline (genK23Launch plan env σ₀ N E C A T) (f.trace.filter fun y => cta0Agent y.1) :=
  genK23_cta0_rosters5YP_init plan env σ₀ hS hP hNE hro
    (genK23_siteNames plan env σ₀ (by have := hS.2.1; unfold int32Limit; omega))
    hgrp hsc hgc hin hmix run

/-- CANDIDATE (round 22). **The `N = 2` instance without the site obligation**: `K23SiteNames`
is discharged (`genK23_siteNames`) and the input premises are (`k23N2_inputs`). What remains are
`K23GrpNT`, `K23SegCol` and `K23GrpColR`; none is shown at this instance. Possibly vacuous (hgrp,
hsc, hgc). -/
theorem genK23_cta0_rosters5YP_init_N2S (e : Dist.Launch Unit) (σ₀ : DistState)
    (hgrp : K23GrpNT (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1))
    (hsc : ∀ r tx, r < 2 → tx < 128 → K23SegCol 2 2 r tx (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem)
    (hgc : ∀ r tx, r < 2 → tx < 128 → K23GrpColR 2 2 r tx (fun _ => k23Zero) (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched f) :
    RosterDiscipline (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) (f.trace.filter fun y => cta0Agent y.1) :=
  genK23_cta0_rosters5YP_init_N2 e σ₀ (genK23_siteNames k23N2Plan (k23N2Env e) σ₀ (by unfold int32Limit; omega))
    hgrp hsc hgc run

#axiomsClean ncl_cons
#axiomsClean ncl_append
#axiomsClean anyNested_false_self
#axiomsClean nc_head
#axiomsClean ncl_unit
#axiomsClean ncl_units
#axiomsClean ncl_replayable
#axiomsClean ncl_dynamic
#axiomsClean ncl_branch
#axiomsClean ncl_dropWhile
#axiomsClean resolveSt_clean
#axiomsClean resolveLd_clean
#axiomsClean resolveWait_clean
#axiomsClean resolveBlockBarrier_clean
#axiomsClean resolveRendezvous_clean
#axiomsClean guardCut_clean
#axiomsClean resolveCut_clean
#axiomsClean cutAfter_clean
#axiomsClean dynK_clean
#axiomsClean walk_clean
#axiomsClean cutIn_clean
#axiomsClean genK23_start_clean
#axiomsClean genK23_next_clean
#axiomsClean genK23_reach_clean
#axiomsClean genK23_siteNames
#axiomsClean genK23_hinv
#axiomsClean genK23_segNT
#axiomsClean genK23_cta0_rosters5YP_initS
#axiomsClean genK23_cta0_rosters5YP_init_N2S
#print axioms ncl_cons
#print axioms ncl_append
#print axioms anyNested_false_self
#print axioms nc_head
#print axioms ncl_unit
#print axioms ncl_units
#print axioms ncl_replayable
#print axioms ncl_dynamic
#print axioms ncl_branch
#print axioms ncl_dropWhile
#print axioms resolveSt_clean
#print axioms resolveLd_clean
#print axioms resolveWait_clean
#print axioms resolveBlockBarrier_clean
#print axioms resolveRendezvous_clean
#print axioms guardCut_clean
#print axioms resolveCut_clean
#print axioms cutAfter_clean
#print axioms dynK_clean
#print axioms walk_clean
#print axioms cutIn_clean
#print axioms genK23_start_clean
#print axioms genK23_next_clean
#print axioms genK23_reach_clean
#print axioms genK23_siteNames
#print axioms genK23_hinv
#print axioms genK23_segNT
#print axioms genK23_cta0_rosters5YP_initS
#print axioms genK23_cta0_rosters5YP_init_N2S

/-! ## Round 23: every rank's `DD:66`/`DD:68` stores come before a `DD:70` return

A CTA 0 thread returns from `DD:70` (`BlocksCut.half true 0 (128 N) 3`, the wait for `2 · 128 N`)
only after every thread of the rendezvous roster has arrived twice (`k23_noLag`, the no-lag
lemma of `SoundLaunch.no_lag` restated for one trace with its discipline and its held waits
given, so that no `SoundLaunch` is needed). A thread's second arrival is its `DD:70` arrival,
which its own order puts after its `DD:66` and `DD:68` stores and its `DD:70` word release
(`k23Mid`, `k23_mid_of_arr`). So every entry of `k23Mid` of every CTA 0 thread of every rank is
in the trace before the return (`k23_order70`), and for the generated launch from the round-21
premises plus the discipline of the whole trace (`genK23_order70`). The helpers restate the
private ones of `VeriTile.Dist.Roster`; no front-end or signed definition changes. -/

theorem k23_arrivals_snoc (tr : Trace) (x : Agent × Event) (who : Agent) (c : Counter) :
    Trace.arrivals (tr ++ [x]) who c = Trace.arrivals tr who c +
      if x.1 = who ∧ x.2.bump?.map Bump.counter = some c then 1 else 0 := by
  simp [Trace.arrivals, List.countP_append]

theorem k23_arrivals_prefix {tr tr' : Trace} (h : tr <+: tr') (who : Agent) (c : Counter) :
    Trace.arrivals tr who c ≤ Trace.arrivals tr' who c :=
  h.sublist.countP_le

theorem k23_sum_indicator {members : List Agent} (nodup : members.Nodup) {a : Agent}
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

theorem k23_value_eq_sum {init : Counter → Nat} {c : Counter} {members : List Agent}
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
    simp only [k23_arrivals_snoc, List.sum_map_add]
    cases hb : x.2.bump? with
    | none => simp [ih']
    | some b =>
      by_cases hc : b.counter = c
      · obtain ⟨mem, op, amount⟩ := adds x (by simp) b hb hc
        simp only [hc, if_true, Option.map_some, and_true, op, amount, SignalOp.apply]
        rw [k23_sum_indicator nodup mem, ih']
        exact Nat.add_assoc _ _ _
      · simp [hc, ih']

theorem k23_sum_le {members : List Agent} {f : Agent → Nat} {k : Nat}
    (le : ∀ z ∈ members, f z ≤ k) : (members.map f).sum ≤ k * members.length := by
  induction members with
  | nil => simp
  | cons z zs ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.mul_succ]
    have := ih (fun u hu => le u (.tail _ hu)); have := le z (.head _); omega

theorem k23_sum_lt {members : List Agent} {f : Agent → Nat} {k : Nat} {y : Agent}
    (le : ∀ z ∈ members, f z ≤ k) (mem : y ∈ members) (lt : f y < k) :
    (members.map f).sum < k * members.length := by
  induction members with
  | nil => cases mem
  | cons z zs ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.mul_succ]
    have hz := le z (.head _)
    have rest := k23_sum_le (fun u hu => le u (List.mem_cons_of_mem z hu))
    rcases List.mem_cons.1 mem with rfl | hy
    · omega
    · have := ih (fun u hu => le u (.tail _ hu)) hy; omega

theorem k23_nth_arrival {tr : Trace} {who : Agent} {c : Counter} {k : Nat}
    (more : k < Trace.arrivals tr who c) :
    ∃ p1 x p2, tr = p1 ++ x :: p2 ∧ x.1 = who ∧ x.2.bump?.map Bump.counter = some c ∧
      Trace.arrivals p1 who c = k := by
  induction tr using List.reverseRecOn with
  | nil => simp [Trace.arrivals] at more
  | append_singleton tr x ih =>
    rw [k23_arrivals_snoc] at more
    by_cases lt : k < Trace.arrivals tr who c
    · obtain ⟨p1, y, p2, rfl, h⟩ := ih lt
      exact ⟨p1, y, p2 ++ [x], by simp, h⟩
    · split_ifs at more with hx
      · exact ⟨tr, x, [], by simp, hx.1, hx.2, by omega⟩
      · omega

/-- CANDIDATE (round 23). **No member is behind a waiter, on one trace**: `SoundLaunch.no_lag`
with its two run facts given as hypotheses on a trace `X`, the discipline (`disc`) and the held
waits on `c` (`hheld`, which `Run.waits_held` gives for a run's trace). -/
theorem k23_noLag {P : Type} {l : Launch P} {X : Trace} {c : Counter} (disc : RosterDiscipline l X)
    (hheld : ∀ pre a cmp n m post, X = pre ++ (a, .wait c cmp n m) :: post →
      cmp.holds (Counter.value l.initialCount pre c) n)
    (barrier : c.IsBarrier) {members : List Agent} (roster : l.roster c = some members) :
    ∀ pre a cmp n m post, X = pre ++ (a, .wait c cmp n m) :: post →
      ∀ y ∈ members, Trace.arrivals pre a c ≤ Trace.arrivals pre y c := by
  have write : ∀ p1 x p2, X = p1 ++ x :: p2 → ∀ b, x.2.bump? = some b → b.counter = c →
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
  have held := hheld pre a .ge n m post tr
  generalize hk : Trace.arrivals pre a c * members.length = k at hn
  subst hn
  have nodupInit : members.Nodup ∧ l.initialCount c = 0 := by
    obtain ⟨p1, x, p2, e, -, hx, -⟩ := k23_nth_arrival pos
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
  rw [k23_value_eq_sum nodupInit.1 adds, nodupInit.2, Nat.zero_add] at held
  obtain ⟨z, -, ahead⟩ : ∃ z ∈ members, Trace.arrivals pre a c < Trace.arrivals pre z c := by
    by_contra none
    simp only [not_exists, not_and, Nat.not_lt] at none
    exact absurd (hk ▸ held) (Nat.not_le.2 (k23_sum_lt none hy lt))
  obtain ⟨p1, x, p2, e, xz, xc, count⟩ := k23_nth_arrival ahead
  obtain ⟨b, hb, hbc⟩ := Option.map_eq_some_iff.1 xc
  obtain ⟨-, -, -, -, -, after⟩ := write p1 x (p2 ++ (a, .wait c .ge n m) :: post)
    (by simp [tr, e]) b hb hbc
  rw [xz, count, hk] at after
  rcases after with zero | ⟨m', passed⟩
  · omega
  · obtain ⟨q1, q2, eq⟩ := List.append_of_mem passed
    have tq : X = q1 ++ (z, .wait c .ge n m') :: (q2 ++ x :: p2 ++ (a, .wait c .ge n m) :: post) := by
      simp [tr, e, eq]
    have shorter : q1.length < len := by
      rw [← h, e, eq]; simp only [List.length_append, List.length_cons]; omega
    have zq : Trace.arrivals q1 z c = Trace.arrivals pre a c := by
      obtain ⟨zm, -, -, thr⟩ := (disc q1 _ _ tq c barrier).2 _ _ _ members rfl roster
      exact Nat.eq_of_mul_eq_mul_right (List.length_pos_of_mem zm) (thr.symm.trans hk.symm)
    have caught := ih q1.length shorter q1 rfl z .ge _ m' _ tq y hy
    rw [zq] at caught
    have mono := k23_arrivals_prefix (tr := q1) (tr' := pre)
      ⟨(z, .wait c .ge n m') :: q2 ++ x :: p2, by simp [e, eq]⟩ y c
    omega

/-- Round 23. A thread's own entries count its arrivals. -/
theorem k23_arrivals_own (tr : Trace) (a : Agent) (c : Counter) :
    Trace.arrivals (ownOf a tr) a c = Trace.arrivals tr a c := by
  simp only [Trace.arrivals, ownOf, List.countP_filter]
  congr 1; funext y
  by_cases h : y.1 = a <;> simp [h]

/-- Round 23. A CTA 0 thread's entries before its `DD:70` arrival: the `DD:61` arrival and return,
then `k23Mid` (the `DD:66` and `DD:68` stores and the `DD:70` word release, for `tx < N`). -/
def k23Pre70 (N E r tx : Nat) : Trace :=
  [(genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0),
   (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1)] ++ k23Mid N E r tx

/-- Round 23. `k23Pre70` makes one arrival on the rendezvous counter. -/
theorem k23Pre70_arrivals (N E r tx : Nat) :
    Trace.arrivals (k23Pre70 N E r tx) (genAgent r 0 tx) (BlocksCut.counter 0) = 1 := by
  have hm : Trace.arrivals (k23Mid N E r tx) (genAgent r 0 tx) (BlocksCut.counter 0) = 0 := by
    unfold Trace.arrivals
    rw [List.countP_eq_zero]
    intro y hy
    have hq := (quiet_of_count (k23Mid_quiet N E r tx y hy)).1
    simp only [decide_eq_true_eq, not_and]
    intro _ hb
    obtain ⟨b, hb', hbc⟩ := Option.map_eq_some_iff.1 hb
    exact hq b hb' (by rw [hbc]; simp [BlocksCut.counter, Counter.IsBarrier])
  unfold Trace.arrivals at hm ⊢
  rw [k23Pre70, List.countP_append, hm]
  simp [BlocksCut.half, Event.bump?]

theorem k23Pre70_prefix (N E r tx : Nat) : k23Pre70 N E r tx <+: k23Own5 N E r tx :=
  ⟨[(genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2),
    (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3)] ++ k23Sync3 N r tx ++ k23Seg87 r tx ++
      k23Seg99 N r tx, by simp [k23Pre70, k23Own5, k23Own4, k23Own3, k23Own]⟩

/-- CANDIDATE (round 23). **Two arrivals put `k23Mid` before**: a prefix of a CTA 0 thread's walked
trace `k23Own5` with two arrivals on the rendezvous counter contains every entry of `k23Mid`. -/
theorem k23_mid_of_arr {N E r tx : Nat} {X : Trace} (hX : X <+: k23Own5 N E r tx)
    (h2 : 2 ≤ Trace.arrivals X (genAgent r 0 tx) (BlocksCut.counter 0)) :
    ∀ y ∈ k23Mid N E r tx, y ∈ X := by
  intro y hy
  rcases Nat.le_total (k23Pre70 N E r tx).length X.length with hl | hl
  · exact (List.prefix_of_prefix_length_le (k23Pre70_prefix N E r tx) hX hl).subset
      (List.mem_append_right _ hy)
  · have := k23_arrivals_prefix (List.prefix_of_prefix_length_le hX (k23Pre70_prefix N E r tx) hl)
      (genAgent r 0 tx) (BlocksCut.counter 0)
    rw [k23Pre70_arrivals] at this
    omega

/-- CANDIDATE (round 23). **The `DD:70` rendezvous order on one trace.** On a trace `X` with the
roster discipline and held waits on the rendezvous counter, whose CTA 0 threads each follow their
walked trace `k23Own5`, the `DD:70` return of thread `(r, tx)` comes after every entry of `k23Mid`
of every CTA 0 thread `(j, t)`: its `DD:66` store (for `t < N`), its `DD:68` stores and its `DD:70`
word release. -/
theorem k23_order70 {P : Type} {l : Launch P} {N E r tx : Nat} (hro : K23Roster N l) {X : Trace}
    (disc : RosterDiscipline l X)
    (hheld : ∀ pre a cmp n m post, X = pre ++ (a, .wait (BlocksCut.counter 0) cmp n m) :: post →
      cmp.holds (Counter.value l.initialCount pre (BlocksCut.counter 0)) n)
    (hown : ∀ j t, j < N → t < 128 → ownOf (genAgent j 0 t) X <+: k23Own5 N E j t)
    (hr : r < N) {pre post : Trace}
    (tr : X = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: post) :
    ∀ j t, j < N → t < 128 → ∀ y ∈ k23Mid N E j t, y ∈ pre := by
  obtain ⟨⟨L, hL, -, len, -, mem⟩, -⟩ := hro
  have barrier : (BlocksCut.counter 0).IsBarrier := by simp [BlocksCut.counter, Counter.IsBarrier]
  have hev : BlocksCut.half Bool.true 0 (128 * N) 3 =
      .wait (BlocksCut.counter 0) .ge (2 * (128 * N)) .plain := by
    simp [BlocksCut.half]
  rw [hev] at tr
  obtain ⟨-, -, -, hn⟩ := (disc pre _ post tr _ barrier).2 .ge _ .plain L rfl hL
  simp only at hn
  rw [len] at hn
  have h2 : Trace.arrivals pre (genAgent r 0 tx) (BlocksCut.counter 0) = 2 :=
    (Nat.eq_of_mul_eq_mul_right (by omega : 0 < 128 * N) hn).symm
  intro j t hj ht y hy
  have lag := k23_noLag disc hheld barrier hL pre _ .ge _ .plain post tr (genAgent j 0 t) (mem j t hj ht)
  have hp : ownOf (genAgent j 0 t) pre <+: k23Own5 N E j t := by
    refine List.IsPrefix.trans ?_ (hown j t hj ht)
    rw [tr]
    simp only [ownOf, List.filter_append]
    exact List.prefix_append _ _
  have := k23_mid_of_arr hp (by rw [k23_arrivals_own]; omega) y hy
  exact (List.mem_filter.1 this).1

/-- CANDIDATE (round 23). **The `DD:70` rendezvous order for the generated launch.** In every run
from `σ`, under the round-21 premises of `genK23_cta0_rosters5YP_init` and the roster discipline of
the whole trace (`hdisc`; the CTA 0 part is `genK23_cta0_rosters5YP_initS`, the CTAs `bx ≥ 1` are
held for #2887), the `DD:70` return of thread `(r, tx)` of CTA 0 comes after every rank's `DD:66`
and `DD:68` stores and `DD:70` word release. Possibly vacuous (hgrp, hsc, hgc, hdisc). -/
theorem genK23_order70 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    {sv : Addr → VeriTile.Triton.MemCell}
    (hgrp : K23GrpNT (genK23Launch plan env σ₀ N E C A T))
    (hsc : ∀ r tx, r < N → tx < 128 → K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ)
    (hgc : ∀ r tx, r < N → tx < 128 → K23GrpColR N E r tx sv (genK23Launch plan env σ₀ N E C A T) σ)
    (hin : ∀ r tx, r < N → tx < 128 → K23NTIn N E r tx σ)
    (hmix : ∀ r tx, r < N → tx < 128 → K23MixIn N E A r tx sv σ)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hdisc : RosterDiscipline (genK23Launch plan env σ₀ N E C A T) f.trace)
    {r tx : Nat} (hr : r < N) {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: post) :
    ∀ j t, j < N → t < 128 → ∀ y ∈ k23Mid N E j t, y ∈ pre :=
  k23_order70 hro hdisc (fun _ _ _ _ _ _ e => Run.waits_held run e (by intro p h; simp [BlocksCut.counter] at h))
    (fun j t hj ht => genK23_cta0_link5YP plan env σ₀ hS hP hj ht hNE
      (genK23_hSegN_of plan env σ₀ (genK23_segNT plan env σ₀ (by have := hS.2.1; unfold int32Limit; omega))
        hgrp hin hsc hgc hmix j t hj ht) run) hr tr

/-- CANDIDATE (round 23). **`genK23_order70` at `N = 2`**: the sizes, plan, roster and input
premises are discharged (`k23N2_roster_sat`, `k23N2_inputs`). What remains are `K23GrpNT`,
`K23SegCol`, `K23GrpColR` and the whole-trace discipline `hdisc`; none is shown at this instance.
Possibly vacuous (hgrp, hsc, hgc, hdisc). -/
theorem genK23_order70_N2 (e : Dist.Launch Unit) (σ₀ : DistState)
    (hgrp : K23GrpNT (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1))
    (hsc : ∀ r tx, r < 2 → tx < 128 → K23SegCol 2 2 r tx (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem)
    (hgc : ∀ r tx, r < 2 → tx < 128 → K23GrpColR 2 2 r tx (fun _ => k23Zero) (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched f)
    (hdisc : RosterDiscipline (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) f.trace)
    {r tx : Nat} (hr : r < 2) {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * 2) 3) :: post) :
    ∀ j t, j < 2 → t < 128 → ∀ y ∈ k23Mid 2 2 j t, y ∈ pre :=
  genK23_order70 k23N2Plan (k23N2Env e) σ₀ (by norm_num [K23Sizes]) (k23Plan_sat 2 1 1) (by norm_num)
    (k23N2_roster_sat e σ₀) hgrp hsc hgc (fun r tx _ _ => (k23N2_inputs r tx).1)
    (fun r tx _ _ => (k23N2_inputs r tx).2) run hdisc hr tr

#axiomsClean k23GrpColR_of
#axiomsClean genK23_grpCol_refuted
#axiomsClean k23_arrivals_snoc
#axiomsClean k23_arrivals_prefix
#axiomsClean k23_sum_indicator
#axiomsClean k23_value_eq_sum
#axiomsClean k23_sum_le
#axiomsClean k23_sum_lt
#axiomsClean k23_nth_arrival
#axiomsClean k23_noLag
#axiomsClean k23_arrivals_own
#axiomsClean k23Pre70_arrivals
#axiomsClean k23Pre70_prefix
#axiomsClean k23_mid_of_arr
#axiomsClean k23_order70
#axiomsClean genK23_order70
#axiomsClean genK23_order70_N2
#print axioms k23GrpColR_of
#print axioms genK23_grpCol_refuted
#print axioms k23_arrivals_snoc
#print axioms k23_arrivals_prefix
#print axioms k23_sum_indicator
#print axioms k23_value_eq_sum
#print axioms k23_sum_le
#print axioms k23_sum_lt
#print axioms k23_nth_arrival
#print axioms k23_noLag
#print axioms k23_arrivals_own
#print axioms k23Pre70_arrivals
#print axioms k23Pre70_prefix
#print axioms k23_mid_of_arr
#print axioms k23_order70
#print axioms genK23_order70
#print axioms genK23_order70_N2


/-! ## Round 24: `K23GrpNT` along every reachable group (#3007 P17d (c))

Every member of a group that a reachable K23 cursor emits writes only home cells
(`WriteHome`) of the buffers the cursor binds to the site's store names, and initiates no
transfer (`Cursor.resolveCut_members`, `Cursor.cutAfter_members` of #3007). The site is a
`namesCut` site (`NCL`, round 22). The store names are among the start code's
(`K23NTInv`, round 21), whose buffers lie outside the global `num_tokens_*` cells, and a home
cell of such a buffer is again outside them (`k23_writeHome_notNT`). A unit iteration's cut is a
`resolveCut` in the iteration's scope frame, which keeps `StoreHome` (`stmtsFx_stores` with the
pinned library). The terminal branch of `cutAfter` is excluded: no reachable K23 cursor has a
terminal (`genK23_reach_tn`). So `K23GrpNT` holds at every launch with `N < 2^31`
(`genK23_grpNT`), with no premise. -/

/-- CANDIDATE (round 24). A home cell of a buffer whose base is outside the global
`num_tokens_*` cells is outside them. -/
theorem k23_writeHome_notNT {names : List (Name × Expr.Scalar)} {M L : List Name}
    (hs : StoreHome L NotNT names) (hM : M ⊆ L) {c : Addr} (h : WriteHome names M c) : NotNT c := by
  obtain ⟨m, hm, r, hr, hreg, hsp⟩ := h
  rcases hs m r hr (hM hm) with h1 | h1
  · rcases hsp with e | ⟨g, d, e1, -⟩
    · exact .inl fun q hq => h1 q (e.symm.trans hq)
    · exact absurd e1 (h1 g)
  · exact .inr (hreg ▸ h1)

/-! ### No reachable K23 cursor has a terminal -/

theorem resolveSt_tn {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (tl : q.terminal = none) (h : q.resolveSt a args = .ok n) :
    Cursor.Conts (fun q' => q'.terminal = none) n := by
  obtain ⟨x, rfl, -⟩ := resolveSt_writes h
  intro vs y hy
  cases hy
  exact tl

theorem resolveLd_tn {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (tl : q.terminal = none) (h : q.resolveLd a args = .ok n) :
    Cursor.Conts (fun q' => q'.terminal = none) n := by
  obtain ⟨-, -, -, -, -, dn, cs, -, k, -, -, -, -, -, -, rfl, hk, -⟩ := Cursor.resolveLd_spec h
  intro vs x hx
  obtain ⟨cell, v, -, hl, rfl⟩ := hk vs x hx
  exact tl

theorem resolveWait_tn {q : Cursor} {a : Agent} {rel : Comm.Relation}
    {args : List Argument} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {n : Next (Except String Cursor)} (tl : q.terminal = none) (h : q.resolveWait a rel args layout = .ok n) :
    Cursor.Conts (fun q' => q'.terminal = none) n := by
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, rfl⟩ := Cursor.resolveWait_spec h
  intro vs x hx
  cases hx
  exact tl

theorem resolveBlockBarrier_tn {q : Cursor} {s : Statement} {a : Agent}
    {n : Next (Except String Cursor)} (tl : q.terminal = none)
    (h : q.resolveBlockBarrier s a = .ok n) : Cursor.Conts (fun q' => q'.terminal = none) n := by
  obtain ⟨-, -, -, -, k, -, -, -, -, rfl⟩ := Cursor.resolveBlockBarrier_spec h
  intro vs x hx
  cases hx
  exact tl

theorem resolveRendezvous_tn {q : Cursor} {s : Statement} {a : Agent} {release : Bool}
    {m : Name} {n : Next (Except String Cursor)} (tl : q.terminal = none)
    (h : q.resolveRendezvous s a release m = .ok n) : Cursor.Conts (fun q' => q'.terminal = none) n := by
  obtain ⟨x, -, -, ⟨e, -, rfl⟩ | ⟨-, rfl⟩⟩ := Cursor.resolveRendezvous_spec h
  · intro vs y hy
    cases hy
    exact tl
  · intro vs y hy
    cases hy
    exact tl

theorem guardCut_tn {q : Cursor} {s : Statement} {a : Agent} {p : Addr}
    {reading : Frontend.SignalRegion.Reading} {mode : Dist.Mode}
    {n : Next (Except String Cursor)} (tl : q.terminal = none) (h : q.guardCut s a p reading mode = .ok n) :
    Cursor.Conts (fun q' => q'.terminal = none) n := by
  obtain ⟨-, c, yes, no, -, rfl⟩ := Cursor.guardCut_eq h
  obtain ⟨kg, he, hk, -⟩ := Cursor.signalGuard_shape a p mode (q.guardValue p reading c)
    (fun b => .ok {q with todo := (if b then yes else no) ++ q.todo})
  rw [he]
  intro vs x hx
  obtain ⟨b, hb⟩ := hk vs x hx
  cases hb
  exact tl

/-- CANDIDATE (round 24). **One cut keeps "no terminal"** at a `namesCut` site. -/
theorem resolveCut_tn {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {n : Next (Except String Cursor)}
    (hN : NCL (s :: q.todo)) (tl : q.terminal = none) (h : q.resolveCut s a layout = .ok n) :
    Cursor.Conts (fun q' => q'.terminal = none) n := by
  have hs := nc_head (ncl_cons.1 hN).1
  unfold Cursor.resolveCut at h
  split at h
  all_goals first
    | (simp [Statement.namesCut] at hs; done)
    | with_reducible exact (Cursor.resolveGuard_guardCut h).elim fun _ ⟨_, _, hg⟩ => guardCut_tn tl hg
    | with_reducible exact resolveSt_tn tl h
    | with_reducible exact resolveLd_tn tl h
    | with_reducible exact resolveWait_tn tl h
    | with_reducible exact resolveBlockBarrier_tn tl h
    | with_reducible exact resolveRendezvous_tn tl h
    | cases h

open private mapNext from VeriTile.TileLang.Scale.CursorLoop in
/-- CANDIDATE (round 24). **One cut of the walk keeps "no terminal"**. -/
theorem cutIn_tn {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f : Expr.Frame} {n : Next (Except String Cursor)}
    (hT : p.terminal = none) (hN : NCL p.todo) (h : Unroll.cutIn ctx layout p f = .ok n) :
    Cursor.Conts (fun q' => q'.terminal = none) n := by
  induction hsz : sizeOf p.todo using Nat.strong_induction_on generalizing p f n with
  | _ kk ih =>
  have cA : ∀ {n}, p.cutAfter ctx layout f = .ok n → Cursor.Conts (fun q' => q'.terminal = none) n := by
    intro n h
    unfold Cursor.cutAfter at h
    split at h
    · cases h
      trivial
    · rename_i s ss _ hr
      refine resolveCut_tn ?_ rfl h
      rw [Cursor.todo_split] at hN
      have h2 := (ncl_append.1 hN).2
      rw [hr] at h2
      exact h2
    · cases h
    · exfalso; simp_all
  unfold Unroll.cutIn at h
  split at h
  · rename_i s ss _ hp
    split at h
    · rename_i i v Rb t S hu
      obtain ⟨rfl, hR, -⟩ := Unroll.unitHead_spec hu
      rw [hp] at hN
      obtain ⟨h1, hss⟩ := ncl_cons.1 hN
      rw [ncl_unit] at h1
      have hs : NCL (t :: S) := (ncl_append.1 h1).2
      split at h
      · cases h
      · split at h
        · rename_i g _
          obtain ⟨n0, h0, rfl⟩ := Walk.map_ok h
          have hc : Cursor.Conts (fun q' => q'.terminal = none) n0 := by
            split at h0
            · exact ih _ (by show sizeOf (t :: S) < kk; rw [← hsz, hp]; exact cutIn_nested_lt) rfl hs h0 rfl
            · exact resolveCut_tn (q := Cursor.start g S p.signals) hs rfl h0
          cases n0 with
          | finish => trivial
          | emitGroup e es k =>
            intro vs x hx
            obtain ⟨c, hc', hx⟩ := Expr.bind_ok hx
            have hct := hc vs c hc'
            unfold Unroll.exitAt at hx
            split at hx
            · cases hx
              exact hct
            · cases hx
        · cases h
    · exact cA h
  · exact cA h

/-- CANDIDATE (round 24). **One program step keeps "no terminal"**. -/
theorem genK23_next_tn (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {p : Cursor}
    (σ : DistState) (hT : p.terminal = none) (hi : NCL p.todo) :
    Cursor.Conts (fun q => q.terminal = none) ((Unroll.program (genArgs N E C T r bx tx).worker
      (genArgs N E C T r bx tx).signalRegion (genLib plan N E C T r bx tx)).next (.ok p) σ) := by
  show Cursor.Conts _ (((Unroll.walk _ _ p _).run (p.frame σ) >>= fun fr =>
      Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
  cases hr : (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) with
  | error e => trivial
  | ok fr =>
    show Cursor.Conts _ ((Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
    cases hc : Unroll.cutIn (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (Nested.resume p fr.2) fr.1 with
    | error e => trivial
    | ok n =>
      have hn := cutIn_tn (p := Nested.resume p fr.2) hT (walk_clean _ p hi (p.frame σ) fr.1 fr.2 hr) hc
      cases n with
      | finish => trivial
      | emitGroup h t k => exact hn

/-- Round 24. "No terminal" at a reachable program state. -/
def K23CurTN : VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | .ready pc => ∀ p, pc = .ok p → p.terminal = none
  | .waiting _ _ k => ∀ vs p, k vs = .ok p → p.terminal = none

/-- CANDIDATE (round 24). **No reachable K23 cursor has a terminal**, with no premise but the
size bound. -/
theorem genK23_reach_tn (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (h : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) c) : K23CurTN c := by
  induction h with
  | start h =>
    intro p hp; subst hp
    obtain ⟨fr, -, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx h
    rfl
  | @next pc σ c hpc hc ih =>
    rw [genK23_program plan env σ₀ hr hbx htx] at hc
    cases pc with
    | error e =>
      change Next.cursor (Next.finish : Next (Except String Cursor)) = some c at hc
      cases hc
    | ok p =>
      have hg := genK23_next_tn plan N E C T r bx tx σ (ih p rfl)
        (genK23_reach_clean plan env σ₀ hN hr hbx htx hpc p rfl)
      revert hc hg
      generalize (Unroll.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (genLib plan N E C T r bx tx)).next (.ok p) σ = n
      intro hc hg
      cases n with
      | finish => cases hc
      | emitGroup h t k =>
        cases hc
        exact hg
  | fire _ _ ih => exact fun p hp => ih _ _ hp

/-! ### The members of every reachable group -/

open private mapNext from VeriTile.TileLang.Scale.CursorLoop in
/-- CANDIDATE (round 24). **The members of one cut of the walk** write only cells outside the
global `num_tokens_*` cells and initiate nothing, at a cursor with no terminal whose code stores
only to names of `L`, in a frame where those names are bound outside the `num_tokens_*` cells.
The site is a `namesCut` site (`NCL`). -/
theorem cutIn_membersNT {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f : Expr.Frame} {L : List Name} {x : Emission} {xs : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hT : p.terminal = none) (hN : NCL p.todo) (hL : Statement.storeNamesL p.todo ⊆ L)
    (hs : StoreHome L NotNT f.names) (h : Unroll.cutIn ctx layout p f = .ok (.emitGroup x xs k)) :
    ∀ y ∈ x :: xs, MemberHome NotNT y := by
  induction hsz : sizeOf p.todo using Nat.strong_induction_on generalizing p f x xs k with
  | _ kk ih =>
  have cA : p.cutAfter ctx layout f = .ok (.emitGroup x xs k) → ∀ y ∈ x :: xs, MemberHome NotNT y := by
    intro h
    refine Cursor.cutAfter_members (W := NotNT) (fun s ss hr => ⟨?_, fun c hc => ?_⟩)
      (fun R ops hR => by rw [hT] at hR; cases hR) h
    · rw [Cursor.todo_split] at hN
      have h2 := (ncl_append.1 hN).2
      rw [hr] at h2
      exact nc_head (ncl_cons.1 h2).1
    · refine k23_writeHome_notNT hs (fun m hm => hL ?_) hc
      rw [Cursor.todo_split, Statement.storeNamesL_append, hr]
      simp only [Statement.storeNamesL, List.mem_append]
      exact .inr (.inl hm)
  unfold Unroll.cutIn at h
  split at h
  · rename_i s ss _ hp
    split at h
    · rename_i i v Rb t S hu
      obtain ⟨rfl, hR, -⟩ := Unroll.unitHead_spec hu
      have hN' := hN
      rw [hp] at hN'
      obtain ⟨h1, -⟩ := ncl_cons.1 hN'
      rw [ncl_unit] at h1
      have hst : NCL (t :: S) := (ncl_append.1 h1).2
      have htL : t.storeNames ⊆ L := fun m hm => hL (by
        rw [hp]
        simp only [Statement.storeNamesL, Unroll.unit, Statement.storeNames, Statement.storeNamesL_append,
          Unroll.storeNamesL_replayable hR, List.nil_append, List.mem_append]
        exact .inl (.inl hm))
      split at h
      · cases h
      · split at h
        · rename_i g hg
          have hsg : StoreHome L NotNT g.names :=
            (stmtsFx_stores notNT_baseClosed notNT_local ctx
              (libraryAt_contractsStore notNT_baseClosed ctx _ _ _) Rb
              (by rw [Unroll.storeNamesL_replayable hR]; exact List.nil_subset _)).keeps _ _
              (fun n r hn hm => by
                change (n, Expr.Scalar.region r) ∈ (i, Expr.Scalar.integer v) :: f.names at hn
                rcases List.mem_cons.1 hn with e | hn
                · cases e
                · exact hs n r hn hm) hg
          obtain ⟨n0, h0, e⟩ := Walk.map_ok h
          cases n0 with
          | finish => cases e
          | emitGroup e0 es k0 =>
            cases e
            split at h0
            · have hSL : Statement.storeNamesL (t :: S) ⊆ L := fun m hm => hL (by
                rw [hp]
                simp only [Statement.storeNamesL, Unroll.unit, Statement.storeNames, Statement.storeNamesL_append,
                  Unroll.storeNamesL_replayable hR, List.nil_append, List.mem_append] at hm ⊢
                exact .inl hm)
              exact ih _ (by show sizeOf (t :: S) < kk; rw [← hsz, hp]; exact cutIn_nested_lt) rfl hst hSL hsg h0 rfl
            exact fun y hy => (Cursor.resolveCut_members (nc_head (ncl_cons.1 hst).1) h0 y hy).imp_left
              fun h1 c hc => k23_writeHome_notNT hsg htL (h1 c hc)
        · cases h
    · exact cA h
  · exact cA h

/-- CANDIDATE (round 24). **The members of one program step's group** write only cells outside
the global `num_tokens_*` cells and initiate nothing, at a cursor with `K23NTInv`, `NCL` and no
terminal. -/
theorem genK23_next_membersNT (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {L : List Name} {p : Cursor}
    (σ : DistState) (hi : K23NTInv L p) (hc : NCL p.todo) (hT : p.terminal = none)
    {x : Emission} {xs : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (h : (Unroll.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
      (genLib plan N E C T r bx tx)).next (.ok p) σ = .emitGroup x xs k) :
    ∀ y ∈ x :: xs, MemberHome NotNT y := by
  change (((Unroll.walk _ _ p _).run (p.frame σ) >>= fun fr =>
      Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish) = _ at h
  cases hr : (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) with
  | error e => rw [hr] at h; cases h
  | ok fr =>
    rw [hr] at h
    change (Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish = _ at h
    have hs : StoreHome L NotNT fr.1.names :=
      Unroll.walk_keeps_stores notNT_baseClosed notNT_local
        (threadLibraryAt_contractsStore notNT_baseClosed _ _ _ _ plan) _ p hi.1 hi.2 hr
    cases hcut : Unroll.cutIn (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (Nested.resume p fr.2) fr.1 with
    | error e => rw [hcut] at h; cases h
    | ok n =>
      rw [hcut] at h
      cases h
      exact cutIn_membersNT (p := Nested.resume p fr.2) hT (walk_clean _ p hc (p.frame σ) fr.1 fr.2 hr)
        (Unroll.walk_rest _ p hi.1 (p.frame σ) fr.1 fr.2 hr) hs hcut

/-- CANDIDATE (round 24). **`K23GrpNT` holds**, with no premise but the size bound: no member of
a group that a reachable K23 cursor emits writes a global `num_tokens_*` cell or initiates a
transfer. -/
theorem genK23_grpNT (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) : K23GrpNT (genK23Launch plan env σ₀ N E C A T) := by
  intro a h t k hw
  obtain ⟨pc0, hs⟩ := pcReach_started hw
  obtain ⟨r, bx, tx, hr, hbx, htx, rfl⟩ := genK23_start_some hs
  cases hw with
  | @next pc σ _ hpc hc =>
    rw [genK23_program plan env σ₀ hr hbx htx] at hc
    cases pc with
    | error e =>
      change Next.cursor (Next.finish : Next (Except String Cursor)) = some _ at hc
      cases hc
    | ok p =>
      generalize hn : (Unroll.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (genLib plan N E C T r bx tx)).next (.ok p) σ = n at hc
      cases n with
      | finish => cases hc
      | emitGroup h' t' k' =>
        cases hc
        exact genK23_next_membersNT plan N E C T r bx tx σ
          (genK23_hinv plan env σ₀ hN _ p hpc)
          (genK23_reach_clean plan env σ₀ hN hr hbx htx hpc p rfl)
          (genK23_reach_tn plan env σ₀ hN hr hbx htx hpc p rfl) hn

/-! ### `K23GrpNT` removed from the round 19–23 results -/

/-- CANDIDATE (round 24). **The `num_tokens_*` frame with no premise** but the size bound: in
every run, every global `num_tokens_*` cell keeps its initial value (`genK23_nt_frame`,
`genK23_segNT`, `genK23_grpNT`). -/
theorem genK23_nt_frameS (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σ : DistState} {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    {q : Addr} (hq : ¬ NotNT q) : f.mem.cell q = σ.cell q :=
  genK23_nt_frame plan env σ₀ (genK23_segNT plan env σ₀ hN) (genK23_grpNT plan env σ₀ hN) run hq

/-- CANDIDATE (round 24). **`genK23_cta0_rosters5YP_initS` without `K23GrpNT`**
(`genK23_grpNT`). What remains are `K23SegCol`, `K23GrpColR` and the input premises `K23NTIn` and
`K23MixIn`. Possibly vacuous (hsc, hgc: not shown at any instance). Not covered: the CTAs
`bx ≥ 1` (held for #2887). -/
theorem genK23_cta0_rosters5YP_initG (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    {sv : Addr → VeriTile.Triton.MemCell}
    (hsc : ∀ r tx, r < N → tx < 128 → K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ)
    (hgc : ∀ r tx, r < N → tx < 128 → K23GrpColR N E r tx sv (genK23Launch plan env σ₀ N E C A T) σ)
    (hin : ∀ r tx, r < N → tx < 128 → K23NTIn N E r tx σ)
    (hmix : ∀ r tx, r < N → tx < 128 → K23MixIn N E A r tx sv σ)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    RosterDiscipline (genK23Launch plan env σ₀ N E C A T) (f.trace.filter fun y => cta0Agent y.1) :=
  genK23_cta0_rosters5YP_initS plan env σ₀ hS hP hNE hro
    (genK23_grpNT plan env σ₀ (by have := hS.2.1; unfold int32Limit; omega)) hsc hgc hin hmix run

/-- CANDIDATE (round 24). **The `N = 2` rosters instance without `K23GrpNT`.** What remains are
`K23SegCol` and `K23GrpColR`; neither is shown at this instance. Possibly vacuous (hsc, hgc). -/
theorem genK23_cta0_rosters5YP_init_N2G (e : Dist.Launch Unit) (σ₀ : DistState)
    (hsc : ∀ r tx, r < 2 → tx < 128 → K23SegCol 2 2 r tx (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem)
    (hgc : ∀ r tx, r < 2 → tx < 128 → K23GrpColR 2 2 r tx (fun _ => k23Zero) (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched f) :
    RosterDiscipline (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) (f.trace.filter fun y => cta0Agent y.1) :=
  genK23_cta0_rosters5YP_init_N2S e σ₀ (genK23_grpNT k23N2Plan (k23N2Env e) σ₀ (by unfold int32Limit; omega))
    hsc hgc run

/-- CANDIDATE (round 24). **`genK23_order70` without `K23GrpNT`.** Possibly vacuous (hsc, hgc,
hdisc). Not covered: `hdisc` for the CTAs `bx ≥ 1` (held for #2887). -/
theorem genK23_order70G (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    {sv : Addr → VeriTile.Triton.MemCell}
    (hsc : ∀ r tx, r < N → tx < 128 → K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ)
    (hgc : ∀ r tx, r < N → tx < 128 → K23GrpColR N E r tx sv (genK23Launch plan env σ₀ N E C A T) σ)
    (hin : ∀ r tx, r < N → tx < 128 → K23NTIn N E r tx σ)
    (hmix : ∀ r tx, r < N → tx < 128 → K23MixIn N E A r tx sv σ)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hdisc : RosterDiscipline (genK23Launch plan env σ₀ N E C A T) f.trace)
    {r tx : Nat} (hr : r < N) {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: post) :
    ∀ j t, j < N → t < 128 → ∀ y ∈ k23Mid N E j t, y ∈ pre :=
  genK23_order70 plan env σ₀ hS hP hNE hro
    (genK23_grpNT plan env σ₀ (by have := hS.2.1; unfold int32Limit; omega)) hsc hgc hin hmix run hdisc hr tr

/-- CANDIDATE (round 24). **`genK23_order70_N2` without `K23GrpNT`.** What remains are
`K23SegCol`, `K23GrpColR` and `hdisc`; none is shown at this instance. Possibly vacuous (hsc, hgc,
hdisc). -/
theorem genK23_order70_N2G (e : Dist.Launch Unit) (σ₀ : DistState)
    (hsc : ∀ r tx, r < 2 → tx < 128 → K23SegCol 2 2 r tx (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem)
    (hgc : ∀ r tx, r < 2 → tx < 128 → K23GrpColR 2 2 r tx (fun _ => k23Zero) (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched f)
    (hdisc : RosterDiscipline (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) f.trace)
    {r tx : Nat} (hr : r < 2) {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * 2) 3) :: post) :
    ∀ j t, j < 2 → t < 128 → ∀ y ∈ k23Mid 2 2 j t, y ∈ pre :=
  genK23_order70_N2 e σ₀ (genK23_grpNT k23N2Plan (k23N2Env e) σ₀ (by unfold int32Limit; omega))
    hsc hgc run hdisc hr tr

/-- CANDIDATE (round 24). **The `num_tokens_*` frame at `N = 2`**: from `zeroMem`, every global
`num_tokens_*` cell holds `zeroMem`'s value in every run. -/
theorem genK23_nt_frame_N2 (e : Dist.Launch Unit) (σ₀ : DistState) {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched f)
    {q : Addr} (hq : ¬ NotNT q) : f.mem.cell q = zeroMem.cell q :=
  genK23_nt_frameS k23N2Plan (k23N2Env e) σ₀ (by unfold int32Limit; omega) run hq

#axiomsClean k23_writeHome_notNT
#axiomsClean resolveSt_tn
#axiomsClean resolveLd_tn
#axiomsClean resolveWait_tn
#axiomsClean resolveBlockBarrier_tn
#axiomsClean resolveRendezvous_tn
#axiomsClean guardCut_tn
#axiomsClean resolveCut_tn
#axiomsClean cutIn_tn
#axiomsClean genK23_next_tn
#axiomsClean genK23_reach_tn
#axiomsClean cutIn_membersNT
#axiomsClean genK23_next_membersNT
#axiomsClean genK23_grpNT
#axiomsClean genK23_nt_frameS
#axiomsClean genK23_cta0_rosters5YP_initG
#axiomsClean genK23_cta0_rosters5YP_init_N2G
#axiomsClean genK23_order70G
#axiomsClean genK23_order70_N2G
#axiomsClean genK23_nt_frame_N2
#print axioms k23_writeHome_notNT
#print axioms resolveSt_tn
#print axioms resolveLd_tn
#print axioms resolveWait_tn
#print axioms resolveBlockBarrier_tn
#print axioms resolveRendezvous_tn
#print axioms guardCut_tn
#print axioms resolveCut_tn
#print axioms cutIn_tn
#print axioms genK23_next_tn
#print axioms genK23_reach_tn
#print axioms cutIn_membersNT
#print axioms genK23_next_membersNT
#print axioms genK23_grpNT
#print axioms genK23_nt_frameS
#print axioms genK23_cta0_rosters5YP_initG
#print axioms genK23_cta0_rosters5YP_init_N2G
#print axioms genK23_order70G
#print axioms genK23_order70_N2G
#print axioms genK23_nt_frame_N2


/-! ## Round 25: the link up to `k23Own3` without part 3, and the `DD:70` order without `hmix`

Round 24 found the planned route circular: `genK23_order70` reads `k23Own5` through
`genK23_cta0_link5YP`, whose walk premise reads part 3 (`K23SumsInt`) at the `DD:87` arrival, and
also at the patched `74` arrival, which is the same event (`k23Arr_even`). The walk through the
patched `74` return never uses part 3 (only `genK23_uwalk87YP` does), so the walk up to `k23Own3`
is restated with the premise `K23SegPre12` (parts 1 and 2 only). Parts 1 and 2 hold in every run
from the `num_tokens_*` frame (`genK23_nt_frameS`) and the input premise `K23NTIn`. The `DD:70`
order reads only `k23Pre70`, a prefix of `k23Own3`, so it follows with no column premise. -/

/-- Round 25. **Parts 1 and 2 of `K23SegPreN`** (no part 3, no position). -/
def K23SegPre12 (N E r tx : Nat) (y : Agent × Event) (σ : DistState) : Prop :=
  (y = (genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ .plain) → tx < N →
     ∃ z, (σ.cell ⟨.global r, ⟨"num_tokens_per_rank"⟩, tx⟩).readAs .int = some z) ∧
  (∀ v < E / N, y = st68Tr N E r tx v → tx < N →
     ∃ z, (σ.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N) + v⟩).readAs .int = some z ∧
       -2^31 < (Int32.ofInt z).toInt)

/-- Round 25 (copy of round 21). `genK23_uwalk_itersYP` with the premise `K23SegPre12`. -/
theorem genK23_uwalk_itersY3 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hE : E < 2^31)
    (σ σ' σ'' : DistState) (z66 : Int) {R : List Statement} {tl : Trace}
    (hk : ∀ vl wl σl, vl < E / N → -2^31 < wl → wl < 2^31 →
      UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (fun _ => K23SegPre12 N E r tx)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σl) vl [rb68 wl] [] R)) tl) :
    ∀ (vs : List Nat) (v : Nat) (w : Int) (σa : DistState), v < E / N → -2^31 < w → w < 2^31 →
      (∀ v' ∈ vs, v' < E / N) →
      UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (fun _ => K23SegPre12 N E r tx)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σa) v [rb68 w] vs R))
        (vs.map (st68Tr N E r tx) ++ tl)
  | [], v, w, σa, hv, hw0, hw1, _ => hk v w σa hv hw0 hw1
  | v' :: vs, v, w, σa, hv, hw0, hw1, hvs => by
    have hv' : v' < E / N := hvs v' (List.mem_cons_self ..)
    refine .cons (fun _ h => by cases h) (fun σ₁ hG => ?_) (fun σ₁ e k _ hG hn => ?_)
    · obtain ⟨z, hz, hw⟩ := hG.2 v' hv' rfl hlt
      exact ⟨_, _, genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw, rfl, rfl⟩
    · obtain ⟨z, hz, hw⟩ := hG.2 v' hv' rfl hlt
      rw [genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw] at hn
      cases hn
      exact genK23_uwalk_itersY3 plan env σ₀ hr htx hlt hE σ σ' σ'' z66 hk vs v' _ σ₁ hv' hw (Int32.toInt_lt _)
        (fun x hx => hvs x (List.mem_cons_of_mem _ hx))

/-- Round 25 (copy of round 21). `genK23_uwalk_lt_tlYP` with the premise `K23SegPre12` (no part 3). -/
theorem genK23_uwalk_lt_tlY3 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hlt : tx < N)
    (hNE : N ≤ E) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ₂ σ₃ σ₄ x, UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx)
      (fun _ => K23SegPre12 N E r tx) (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄)) tl) :
    UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (fun _ => K23SegPre12 N E r tx) (.ok p)
      (k23Own N r tx (k23Mid N E r tx) ++ tl) := by
  have hE : E < 2^31 := hS.2.2.1
  have hk0 : 0 < E / N := Nat.div_pos hNE hS.1
  have e : k23Own N r tx (k23Mid N E r tx) ++ tl =
      (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0) ::
      (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1) ::
      (genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ .plain) ::
      st68Tr N E r tx 0 :: ((List.range (E / N)).tail.map (st68Tr N E r tx) ++
        ((genAgent r 0 tx, BlocksCut.wordRelease (view r "barrier_signal" [N]).base 1 r tx) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: tl)) := by
    rw [k23Own, k23Mid, if_pos hlt, range_cons hk0]
    simp
  rw [e]
  have hc := fun σ σ' => genK23_cta0_chain k23ScalarPin plan env σ₀ hS hr htx hs σ σ' σ'
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, (hc σ σ).1, rfl, rfl⟩)
    (fun σ e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ).1)
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ' _ => ⟨_, _, (hc σ σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ').2.1)
  refine .cons (fun _ h => by cases h) (fun σ'' hG => ?_) (fun σ'' e k _ hG hn => ?_)
  · obtain ⟨z, hz⟩ := hG.1 rfl hlt
    exact ⟨_, _, genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz, rfl, rfl⟩
  obtain ⟨z66, hz66⟩ := hG.1 rfl hlt
  cases hn.symm.trans (genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz66)
  have h0 : ∀ (σ₁ : DistState), K23SegPre12 N E r tx (st68Tr N E r tx 0) σ₁ → ∃ z,
      (σ₁.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N)⟩).readAs .int = some z ∧
        -2^31 < (Int32.ofInt z).toInt := fun σ₁ hG => by
    obtain ⟨z, hz, hw⟩ := hG.2 0 hk0 rfl hlt
    exact ⟨z, by simpa using hz, hw⟩
  refine .cons (fun _ h => by cases h) (fun σ₁ hG => ?_) (fun σ₁ e k _ hG hn => ?_)
  · obtain ⟨z, hz, hw⟩ := h0 σ₁ hG
    exact ⟨_, _, genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw, rfl, rfl⟩
  obtain ⟨z, hz, hw⟩ := h0 σ₁ hG
  rw [genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw] at hn
  cases hn
  refine genK23_uwalk_itersY3 plan env σ₀ hr htx hlt hE σ σ' σ'' z66 (fun vl wl σl hvl hwl0 hwl1 => ?_)
    (List.range (E / N)).tail 0 _ σ₁ hk0 hw (Int32.toInt_lt _)
    (fun x hx => List.mem_range.1 (List.mem_of_mem_tail hx))
  have h5 := fun σr => genK23_dd68_last_lt plan env σ₀ (C := C) (A := A) (T := T) hr htx hlt hE σ σ' σ'' σl σr
    hvl hwl0 hwl1 (z66 := z66)
  refine .cons (fun _ h => by simp [BlocksCut.wordRelease] at h) (fun σr _ => ⟨_, _, h5 σr, rfl, rfl⟩)
    (fun σr e k _ _ hn => ?_)
  cases hn.symm.trans (h5 σr)
  have h6 := fun σa => genK23_dd70_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σl σa
    (.integer (Int32.ofInt z66).toInt) (bx0 Bool.true).tail.tail.tail
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σa _ => ⟨_, _, h6 σa, rfl, rfl⟩)
    (fun σa e k _ _ hn => ?_)
  cases hn.symm.trans (h6 σa)
  have h7 := fun σb => genK23_dd70_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σl σa σb
    (.integer (Int32.ofInt z66).toInt)
  exact .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σb _ => ⟨_, _, h7 σb, rfl, rfl⟩)
    (fun σb e k _ _ hn => by cases hn.symm.trans (h7 σb); exact hk σ σ' σl σa σb _)

/-- Round 25 (copy of round 21). `genK23_uwalk_geYP` with the premise `K23SegPre12` (no part 3). -/
theorem genK23_uwalk_geY3 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hge : N ≤ tx)
    {p : Cursor} (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ'' σ₄ σ₅ σ₆, UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (fun _ => K23SegPre12 N E r tx)
      (.ok ((Cursor.start ((q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
        σ' σ'' σ₄ σ₅).frame σ₆) ((bx0 Bool.true).drop 6) []).barrierNext sync 1)) tl) :
    UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (fun _ => K23SegPre12 N E r tx) (.ok p)
      (k23Own2 N E r tx ++ tl) := by
  rw [k23Own2, k23Sync, k23Mid, if_neg (by omega), if_neg (by omega)]
  have hc := fun σ σ' σ'' => genK23_cta0_dd70_ge plan env σ₀ hS hr htx hge hs σ σ' σ''
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, (hc σ σ σ).1, rfl, rfl⟩)
    (fun σ e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ σ).1)
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ' _ => ⟨_, _, (hc σ σ' σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ').2.1)
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ'' _ => ⟨_, _, (hc σ σ' σ'').2.2, rfl, rfl⟩)
    (fun σ'' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ'').2.2)
  have h4 := fun σb => genK23_dd70_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σb
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ₄ _ => ⟨_, _, h4 σ₄, rfl, rfl⟩)
    (fun σ₄ e k _ _ hn => ?_)
  cases hn.symm.trans (h4 σ₄)
  have h5 := fun σ₅ => genK23_sync74_arrive_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hge σ σ' σ'' σ₄ σ₅
  refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₅ _ => ⟨_, _, h5 σ₅, rfl, rfl⟩)
    (fun σ₅ e k _ _ hn => ?_)
  cases hn.symm.trans (h5 σ₅)
  have h6 := fun σ₆ => genK23_sync74_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σ₄ σ₅ σ₆
  exact .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h6 σ₆, rfl, rfl⟩)
    (fun σ₆ e k _ _ hn => by cases hn.symm.trans (h6 σ₆); exact hk σ σ' σ'' σ₄ σ₅ σ₆)


/-- Round 25. **The walk through the patched `74` return for `tx < N`** (`genK23_uwalk71_lt5YP`
stopped after `k23Sync3`), with the premise `K23SegPre12`. -/
theorem genK23_uwalk71_ltY3 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N)
    (σ σ' σ₂ σ₃ σ₄ : DistState) (x : Expr.Scalar) :
    UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (fun _ => K23SegPre12 N E r tx)
      (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄)) (k23Sync3 N r tx) := by
  rw [k23Sync3, if_pos hlt]
  have h1 := fun σ₅ => genK23_ld72_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σ₂ σ₃ σ₄ σ₅ x
  refine .cons (fun _ h => by simp [ld72Ev] at h) (fun σ₅ _ => ⟨_, _, h1 σ₅, rfl, rfl⟩) (fun σ₅ e k vs _ hn => ?_)
  cases hn.symm.trans (h1 σ₅)
  rcases k72_spec (q72 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅) vs
    with ⟨e, he⟩ | ⟨i, h0, h1', he⟩
  · rw [he]; exact .stop fun σ₆ => genK23_next_error plan env σ₀ hr htx e σ₆
  · rw [he]
    have h2 := fun σ₆ => genK23_sync74_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₆ x h0 h1'
    refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h2 σ₆, rfl, rfl⟩)
      (fun σ₆ e k vs _ hn => ?_)
    cases hn.symm.trans (h2 σ₆)
    have h3 := fun σ₇ => genK23_sync74_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₇ x
    exact .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₇ _ => ⟨_, _, h3 σ₇, rfl, rfl⟩)
      (fun _ _ _ _ _ _ => .nil _)

/-- CANDIDATE (round 25). **Every start of a CTA 0 thread walks `k23Own3`** under the premise
`K23SegPre12`, which has no part 3. -/
theorem genK23_uwalk3Y3 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) (pc : Except String Cursor)
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc) :
    UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (fun _ => K23SegPre12 N E r tx) pc
      (k23Own3 N E r tx) := by
  cases pc with
  | error e => exact .stop fun σ => genK23_next_error plan env σ₀ hr htx e σ
  | ok p =>
    by_cases hlt : tx < N
    · exact genK23_uwalk_lt_tlY3 plan env σ₀ hS hr htx hlt hNE hs (k23Sync3 N r tx)
        (fun σ σ' σ₂ σ₃ σ₄ x => genK23_uwalk71_ltY3 plan env σ₀ hr htx hlt σ σ' σ₂ σ₃ σ₄ x)
    · rw [k23Own3_ge (show N ≤ tx by omega), ← List.append_nil (k23Own2 N E r tx)]
      exact genK23_uwalk_geY3 plan env σ₀ hS hr htx (by omega) hs [] (fun _ _ _ _ _ _ => .nil _)

/-- CANDIDATE (round 25). **The run-to-trace link up to `k23Own3`, with no part 3**: in every run,
the entries of a CTA 0 thread and `k23Own3` are prefix-comparable, if in every run, whenever the
thread is ready, `K23SegPre12` holds at that memory for the next walked entry. -/
theorem genK23_cta0_link3H (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) {σ : DistState}
    (hSeg : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      ∀ y w, ownOf (genAgent r 0 tx) c.trace ++ y :: w = k23Own3 N E r tx → K23SegPre12 N E r tx y c.mem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    ownOf (genAgent r 0 tx) f.trace <+: k23Own3 N E r tx ∨ k23Own3 N E r tx <+: ownOf (genAgent r 0 tx) f.trace :=
  (Run.k23_ownWalkYP (G := fun _ => K23SegPre12 N E r tx) (genK23_threads plan env σ₀ N E C A T)
    (fun pc hs => genK23_uwalk3Y3 plan env σ₀ hS hr htx hNE pc hs)
    (fun sched c hc pc hpc y _ hy => hSeg sched c hc pc hpc y _ hy) run).1

/-- CANDIDATE (round 25). **`K23SegPre12` holds at every memory of every run** from `σ`, under the
input premise `K23NTIn` (the `num_tokens_*` frame `genK23_nt_frameS`). -/
theorem genK23_segPre12_run (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σ : DistState}
    (hin : ∀ r tx, r < N → tx < 128 → K23NTIn N E r tx σ) {r tx : Nat} (hr : r < N) (htx : tx < 128)
    {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c)
    (y : Agent × Event) : K23SegPre12 N E r tx y c.mem := by
  have fr := fun q hq => genK23_nt_frameS plan env σ₀ hN run (q := q) hq
  refine ⟨fun _ hlt => ?_, fun v hv _ hlt => ?_⟩
  · rw [fr _ (not_notNT_rank r tx)]; exact (hin r tx hr htx).1 hlt
  · rw [fr _ (not_notNT_expert r _)]; exact (hin r tx hr htx).2 v hv hlt

/-- Round 25. `k23Own3` is a prefix of `k23Own5`. -/
theorem k23Own3_prefix5 (N E r tx : Nat) : k23Own3 N E r tx <+: k23Own5 N E r tx :=
  ⟨k23Seg87 r tx ++ k23Seg99 N r tx, by simp [k23Own5, k23Own4]⟩

/-- CANDIDATE (round 25). **`k23_mid_of_arr` for a trace prefix-comparable with `k23Own3`.** -/
theorem k23_mid_of_arr3 {N E r tx : Nat} {X : Trace} (hX : X <+: k23Own3 N E r tx ∨ k23Own3 N E r tx <+: X)
    (h2 : 2 ≤ Trace.arrivals X (genAgent r 0 tx) (BlocksCut.counter 0)) :
    ∀ y ∈ k23Mid N E r tx, y ∈ X := by
  rcases hX with hX | hX
  · exact k23_mid_of_arr (hX.trans (k23Own3_prefix5 N E r tx)) h2
  · intro y hy
    exact hX.subset (by simp [k23Own3, k23Own, hy])

/-- CANDIDATE (round 25). **`k23_order70` with each CTA 0 thread's entries prefix-comparable with
`k23Own3`** instead of a prefix of `k23Own5`. -/
theorem k23_order70_3 {P : Type} {l : Launch P} {N E r tx : Nat} (hro : K23Roster N l) {X : Trace}
    (disc : RosterDiscipline l X)
    (hheld : ∀ pre a cmp n m post, X = pre ++ (a, .wait (BlocksCut.counter 0) cmp n m) :: post →
      cmp.holds (Counter.value l.initialCount pre (BlocksCut.counter 0)) n)
    (hown : ∀ j t, j < N → t < 128 →
      ownOf (genAgent j 0 t) X <+: k23Own3 N E j t ∨ k23Own3 N E j t <+: ownOf (genAgent j 0 t) X)
    (hr : r < N) {pre post : Trace}
    (tr : X = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: post) :
    ∀ j t, j < N → t < 128 → ∀ y ∈ k23Mid N E j t, y ∈ pre := by
  obtain ⟨⟨L, hL, -, len, -, mem⟩, -⟩ := hro
  have barrier : (BlocksCut.counter 0).IsBarrier := by simp [BlocksCut.counter, Counter.IsBarrier]
  have hev : BlocksCut.half Bool.true 0 (128 * N) 3 =
      .wait (BlocksCut.counter 0) .ge (2 * (128 * N)) .plain := by
    simp [BlocksCut.half]
  rw [hev] at tr
  obtain ⟨-, -, -, hn⟩ := (disc pre _ post tr _ barrier).2 .ge _ .plain L rfl hL
  simp only at hn
  rw [len] at hn
  have h2 : Trace.arrivals pre (genAgent r 0 tx) (BlocksCut.counter 0) = 2 :=
    (Nat.eq_of_mul_eq_mul_right (by omega : 0 < 128 * N) hn).symm
  intro j t hj ht y hy
  have lag := k23_noLag disc hheld barrier hL pre _ .ge _ .plain post tr (genAgent j 0 t) (mem j t hj ht)
  have hpX : ownOf (genAgent j 0 t) pre <+: ownOf (genAgent j 0 t) X := by
    rw [tr]
    simp only [ownOf, List.filter_append]
    exact List.prefix_append _ _
  have hp : ownOf (genAgent j 0 t) pre <+: k23Own3 N E j t ∨ k23Own3 N E j t <+: ownOf (genAgent j 0 t) pre := by
    rcases hown j t hj ht with h | h
    · exact .inl (hpX.trans h)
    · rcases Nat.le_total (ownOf (genAgent j 0 t) pre).length (k23Own3 N E j t).length with hl | hl
      · exact .inl (List.prefix_of_prefix_length_le hpX h hl)
      · exact .inr (List.prefix_of_prefix_length_le h hpX hl)
  have := k23_mid_of_arr3 hp (by rw [k23_arrivals_own]; omega) y hy
  exact (List.mem_filter.1 this).1

/-- CANDIDATE (round 25). **The `DD:70` rendezvous order for the generated launch, with no column
premise.** As `genK23_order70`, with `K23GrpNT`, `K23SegCol`, `K23GrpColR` and `K23MixIn` all
gone: in every run from `σ` with `K23NTIn` and the roster discipline of the whole trace
(`hdisc`), the `DD:70` return of thread `(r, tx)` of CTA 0 comes after every rank's `DD:66` and
`DD:68` stores and `DD:70` word release. `genK23_order70` is kept. Possibly vacuous (hdisc). Not
covered: `hdisc` for the CTAs `bx ≥ 1` (held for #2887). -/
theorem genK23_order70H (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hNE : N ≤ E)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hin : ∀ r tx, r < N → tx < 128 → K23NTIn N E r tx σ)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hdisc : RosterDiscipline (genK23Launch plan env σ₀ N E C A T) f.trace)
    {r tx : Nat} (hr : r < N) {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: post) :
    ∀ j t, j < N → t < 128 → ∀ y ∈ k23Mid N E j t, y ∈ pre :=
  k23_order70_3 hro hdisc (fun _ _ _ _ _ _ e => Run.waits_held run e (by intro p h; simp [BlocksCut.counter] at h))
    (fun j t hj ht => genK23_cta0_link3H plan env σ₀ hS hj ht hNE
      (fun _ _ hc _ _ y _ _ => genK23_segPre12_run plan env σ₀
        (by have := hS.2.1; unfold int32Limit; omega) hin hj ht hc y) run) hr tr

/-- CANDIDATE (round 25). **`genK23_order70H` at `N = 2`**: only the whole-trace discipline
`hdisc` remains. Possibly vacuous (hdisc). -/
theorem genK23_order70_N2H (e : Dist.Launch Unit) (σ₀ : DistState)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched f)
    (hdisc : RosterDiscipline (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) f.trace)
    {r tx : Nat} (hr : r < 2) {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * 2) 3) :: post) :
    ∀ j t, j < 2 → t < 128 → ∀ y ∈ k23Mid 2 2 j t, y ∈ pre :=
  genK23_order70H k23N2Plan (k23N2Env e) σ₀ (by norm_num [K23Sizes]) (by norm_num)
    (k23N2_roster_sat e σ₀) (fun r tx _ _ => (k23N2_inputs r tx).1) run hdisc hr tr

#axiomsClean genK23_uwalk_itersY3
#axiomsClean genK23_uwalk_lt_tlY3
#axiomsClean genK23_uwalk_geY3
#axiomsClean genK23_uwalk71_ltY3
#axiomsClean genK23_uwalk3Y3
#axiomsClean genK23_cta0_link3H
#axiomsClean genK23_segPre12_run
#axiomsClean k23Own3_prefix5
#axiomsClean k23_mid_of_arr3
#axiomsClean k23_order70_3
#axiomsClean genK23_order70H
#axiomsClean genK23_order70_N2H
#print axioms genK23_uwalk_itersY3
#print axioms genK23_uwalk_lt_tlY3
#print axioms genK23_uwalk_geY3
#print axioms genK23_uwalk71_ltY3
#print axioms genK23_uwalk3Y3
#print axioms genK23_cta0_link3H
#print axioms genK23_segPre12_run
#print axioms k23Own3_prefix5
#print axioms k23_mid_of_arr3
#print axioms k23_order70_3
#print axioms genK23_order70H
#print axioms genK23_order70_N2H


/-! ## Round 25: the code facts under `K23SegCol` (step 2, syntactic part)

`program_segment_cells` (#3001) bounds a segment's writes by the indexed stores and calls of the
remaining code at a frame that pins `P`, provided no statement of that code binds a name of `P`.
After the first segment (`occ0`, `factsL`, `tidL`, `DD:57`) the remaining code of every K23 cursor
comes from the `bx` branch `k23BrW`. Two facts of that code, by `decide`: no statement of it, at
any depth, binds `tx`, `rank`, `per_rank_buffer` or `per_expert_buffer`; and its only indexed store
into either column buffer is an update of `per_rank_buffer` (the `DD:75` prefix sum
`per_rank_buffer[i, tx] += per_rank_buffer[i - 1, tx]`). Not yet shown: the closure of
`NoPinBind` through the walk and the cuts (the replayed prefix of a unit iteration is rebuilt from
the frame, not taken from the code), and the run invariant `Pinned`. -/

/-- CANDIDATE (round 25). **The `bx` branch binds no pinned name**: for any pin list `P` whose
names are among `tx`, `rank`, `per_rank_buffer` and `per_expert_buffer`, no statement of
`k23BrW`, at any depth, binds a name of `P`. -/
theorem k23BrW_noPinBind {tx : Nat} {P : List (Name × Expr.Scalar)}
    (hP : ∀ x ∈ P, x.1 = `tx ∨ x.1 = `rank ∨ x.1 = `per_rank_buffer ∨ x.1 = `per_expert_buffer) :
    NoPinBind P (Statement.subsL [k23BrW tx]) := by
  have h : (Statement.subsL [k23BrW tx]).all (fun s => s.binders.all (fun n =>
      n != `tx && n != `rank && n != `per_rank_buffer && n != `per_expert_buffer)) = Bool.true := by
    rw [show k23BrW tx = k23BrWv (.boolean (WarpOps.elected 32 0 tx)) from rfl]
    generalize WarpOps.elected 32 0 tx = b
    cases b <;> decide +kernel
  intro s hs n hn v hv
  have h1 := List.all_eq_true.1 (List.all_eq_true.1 h s hs) n hn
  rcases hP _ hv with e | e | e | e <;> simp only at e <;> subst e <;> simp at h1

/-- CANDIDATE (round 25). **The column stores of the `bx` branch**: no statement of `k23BrW`, at
any depth, assigns an indexed cell of `per_rank_buffer` or `per_expert_buffer`, or updates one of
`per_expert_buffer`. So an indexed store of the code into a column buffer is an update of
`per_rank_buffer` (`DD:75`). -/
theorem k23BrW_colStoreAt {tx : Nat} {n : Name} {cs : List Index}
    (h : StoreAt (Statement.subsL [k23BrW tx]) n cs) (hn : n = `per_rank_buffer ∨ n = `per_expert_buffer) :
    n = `per_rank_buffer ∧ ∃ o x, Statement.update (.index n cs) o x ∈ Statement.subsL [k23BrW tx] := by
  have hc : (Statement.subsL [k23BrW tx]).all (fun s => match s with
      | .assign (.index m _) _ => !(m == `per_rank_buffer || m == `per_expert_buffer)
      | .update (.index m _) _ _ => !(m == `per_expert_buffer)
      | _ => Bool.true) = Bool.true := by
    rw [show k23BrW tx = k23BrWv (.boolean (WarpOps.elected 32 0 tx)) from rfl]
    generalize WarpOps.elected 32 0 tx = b
    cases b <;> decide +kernel
  rcases h with ⟨x, hx⟩ | ⟨o, x, hx⟩
  · have := List.all_eq_true.1 hc _ hx
    rcases hn with rfl | rfl <;> simp at this
  · have := List.all_eq_true.1 hc _ hx
    rcases hn with rfl | rfl
    · exact ⟨rfl, o, x, hx⟩
    · simp at this

#axiomsClean k23BrW_noPinBind
#axiomsClean k23BrW_colStoreAt
#print axioms k23BrW_noPinBind
#print axioms k23BrW_colStoreAt


/-! ## Round 26: the pinned names are never bound again (`NoPinBind` along every run)

`NPB Ns l`: no statement of `l`, at any depth, binds or rebinds a name of `Ns` (`pinQ`: its
`binders` and its `Macro.rebinds`). It implies `NoPinBind P (subsL l)` for every pin list `P`
named in `Ns` (`npb_noPinBind`). The walk and the cuts keep it, restating the round 22 `NCL`
closure. The one new step is the replayed prefix `Rb` of a unit iteration, which `scopeStop`
rebuilds from the frame: **the frame lemma** (`walkL_npb`, second part) says the names a walk
of a loop body adds are names the body rebinds (`stmtFx_names`, #2804 P10), and the loop
variable is the loop's binder (`dynamic_binder`), so `Rb` binds none of `Ns` either. -/

/-- Round 26. `s` itself binds or rebinds a name of `Ns`. -/
def pinQ (Ns : List Name) (s : Statement) : Bool :=
  (s.binders ++ Macro.rebinds s).any fun n => decide (n ∈ Ns)

/-- Round 26. No statement of `l`, at any depth, binds or rebinds a name of `Ns`. -/
def NPB (Ns : List Name) (l : List Statement) : Prop :=
  Macro.anyNestedList (pinQ Ns) l = Bool.false

section
variable {Ns : List Name}

theorem npb_nil : NPB Ns [] := rfl

theorem npb_cons {s : Statement} {l : List Statement} :
    NPB Ns (s :: l) ↔ Macro.anyNested (pinQ Ns) s = Bool.false ∧ NPB Ns l := by
  simp only [NPB, Macro.anyNestedList, Bool.or_eq_false_iff]

theorem npb_tail {s : Statement} {l : List Statement} (h : NPB Ns (s :: l)) : NPB Ns l :=
  (npb_cons.1 h).2

theorem npb_append : ∀ {l m : List Statement}, NPB Ns (l ++ m) ↔ NPB Ns l ∧ NPB Ns m
  | [], m => by simp [npb_nil]
  | s :: ss, m => by
    rw [List.cons_append, npb_cons, npb_cons, npb_append]
    exact and_assoc.symm

theorem pinQ_false {s : Statement} (h : pinQ Ns s = Bool.false) :
    ∀ n ∈ s.binders ++ Macro.rebinds s, n ∉ Ns :=
  fun n hn hm => List.any_eq_false.1 h n hn (decide_eq_true hm)

theorem pinQ_of {s : Statement} (h : ∀ n ∈ s.binders ++ Macro.rebinds s, n ∉ Ns) :
    pinQ Ns s = Bool.false :=
  List.any_eq_false.2 fun n hn hm => h n hn (of_decide_eq_true hm)

/-- Round 26. The names `l` rebinds are outside `Ns`. -/
theorem npb_rebinds : ∀ {l : List Statement}, NPB Ns l → ∀ n ∈ Macro.rebindsList l, n ∉ Ns
  | [], _, n, hn => by simp [Macro.rebindsList] at hn
  | s :: ss, h, n, hn => by
    obtain ⟨h1, h2⟩ := npb_cons.1 h
    simp only [Macro.rebindsList, List.mem_append] at hn
    rcases hn with hn | hn
    · exact pinQ_false (anyNested_false_self h1) n (List.mem_append_right _ hn)
    · exact npb_rebinds h2 n hn

mutual
theorem anyNested_subs {q : Statement → Bool} :
    ∀ (s : Statement), Macro.anyNested q s = Bool.false → ∀ t ∈ s.subs, q t = Bool.false
  | .branch c yes no, h, t, ht => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp only [Statement.subs, List.mem_cons, List.mem_append] at ht
    rcases ht with rfl | ht | ht
    · exact h.1.1
    · exact anyNestedList_subsL yes h.1.2 t ht
    · exact anyNestedList_subsL no h.2 t ht
  | .loop bs it args body, h, t, ht => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp only [Statement.subs, List.mem_cons] at ht
    rcases ht with rfl | ht
    · exact h.1
    · exact anyNestedList_subsL body h.2 t ht
  | .kernel g bs body, h, t, ht => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp only [Statement.subs, List.mem_cons] at ht
    rcases ht with rfl | ht
    · exact h.1
    · exact anyNestedList_subsL body h.2 t ht
  | .role n body, h, t, ht => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp only [Statement.subs, List.mem_cons] at ht
    rcases ht with rfl | ht
    · exact h.1
    · exact anyNestedList_subsL body h.2 t ht
  | .whileLoop c body, h, t, ht => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp only [Statement.subs, List.mem_cons] at ht
    rcases ht with rfl | ht
    · exact h.1
    · exact anyNestedList_subsL body h.2 t ht
  | .assign .., h, t, ht | .annotate .., h, t, ht | .update .., h, t, ht | .invoke .., h, t, ht
  | .ret .., h, t, ht | .assertStatic .., h, t, ht | .breakLoop, h, t, ht
  | .continueLoop, h, t, ht => by
    simp only [Statement.subs, List.mem_singleton] at ht
    subst ht
    exact h

theorem anyNestedList_subsL {q : Statement → Bool} :
    ∀ (l : List Statement), Macro.anyNestedList q l = Bool.false → ∀ t ∈ Statement.subsL l, q t = Bool.false
  | [], _, t, ht => by simp [Statement.subsL] at ht
  | s :: ss, h, t, ht => by
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at h
    simp only [Statement.subsL, List.mem_append] at ht
    rcases ht with ht | ht
    · exact anyNested_subs s h.1 t ht
    · exact anyNestedList_subsL ss h.2 t ht
end

/-- CANDIDATE (round 26). `NPB` gives the premise `NoPinBind` of `program_segment_cells`. -/
theorem npb_noPinBind {P : List (Name × Expr.Scalar)} (hP : ∀ x ∈ P, x.1 ∈ Ns) {l : List Statement}
    (h : NPB Ns l) : NoPinBind P (Statement.subsL l) := by
  intro s hs n hn v hv
  exact pinQ_false (anyNestedList_subsL l h s hs) n (List.mem_append_left _ hn) (hP _ hv)

theorem npb_unit {i : Name} {v : Nat} {B : List Statement} :
    Macro.anyNested (pinQ Ns) (Unroll.unit i v B) = Bool.false ↔ i ∉ Ns ∧ NPB Ns B := by
  have hb : (Unroll.unit i v B).binders = [i] := by
    show (match (Unroll.unit i v B).loopForm with
      | .ok l => l.ranges.map (·.binder) | .error _ => []) = [i]
    rw [Unroll.unit_loopForm]; rfl
  have hr : Macro.rebinds (Unroll.unit i v B) = [i] ++ Macro.rebindsList B := by
    simp [Unroll.unit, Macro.rebinds, Params.argumentsCoords, Params.valueCoords]
  have e : Macro.anyNested (pinQ Ns) (Unroll.unit i v B) =
      (pinQ Ns (Unroll.unit i v B) || Macro.anyNestedList (pinQ Ns) B) := rfl
  rw [e, Bool.or_eq_false_iff]
  constructor
  · rintro ⟨h1, h2⟩
    exact ⟨pinQ_false h1 i (by rw [hb]; simp), h2⟩
  · rintro ⟨hi, hB⟩
    refine ⟨pinQ_of fun n hn => ?_, hB⟩
    rw [hb, hr] at hn
    simp only [List.mem_append, List.mem_singleton] at hn
    rcases hn with rfl | rfl | hn
    · exact hi
    · exact hi
    · exact npb_rebinds hB n hn

theorem npb_units {i : Name} {B : List Statement} (hi : i ∉ Ns) (hB : NPB Ns B) :
    ∀ vs, NPB Ns (Unroll.units i B vs)
  | [] => npb_nil
  | v :: vs => show NPB Ns (Unroll.unit i v B :: Unroll.units i B vs) from
      npb_cons.2 ⟨npb_unit.2 ⟨hi, hB⟩, npb_units hi hB vs⟩

theorem npb_branch {c : Value} {yes no : List Statement}
    (h : Macro.anyNested (pinQ Ns) (.branch c yes no) = Bool.false) : NPB Ns yes ∧ NPB Ns no := by
  simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
  exact ⟨h.1.2, h.2⟩

theorem npb_dynamic {cells signals : List Name} {s : Statement} {l : LoopForm} {i : Name}
    {B : List Statement} (h : Unroll.dynamicCells? cells signals s = some (l, i, B))
    (hs : Macro.anyNested (pinQ Ns) s = Bool.false) : NPB Ns B ∧ i ∉ Ns := by
  refine ⟨?_, pinQ_false (anyNested_false_self hs) i
    (List.mem_append_left _ (Unroll.dynamicCells_binder h))⟩
  cases s with
  | loop bs it args body =>
    simp only [Unroll.dynamicCells?] at h
    repeat' split at h
    all_goals (try cases h)
    all_goals (simp only [Macro.anyNested, Bool.or_eq_false_iff] at hs; exact hs.2)
  | _ => simp [Unroll.dynamicCells?] at h

theorem npb_dropWhile (p : Statement → Bool) : ∀ {l : List Statement}, NPB Ns l → NPB Ns (l.dropWhile p)
  | [], h => h
  | s :: ss, h => by
    simp only [List.dropWhile]
    split
    · exact npb_dropWhile p (npb_tail h)
    · exact h

/-- Round 26. A replayed binding prefix binds only the names it replays. -/
theorem npb_mapM {g : Name × Expr.Scalar → Option Statement}
    (hg : ∀ x s, g x = some s → x.1 ∉ Ns → Macro.anyNested (pinQ Ns) s = Bool.false) :
    ∀ (Y : List (Name × Expr.Scalar)) (Rb : List Statement), Y.mapM g = some Rb →
      (∀ x ∈ Y, x.1 ∉ Ns) → NPB Ns Rb
  | [], Rb, h, _ => by
    simp only [List.mapM_nil, pure, Option.some.injEq] at h
    subst h; exact npb_nil
  | y :: Y, Rb, h, hY => by
    simp only [List.mapM_cons] at h
    cases hy : g y with
    | none => simp [hy] at h
    | some b =>
      cases hr : List.mapM g Y with
      | none => simp [hy, hr] at h
      | some bs =>
        simp only [hy, hr, bind, Option.bind, pure, Option.some.injEq] at h
        subst h
        exact npb_cons.2 ⟨hg y b hy (hY y (by simp)), npb_mapM hg Y bs hr fun x hx => hY x (by simp [hx])⟩

open private int32Lit from VeriTile.TileLang.Scale.CursorLoop in
/-- Round 84. Main's `int32` replay literal (`replayWith?`) mentions no coordinate name. -/
theorem valueCoords_int32Lit (z : Int) : Params.valueCoords (int32Lit z) = [] := by
  unfold int32Lit; split <;> rfl

open private int64Lit from VeriTile.TileLang.Scale.CursorLoop in
/-- Round 84. Main's `.int64` replay value (`replayWith?`) mentions no coordinate name. -/
theorem valueCoords_int64Lit (w : Name) (z : Int) : Params.valueCoords (int64Lit w z) = [] := by
  unfold int64Lit
  split <;> simp [Params.valueCoords, valueCoords_int32Lit]

theorem npb_replay {base : List (Name × Expr.Scalar)} {skip : Name} {X : List (Name × Expr.Scalar)}
    {Rb : List Statement}
    (h : Unroll.replayWith? base skip X = some Rb) (hX : ∀ x ∈ X, x.1 ∉ Ns) : NPB Ns Rb := by
  unfold Unroll.replayWith? at h
  refine npb_mapM ?_ X.reverse Rb h fun x hx => hX x (List.mem_reverse.1 hx)
  rintro ⟨n, w⟩ s hs hn
  cases w <;> simp only [reduceCtorEq, Option.some.injEq, Option.map_eq_some_iff] at hs
  all_goals first | subst hs | (obtain ⟨_, -, hs⟩ := hs; subst hs)
  all_goals
    show pinQ Ns _ = Bool.false
    refine pinQ_of fun m hm => ?_
    simp only [Statement.binders, Macro.rebinds, Params.placeCoords, Params.valueCoords,
      Params.argumentsCoords, valueCoords_int32Lit, valueCoords_int64Lit, List.mem_append, List.mem_singleton, List.append_nil] at hm
  all_goals first
    | (rcases hm with rfl | rfl <;> exact hn)
    | (split at hm <;> simp [Params.valueCoords] at hm <;> (subst hm; exact hn))

/-- Round 26. A `scopeStop` continuation is the replay of the scope's new names, then the rest. -/
theorem scopeStop_replay {ctx : Worker} {i : Name} {v : Nat} {h g : Expr.Frame}
    {r B : List Statement} (hs : Unroll.scopeStop ctx i v h g r = .ok B) :
    ∃ Rb, Unroll.replayWith? h.names i (g.names.take (g.names.length - (h.names.length + 1))) =
      some Rb ∧ B = Rb ++ r := by
  unfold Unroll.scopeStop at hs
  split at hs
  · rename_i Rb hRb
    refine ⟨Rb, hRb, ?_⟩
    split at hs
    · split at hs
      · split at hs
        · cases hs; rfl
        · cases hs
      · cases hs
    · cases hs
  · cases hs

end

/-! ### The frame lemma and one walk -/

/-- Round 26. A walk of `l` leaves statements with no binding of `Ns`, and the names it adds are
names `l` rebinds. -/
def WalkNPB (Ns : List Name) (l : List Statement) (W : Walk) : Prop :=
  ∀ f g r, W.run f = .ok (g, r) → NPB Ns r ∧ NamesFrom (Macro.rebindsList l) f g

section
variable {Ns : List Name}

theorem dynK_npb {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit} {i : Name} {B : List Statement}
    {Wb : Walk} {after : List Statement} {K : Walk} (hK : WalkNPB Ns after K)
    (hB : WalkNPB Ns B Wb) (hBc : NPB Ns B) (hA : NPB Ns after) (hi : i ∉ Ns) :
    ∀ vs, WalkNPB Ns after (Unroll.dynK ctx signals chk i B Wb after K vs)
  | [] => hK
  | v :: vs => by
    intro f g r h
    obtain ⟨⟨g0, r0⟩, hgr, hk⟩ := Expr.bind_ok h
    obtain ⟨h0, hn0⟩ := hB _ _ _ hgr
    cases r0 with
    | nil =>
      have hk' : (Unroll.dynK ctx signals chk i B Wb after K vs).run { f with memory := g0.memory } =
          .ok (g, r) := hk
      obtain ⟨h1, h2⟩ := dynK_npb hK hB hBc hA hi vs _ _ _ hk'
      exact ⟨h1, h2⟩
    | cons t S =>
      simp only [Unroll.iterCont] at hk
      split at hk
      · obtain ⟨B', hB', hl⟩ := Expr.bind_ok hk
        obtain ⟨-, -, hr⟩ := Walk.map_ok hl
        cases hr
        obtain ⟨Rb, hRb, rfl⟩ := scopeStop_replay hB'
        obtain ⟨bs, hbs, hbsN⟩ := hn0
        have e1 : g0.names.take (g0.names.length - (f.names.length + 1)) = bs := by
          rw [hbs]; simp [Unroll.enter]
        rw [e1] at hRb
        refine ⟨npb_cons.2 ⟨npb_unit.2 ⟨hi, npb_append.2 ⟨npb_replay hRb
          (fun x hx => npb_rebinds hBc _ (hbsN x hx)), h0⟩⟩,
          npb_append.2 ⟨npb_units hi hBc vs, hA⟩⟩, NamesFrom.refl rfl⟩
      · cases hk

/-- Round 26. A top-level statement the walk runs in its segment (no stop, no unrolled loop,
no branch). The start code binds `tx` and `rank` in such statements before the `bx` branch. -/
def plainTop (signals : List Name) (s : Statement) : Bool :=
  !Unroll.stop signals s && !Macro.anyNested (Unroll.stop signals) s &&
    (match s with | .branch .. => Bool.false | _ => Bool.true)

/-- Round 84. A statement that hides no stop is no unrolled loop, for every list of admitted
header cells (main's walk asks `Unroll.dynamicCells?` with the thread's scalar cells). -/
theorem dynamicCells_none_of {cells signals : List Name} {s : Statement}
    (h : Macro.anyNested (Unroll.stop signals) s = Bool.false) :
    Unroll.dynamicCells? cells signals s = none := by
  cases s with
  | loop bs it args body =>
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    unfold Unroll.dynamicCells?
    repeat' split
    all_goals simp_all
  | _ => simp [Unroll.dynamicCells?]

/-- Round 84. `plainTop` without `unitHead?` (well-founded on main, so not evaluated by `rfl`): a
statement with no nested body that is no site. -/
def plainTopC (signals : List Name) : Statement → Bool
  | .loop .. | .branch .. | .kernel .. | .role .. | .whileLoop .. => Bool.false
  | s => !Cursor.site signals s

theorem plainTop_of_C {signals : List Name} {s : Statement} (h : plainTopC signals s = Bool.true) :
    plainTop signals s = Bool.true := by
  cases s
  all_goals first
    | (simp [plainTopC] at h; done)
    | simp_all [plainTopC, plainTop, Unroll.stop, Macro.anyNested, Unroll.unitHead?]

theorem dropWhile_pre {α : Type} {q : α → Bool} : ∀ (pre : List α) (b : α) (rest : List α),
    pre.all q = Bool.true → q b = Bool.false → (pre ++ b :: rest).dropWhile q = b :: rest
  | [], b, rest, _, hb => by simp [List.dropWhile, hb]
  | a :: as, b, rest, h, hb => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    simp only [List.cons_append, List.dropWhile, h.1]
    exact dropWhile_pre as b rest h.2 hb

theorem anyNested_of_dynamicCells {cells signals : List Name} {s : Statement}
    {x : LoopForm × Name × List Statement} (h : Unroll.dynamicCells? cells signals s = some x) :
    Macro.anyNested (Unroll.stop signals) s = Bool.true := by
  cases hn : Macro.anyNested (Unroll.stop signals) s
  · rw [dynamicCells_none_of hn] at h; cases h
  · rfl

theorem npb_drop_of {signals : List Name} {l : List Statement} (h : NPB Ns l) :
    NPB Ns (l.dropWhile (plainTop signals)) := npb_dropWhile _ h

theorem drop_cons_neg {signals : List Name} {s : Statement} {l : List Statement}
    (h : plainTop signals s = Bool.false) : (s :: l).dropWhile (plainTop signals) = s :: l := by
  simp [List.dropWhile, h]

/-- CANDIDATE (round 26). **The frame lemma, and `NPB` through the walk of a statement list**:
a walk of `l` leaves statements with no binding of `Ns` if `l` has none, and the names it adds
to the frame are names `l` rebinds. In particular the names a walk of a loop body adds are
names the body rebinds, so the replayed prefix of a unit-iteration stop binds none of `Ns`. -/
theorem walkL_npb (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library) :
    ∀ l after K, (NPB Ns (after.dropWhile (plainTop signals)) → WalkNPB Ns after K) →
      NPB Ns ((l ++ after).dropWhile (plainTop signals)) →
        WalkNPB Ns (l ++ after) (Unroll.walkL ctx signals chk l after K lib) :=
  Unroll.walkL_rec ctx signals chk lib
    (fun W l => NPB Ns (l.dropWhile (plainTop signals)) → WalkNPB Ns l W)
    (fun s after hs hN' f g r h => by
      obtain ⟨-, -, he⟩ := Walk.map_ok h
      cases he
      rw [drop_cons_neg (by simp [plainTop, hs])] at hN'
      exact ⟨hN', NamesFrom.refl rfl⟩)
    (fun e _ _ f g r h => by cases h)
    (fun s after K hK hN' f g r h => by
      obtain ⟨f1, h1, h2⟩ := Expr.bind_ok h
      have hA : NPB Ns (after.dropWhile (plainTop signals)) := by
        cases hp : plainTop signals s
        · rw [drop_cons_neg hp] at hN'
          exact npb_drop_of (npb_tail hN')
        · simpa [List.dropWhile, hp] using hN'
      obtain ⟨hr, hn⟩ := hK hA f1 g r h2
      exact ⟨hr, ((stmtFx_names ctx lib s f f1 h1).mono fun n hn => by
        simp [Macro.rebindsList, hn]).trans (hn.mono fun n hn => by simp [Macro.rebindsList, hn])⟩)
    (fun c yes no after K k hb hv hP hN' f g r h => by
      obtain ⟨v, -, hk⟩ := Expr.bind_ok h
      by_cases hv' : ∃ b : Bool, v = .boolean b
      · obtain ⟨b, rfl⟩ := hv'
        rw [hb] at hk
        rw [drop_cons_neg (by simp [plainTop])] at hN'
        obtain ⟨h1, h2⟩ := npb_cons.1 hN'
        obtain ⟨hy, hn⟩ := npb_branch h1
        have ha : NPB Ns (if b then yes else no) := by cases b <;> simpa
        obtain ⟨hr, hnm⟩ := hP b (npb_drop_of (npb_append.2 ⟨ha, h2⟩)) f g r hk
        exact ⟨hr, hnm.mono (Leaves.rebindsList (.arm (c := c) b (.refl _)))⟩
      · rw [hv v fun b h => hv' ⟨b, h⟩] at hk
        cases hk)
    (fun s after K l i B hd hK hB hN' f g r h => by
      obtain ⟨vs, -, hk⟩ := Expr.bind_ok h
      rw [drop_cons_neg (by simp [plainTop, anyNested_of_dynamicCells hd])] at hN'
      obtain ⟨h1, h2⟩ := npb_cons.1 hN'
      obtain ⟨hBc, hi⟩ := npb_dynamic hd h1
      obtain ⟨hr, hn⟩ := dynK_npb (hK (npb_drop_of h2)) (hB (npb_drop_of hBc)) hBc h2 hi vs f g r hk
      exact ⟨hr, hn.mono fun n hn => by simp [Macro.rebindsList, hn]⟩)
    (fun _ f g r h => by
      obtain ⟨-, -, he⟩ := Walk.map_ok h
      cases he
      exact ⟨npb_nil, NamesFrom.refl rfl⟩)

theorem rest_drop {signals : List Name} : ∀ l : List Statement,
    l.dropWhile (fun s => !Cursor.site signals s) =
      (l.dropWhile (plainTop signals)).dropWhile (fun s => !Cursor.site signals s)
  | [] => rfl
  | s :: ss => by
    cases hp : plainTop signals s
    · rw [drop_cons_neg hp]
    · have hs : Cursor.site signals s = Bool.false := by
        simp only [plainTop, Unroll.stop, Bool.and_eq_true, Bool.not_eq_true'] at hp
        exact (Bool.or_eq_false_iff.1 hp.1.1).1
      simp only [List.dropWhile, hp, hs, Bool.not_false]
      exact rest_drop ss

/-- CANDIDATE (round 26). **A walk keeps `NPB`**: the statements a walk of `p` leaves bind no
name of `Ns` if `p.todo` binds none. -/
theorem walk_npb {ctx : Worker} {lib : Ops.Library} (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (hN : NPB Ns (p.todo.dropWhile (plainTop p.signals))) :
    ∀ f g r, (Unroll.walk ctx layout p lib).run f = .ok (g, r) → NPB Ns r := by
  unfold Unroll.walk
  split
  · intro f g r h
    obtain ⟨f0, -, h1⟩ := Expr.bind_ok h
    have hw := walkL_npb (Ns := Ns) ctx p.signals (Unroll.check ctx layout p) lib p.todo []
      (Walk.leaf (Unroll.check ctx layout p []) []) (fun _ f g r h => by
        obtain ⟨-, -, he⟩ := Walk.map_ok h
        cases he
        exact ⟨npb_nil, NamesFrom.refl rfl⟩)
      (by simpa using hN)
    exact (hw f0 g r h1).1
  · intro f g r h
    have h' : (fun x => (x, p.rest)) <$> (p.checkedEffect ctx layout lib).run f = .ok (g, r) := h
    cases hc : (p.checkedEffect ctx layout lib).run f with
    | error e => rw [hc] at h'; cases h'
    | ok g0 =>
    rw [hc] at h'
    cases h'
    rw [show p.rest = (p.todo.dropWhile (plainTop p.signals)).dropWhile (fun s => !Cursor.site p.signals s)
      from rest_drop p.todo] 
    exact npb_dropWhile _ hN

end

/-! ### One cut keeps `NPB` (restating the round 22 `NCL` cuts) -/

section
variable {Ns : List Name}

theorem coords_of_arg {args : List Argument} {v : Value}
    (h : Argument.pos v ∈ args ∨ ∃ k, Argument.keyword k v ∈ args) :
    ∀ n ∈ Params.valueCoords v, n ∈ Params.argumentsCoords args := by
  induction args with
  | nil => rcases h with h | ⟨k, h⟩ <;> simp at h
  | cons a as ih =>
    intro n hn
    cases a with
    | pos w =>
      simp only [Params.argumentsCoords, List.mem_append]
      rcases h with h | ⟨k, h⟩
      · rcases List.mem_cons.1 h with e | h
        · cases e; exact .inl hn
        · exact .inr (ih (.inl h) n hn)
      · rcases List.mem_cons.1 h with e | h
        · cases e
        · exact .inr (ih (.inr ⟨k, h⟩) n hn)
    | keyword k' w =>
      simp only [Params.argumentsCoords, List.mem_append]
      rcases h with h | ⟨k, h⟩
      · rcases List.mem_cons.1 h with e | h
        · cases e
        · exact .inr (ih (.inl h) n hn)
      · rcases List.mem_cons.1 h with e | h
        · cases e; exact .inl hn
        · exact .inr (ih (.inr ⟨k, h⟩) n hn)

theorem resolveSt_npb {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (tl : NPB Ns q.todo) (h : q.resolveSt a args = .ok n) :
    Cursor.Conts (fun q' => NPB Ns q'.todo) n := by
  obtain ⟨x, rfl, -⟩ := resolveSt_writes h
  intro vs y hy
  cases hy
  exact tl

/-- Round 26. The `T.ld` continuation assigns the loaded literal to the cut's own target, whose
index coordinates the cut statement rebinds. -/
theorem resolveLd_npb {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (hN : NPB Ns (s :: q.todo))
    (hs : ∀ m ∈ Params.argumentsCoords args, m ∈ Macro.rebinds s) (h : q.resolveLd a args = .ok n) :
    Cursor.Conts (fun q' => NPB Ns q'.todo) n := by
  obtain ⟨-, -, -, -, -, dn, cs, -, k, -, -, -, hv, -, -, rfl, hk, -⟩ := Cursor.resolveLd_spec h
  obtain ⟨h1, tl⟩ := npb_cons.1 hN
  intro vs x hx
  obtain ⟨cell, v, -, hl, rfl⟩ := hk vs x hx
  obtain ⟨i, rfl⟩ := Cursor.loadValue_literal hl
  refine npb_cons.2 ⟨?_, tl⟩
  show pinQ Ns (.assign (.index dn cs) (MemCut.literal i)) = Bool.false
  have hl0 : Params.valueCoords (MemCut.literal i) = [] := by unfold MemCut.literal; split <;> rfl
  refine pinQ_of fun m hm => ?_
  simp only [Statement.binders, Macro.rebinds, Params.placeCoords, hl0, List.nil_append,
    List.append_nil] at hm
  exact pinQ_false (anyNested_false_self h1) m (List.mem_append_right _
    (hs m (coords_of_arg (scaleArg_mem hv) m (by simpa [Params.valueCoords] using hm))))

theorem resolveWait_npb {q : Cursor} {a : Agent} {rel : Comm.Relation}
    {args : List Argument} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {n : Next (Except String Cursor)} (tl : NPB Ns q.todo) (h : q.resolveWait a rel args layout = .ok n) :
    Cursor.Conts (fun q' => NPB Ns q'.todo) n := by
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, rfl⟩ := Cursor.resolveWait_spec h
  intro vs x hx
  cases hx
  exact tl

theorem resolveBlockBarrier_npb {q : Cursor} {s : Statement} {a : Agent}
    {n : Next (Except String Cursor)} (hN : NPB Ns (s :: q.todo)) (tl : NPB Ns q.todo)
    (h : q.resolveBlockBarrier s a = .ok n) : Cursor.Conts (fun q' => NPB Ns q'.todo) n := by
  obtain ⟨-, -, -, -, k, -, -, -, -, rfl⟩ := Cursor.resolveBlockBarrier_spec h
  intro vs x hx
  cases hx
  show NPB Ns (if k % 2 = 0 then s :: q.todo else q.todo)
  split
  · exact hN
  · exact tl

theorem resolveRendezvous_npb {q : Cursor} {s : Statement} {a : Agent} {release : Bool}
    {m : Name} {n : Next (Except String Cursor)} (hN : NPB Ns (s :: q.todo)) (tl : NPB Ns q.todo)
    (h : q.resolveRendezvous s a release m = .ok n) : Cursor.Conts (fun q' => NPB Ns q'.todo) n := by
  obtain ⟨x, -, -, ⟨e, -, rfl⟩ | ⟨-, rfl⟩⟩ := Cursor.resolveRendezvous_spec h
  · intro vs y hy
    cases hy
    exact hN
  · intro vs y hy
    cases hy
    show NPB Ns (if x.phase % 2 = 0 then s :: q.todo else q.todo)
    split
    · exact hN
    · exact tl

theorem guardCut_npb {q : Cursor} {s : Statement} {a : Agent} {p : Addr}
    {reading : Frontend.SignalRegion.Reading} {mode : Dist.Mode}
    {n : Next (Except String Cursor)} (hN : NPB Ns (s :: q.todo)) (h : q.guardCut s a p reading mode = .ok n) :
    Cursor.Conts (fun q' => NPB Ns q'.todo) n := by
  obtain ⟨-, c, yes, no, hform, rfl⟩ := Cursor.guardCut_eq h
  obtain ⟨kg, he, hk, -⟩ := Cursor.signalGuard_shape a p mode (q.guardValue p reading c)
    (fun b => .ok {q with todo := (if b then yes else no) ++ q.todo})
  rw [he]
  intro vs x hx
  obtain ⟨b, hb⟩ := hk vs x hx
  cases hb
  obtain ⟨h1, tl⟩ := npb_cons.1 hN
  refine npb_append.2 ⟨?_, tl⟩
  rcases hform with ⟨y, n', rfl, rfl, rfl⟩ | ⟨body, rfl, rfl, rfl⟩
  · obtain ⟨hy, hn⟩ := npb_branch h1
    cases b
    · simpa using hn
    · simpa using hy
  · have hb : NPB Ns body := by
      have h2 := h1
      simp only [Macro.anyNested, Bool.or_eq_false_iff] at h2
      exact h2.2
    cases b
    · simpa using npb_nil
    · simpa using npb_append.2 ⟨hb, npb_cons.2 ⟨h1, npb_nil⟩⟩

/-- CANDIDATE (round 26). **One cut keeps `NPB`**: every continuation of a cut at a site `s`
binds no name of `Ns` if `s` and the rest bind none. The `T.atom_add` and `T.put_warp` arms are
excluded by `NCL`, which holds at every reachable cursor (`genK23_reach_clean`). -/
theorem resolveCut_npb {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {n : Next (Except String Cursor)}
    (hN : NPB Ns (s :: q.todo)) (hC : NCL (s :: q.todo)) (h : q.resolveCut s a layout = .ok n) :
    Cursor.Conts (fun q' => NPB Ns q'.todo) n := by
  have tl := npb_tail hN
  have hs := nc_head (ncl_cons.1 hC).1
  unfold Cursor.resolveCut at h
  split at h
  all_goals first
    | (simp [Statement.namesCut] at hs; done)
    | with_reducible exact (Cursor.resolveGuard_guardCut h).elim fun _ ⟨_, _, hg⟩ => guardCut_npb hN hg
    | with_reducible exact resolveSt_npb tl h
    | exact resolveLd_npb hN (fun m hm => by simpa [Macro.rebinds] using hm) h
    | with_reducible exact resolveWait_npb tl h
    | with_reducible exact resolveBlockBarrier_npb hN tl h
    | with_reducible exact resolveRendezvous_npb hN tl h
    | cases h

theorem cutAfter_npb {ctx : Worker} {p : Cursor} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {f : Expr.Frame} {n : Next (Except String Cursor)}
    (hN : NPB Ns p.todo) (hC : NCL p.todo) (h : p.cutAfter ctx layout f = .ok n) :
    Cursor.Conts (fun q' => NPB Ns q'.todo) n := by
  unfold Cursor.cutAfter at h
  split at h
  · cases h
    trivial
  · rename_i s ss _ hr
    refine resolveCut_npb ?_ ?_ h
    · rw [Cursor.todo_split] at hN
      have h2 := (npb_append.1 hN).2
      rw [hr] at h2
      exact h2
    · rw [Cursor.todo_split] at hC
      have h2 := (ncl_append.1 hC).2
      rw [hr] at h2
      exact h2
  · cases h
  · obtain ⟨ops, -, hk⟩ := Expr.bind_ok h
    cases hk
    exact conts_mono' (fun x hx => by rw [hx.1]; exact npb_nil) (Cursor.emitActions_todo _ ops)

open private mapNext from VeriTile.TileLang.Scale.CursorLoop in
/-- CANDIDATE (round 26). **One cut of the walk keeps `NPB`**, also a unit iteration's: its
replayed prefix is the cursor's own. -/
theorem cutIn_npb {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f : Expr.Frame} {n : Next (Except String Cursor)}
    (hN : NPB Ns p.todo) (hC : NCL p.todo) (h : Unroll.cutIn ctx layout p f = .ok n) :
    Cursor.Conts (fun q' => NPB Ns q'.todo) n := by
  induction hsz : sizeOf p.todo using Nat.strong_induction_on generalizing p f n with
  | _ kk ih =>
  unfold Unroll.cutIn at h
  split at h
  · rename_i s ss _ hp
    split at h
    · rename_i i v Rb t S hu
      obtain ⟨rfl, hR, -⟩ := Unroll.unitHead_spec hu
      rw [hp] at hN hC
      obtain ⟨h1, hss⟩ := npb_cons.1 hN
      obtain ⟨hi, hb⟩ := npb_unit.1 h1
      have hs : NPB Ns (t :: S) := (npb_append.1 hb).2
      have hRb : NPB Ns Rb := (npb_append.1 hb).1
      obtain ⟨c1, -⟩ := ncl_cons.1 hC
      rw [ncl_unit] at c1
      have hsC : NCL (t :: S) := (ncl_append.1 c1).2
      split at h
      · cases h
      · split at h
        · rename_i g _
          obtain ⟨n0, h0, rfl⟩ := Walk.map_ok h
          have hc : Cursor.Conts (fun q' => NPB Ns q'.todo) n0 := by
            split at h0
            · exact ih _ (by show sizeOf (t :: S) < kk; rw [← hsz, hp]; exact cutIn_nested_lt) hs hsC h0 rfl
            · exact resolveCut_npb (q := Cursor.start g S p.signals) hs hsC h0
          cases n0 with
          | finish => trivial
          | emitGroup e es k =>
            intro vs x hx
            obtain ⟨c, hc', hx⟩ := Expr.bind_ok hx
            have hct := hc vs c hc'
            unfold Unroll.exitAt at hx
            split at hx
            · cases hx
              exact npb_cons.2 ⟨npb_unit.2 ⟨hi, npb_append.2 ⟨hRb, hct⟩⟩, hss⟩
            · cases hx
        · cases h
    · exact cutAfter_npb hN hC h
  · exact cutAfter_npb hN hC h

/-- CANDIDATE (round 26). **One program step keeps `NPB`** at a cursor with `NCL`
(`walk_npb`, `cutIn_npb`): if the cursor's code after its plain prefix binds no name of `Ns`,
no continuation's code does. -/
theorem genK23_next_npb (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {p : Cursor}
    (σ : DistState) (hi : NPB Ns (p.todo.dropWhile (plainTop p.signals))) (hc : NCL p.todo) :
    Cursor.Conts (fun q => NPB Ns q.todo) ((Unroll.program (genArgs N E C T r bx tx).worker
      (genArgs N E C T r bx tx).signalRegion (genLib plan N E C T r bx tx)).next (.ok p) σ) := by
  show Cursor.Conts _ (((Unroll.walk _ _ p _).run (p.frame σ) >>= fun fr =>
      Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
  cases hr : (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) with
  | error e => trivial
  | ok fr =>
    show Cursor.Conts _ ((Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
    cases hc' : Unroll.cutIn (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (Nested.resume p fr.2) fr.1 with
    | error e => trivial
    | ok n =>
      have hn := cutIn_npb (walk_npb _ p hi (p.frame σ) fr.1 fr.2 hr)
        (walk_clean _ p hc (p.frame σ) fr.1 fr.2 hr) hc'
      cases n with
      | finish => trivial
      | emitGroup h t k => exact hn

end

/-! ### `NPB` along every run -/

/-- Round 26. The pinned names of the column frame: the thread index, the rank and the two
column buffers. -/
def k23Pins : List Name := [`tx, `rank, `per_rank_buffer, `per_expert_buffer]

/-- Round 27. The launch facts before `rank`, with `occ0` in front. -/
def k23F1 (N E C A T : Nat) : List Statement :=
  occ0 :: ([.assign (.variable `num_ranks) (.integer N), .assign (.variable `num_experts) (.integer E),
   .assign (.variable `num_channels) (.integer C), .assign (.variable `expert_alignment) (.integer A)] ++
  factoryFacts T)

/-- Round 27. The lowered `rank` fact. -/
def rankL (r : Nat) : Statement := .assign (.variable `rank) (.integer r)

/-- Round 27. The launch facts after `rank`. -/
def k23F2 (N : Nat) : List Statement :=
  [SyncCut.declareThreads 128, MemCut.declareRanks N, MemCut.declareDeepEP] ++
  BlocksCut.declare `barrier_signal 0 (128 * N)

theorem k23Pre_eq (N E C A T r tx : Nat) :
    ((occ0 :: factsL N E C A T r) ++ [tidL tx]) ++ lanes :: [k23BrW tx] =
      (k23F1 N E C A T ++ ([rankL r] ++ (k23F2 N ++ ([tidL tx] ++ [lanes])))) ++
        [k23BrW tx] := by
  simp [factsL, k23F1, k23F2, rankL]

theorem k23Pre_npb (N E C A T : Nat) :
    NPB k23Pins (k23F1 N E C A T) ∧ NPB k23Pins (k23F2 N) ∧ NPB k23Pins [lanes] := by
  have e1 : Macro.anyNestedList (pinQ k23Pins) (k23F1 N E C A T) =
      Macro.anyNestedList (pinQ k23Pins) (k23F1 0 0 0 0 0) := rfl
  have e2 : Macro.anyNestedList (pinQ k23Pins) (k23F2 N) = Macro.anyNestedList (pinQ k23Pins) (k23F2 0) := rfl
  refine ⟨?_, ?_, ?_⟩ <;> unfold NPB
  · rw [e1]; decide +kernel
  · rw [e2]; decide +kernel
  · decide +kernel

theorem k23Pre_plain (N E C A T r tx : Nat) :
    (k23F1 N E C A T ++ ([rankL r] ++ (k23F2 N ++ ([tidL tx] ++ [lanes])))).all
      (plainTop []) = Bool.true := by
  have e : (k23F1 N E C A T ++ ([rankL r] ++ (k23F2 N ++ ([tidL tx] ++ [lanes])))).all
      (plainTopC []) = (k23F1 0 0 0 0 0 ++ ([rankL 0] ++ (k23F2 0 ++ ([tidL 0] ++ [lanes])))).all
      (plainTopC []) := rfl
  have hc : (k23F1 N E C A T ++ ([rankL r] ++ (k23F2 N ++ ([tidL tx] ++ [lanes])))).all
      (plainTopC []) = Bool.true := by rw [e]; decide +kernel
  exact List.all_eq_true.2 fun s hs => plainTop_of_C (List.all_eq_true.1 hc s hs)

/-- CANDIDATE (round 26). **The start code after its plain prefix binds no pinned name** (by
`decide`): the walk runs `occ0`, the lowered facts (which bind `rank`), `DD:56` (which binds
`tx`) and `DD:57` in the first segment, and no statement of the `bx` branch binds or rebinds a
pinned name. -/
theorem k23Start_npb (N E C A T r tx : Nat) :
    NPB k23Pins ((k23StartTodo N E C A T r tx).dropWhile (plainTop [])) := by
  -- round 84: through the plain prefix (`k23Pre_plain`), then the `bx` branch, split on the elect
  -- literal of `tx`.
  rw [show k23StartTodo N E C A T r tx = ((occ0 :: factsL N E C A T r) ++ [tidL tx]) ++
    lanes :: [k23BrW tx] from rfl, k23Pre_eq,
    dropWhile_pre _ _ _ (k23Pre_plain N E C A T r tx) (by simp [plainTop, k23BrW, k23BrWv, k23BrOf])]
  rw [show k23BrW tx = k23BrWv (.boolean (WarpOps.elected 32 0 tx)) from rfl]
  generalize WarpOps.elected 32 0 tx = b
  unfold NPB
  cases b <;> decide +kernel

/-- Round 26. `NPB` at a reachable program state: after the plain prefix at a ready cursor, and
in full at every continuation of a waiting group. -/
def K23CurNPB : VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | .ready pc => ∀ p, pc = .ok p → NPB k23Pins (p.todo.dropWhile (plainTop p.signals))
  | .waiting _ _ k => ∀ vs p, k vs = .ok p → NPB k23Pins p.todo

/-- CANDIDATE (round 26). **No pinned name is bound again along any run**: at every reachable
state of every thread of every CTA, the code after the plain prefix of a ready cursor, and the
whole code of every continuation of a waiting group, binds and rebinds none of `tx`, `rank`,
`per_rank_buffer` and `per_expert_buffer`. No premise but the size bound. -/
theorem genK23_reach_npb (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (h : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) c) : K23CurNPB c := by
  induction h with
  | start h =>
    intro p hp
    subst hp
    obtain ⟨fr, -, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx h
    exact k23Start_npb N E C A T r tx
  | @next pc σ c hpc hc ih =>
    have hC := genK23_reach_clean plan env σ₀ hN hr hbx htx hpc
    rw [genK23_program plan env σ₀ hr hbx htx] at hc
    cases pc with
    | error e =>
      change Next.cursor (Next.finish : Next (Except String Cursor)) = some c at hc
      cases hc
    | ok p =>
      have hg := genK23_next_npb plan N E C T r bx tx σ (ih p rfl) (hC p rfl)
      revert hc hg
      generalize (Unroll.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (genLib plan N E C T r bx tx)).next (.ok p) σ = n
      intro hc hg
      cases n with
      | finish => cases hc
      | emitGroup h t k =>
        cases hc
        exact hg
  | fire _ _ ih => exact fun p hp => npb_drop_of (ih _ _ hp)

/-- CANDIDATE (round 26). **The `NoPinBind` premise of `program_segment_cells` at every
continuation**: every cursor a reachable waiting group continues with satisfies `NoPinBind P` on
its whole code, for every pin list `P` named among the pinned names. -/
theorem genK23_cont_noPinBind (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {h : Emission} {t : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) (.waiting h t k))
    {P : List (Name × Expr.Scalar)} (hP : ∀ x ∈ P, x.1 ∈ k23Pins) (vs : List (Option VeriTile.Triton.MemCell))
    {p : Cursor} (hp : k vs = .ok p) : NoPinBind P (Statement.subsL p.todo) :=
  npb_noPinBind hP (genK23_reach_npb plan env σ₀ hN hr hbx htx hreach vs p hp)

/-- CANDIDATE (round 26). **The segment cells at every continuation**, with the pin premise
named (`hpin`, the `Pinned` invariant, not yet discharged): every write of the segment a
continuation cursor runs is a non-global cell, the cell of an indexed store of its code at a
frame pinning `P`, or a write of a call of its code at such a frame (`program_segment_cells`,
#3001). -/
theorem genK23_cont_cells (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {h : Emission} {t : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) (.waiting h t k))
    {P : List (Name × Expr.Scalar)} (hP : ∀ x ∈ P, x.1 ∈ k23Pins) (vs : List (Option VeriTile.Triton.MemCell))
    {p : Cursor} (hp : k vs = .ok p) (hpin : ∀ n v, (n, v) ∈ P → p.names.lookup n = some v)
    (σ : DistState) :
    ∀ q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment (.ok p)).writes σ,
      q ∈ CellOf (genArgs N E C T r bx tx).worker (genLib plan N E C T r bx tx) P (Statement.subsL p.todo) := by
  rw [genK23_program plan env σ₀ hr hbx htx]
  exact Unroll.program_segment_cells _ p hpin (genK23_cont_noPinBind plan env σ₀ hN hr hbx htx hreach hP vs hp) σ

#axiomsClean npb_noPinBind
#axiomsClean walkL_npb
#axiomsClean walk_npb
#axiomsClean cutIn_npb
#axiomsClean genK23_next_npb
#axiomsClean k23Start_npb
#axiomsClean genK23_reach_npb
#axiomsClean genK23_cont_noPinBind
#axiomsClean genK23_cont_cells
#print axioms npb_noPinBind
#print axioms walkL_npb
#print axioms walk_npb
#print axioms cutIn_npb
#print axioms genK23_next_npb
#print axioms k23Start_npb
#print axioms genK23_reach_npb
#print axioms genK23_cont_noPinBind
#print axioms genK23_cont_cells


/-! ## Round 27: the pinned names keep their bindings along every run (`Pinned`)

Every continuation of a cut keeps the cursor's terminal and the binding of every pinned name
(`KeepPin`): the store, load, wait and guard arms keep the names, the barrier and rendezvous arms
put only a phase or words binding in front (reserved names, none of them pinned), and a unit
iteration's exit restores the walk's frame (`exitTo`). With `walk_pin` and `NPB` this gives the
run invariant `Pinned` at every continuation (`genK23_reach_pin`), so the `hpin` premise of
`genK23_cont_cells` holds for the pin list `k23P` of the thread (`genK23_cont_cellsP`). -/

/-- Round 27. `q'` keeps `q`'s terminal and the binding of every pinned name. -/
def KeepPin (q q' : Cursor) : Prop :=
  q'.terminal = q.terminal ∧ ∀ m ∈ k23Pins, q'.names.lookup m = q.names.lookup m

theorem keepPin_refl (q : Cursor) : KeepPin q q := ⟨rfl, fun _ _ => rfl⟩

/-- Round 27. No pinned name is a reserved phase or words name. -/
theorem pin_beq {m : Name} (hm : m ∈ k23Pins) (n : Name) :
    (m == SyncCut.phaseName) = Bool.false ∧ (m == BlocksCut.phaseName n) = Bool.false ∧
      (m == BlocksCut.wordsName n) = Bool.false := by
  simp only [k23Pins, List.mem_cons, List.not_mem_nil, or_false] at hm
  rcases hm with rfl | rfl | rfl | rfl <;>
    simp [SyncCut.phaseName, BlocksCut.phaseName, BlocksCut.wordsName]

theorem guardCut_pin {q : Cursor} {s : Statement} {a : Agent} {p : Addr}
    {reading : Frontend.SignalRegion.Reading} {mode : Dist.Mode}
    {n : Next (Except String Cursor)} (h : q.guardCut s a p reading mode = .ok n) :
    Cursor.Conts (KeepPin q) n := by
  obtain ⟨-, c, yes, no, -, rfl⟩ := Cursor.guardCut_eq h
  obtain ⟨kg, he, hk, -⟩ := Cursor.signalGuard_shape a p mode (q.guardValue p reading c)
    (fun b => .ok {q with todo := (if b then yes else no) ++ q.todo})
  rw [he]
  intro vs x hx
  obtain ⟨b, hb⟩ := hk vs x hx
  cases hb
  exact ⟨rfl, fun _ _ => rfl⟩

theorem resolveLd_pin {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (h : q.resolveLd a args = .ok n) : Cursor.Conts (KeepPin q) n := by
  obtain ⟨-, -, -, -, -, dn, cs, -, k, -, -, -, -, -, -, rfl, hk, -⟩ := Cursor.resolveLd_spec h
  intro vs x hx
  obtain ⟨-, -, -, -, rfl⟩ := hk vs x hx
  exact ⟨rfl, fun _ _ => rfl⟩

theorem resolveBlockBarrier_pin {q : Cursor} {s : Statement} {a : Agent}
    {n : Next (Except String Cursor)} (h : q.resolveBlockBarrier s a = .ok n) :
    Cursor.Conts (KeepPin q) n := by
  obtain ⟨-, -, -, -, k, -, -, -, -, rfl⟩ := Cursor.resolveBlockBarrier_spec h
  intro vs x hx
  cases hx
  refine ⟨rfl, fun m hm => ?_⟩
  show List.lookup m ((SyncCut.phaseName, _) :: q.names) = _
  simp only [List.lookup, (pin_beq hm `x).1]

theorem resolveRendezvous_pin {q : Cursor} {s : Statement} {a : Agent} {release : Bool}
    {m : Name} {n : Next (Except String Cursor)} (h : q.resolveRendezvous s a release m = .ok n) :
    Cursor.Conts (KeepPin q) n := by
  obtain ⟨x, -, -, ⟨e, -, rfl⟩ | ⟨-, rfl⟩⟩ := Cursor.resolveRendezvous_spec h
  · intro vs y hy
    cases hy
    refine ⟨rfl, fun k hk => ?_⟩
    show List.lookup k ((BlocksCut.wordsName m, _) :: q.names) = _
    simp only [List.lookup, (pin_beq hk m).2.2]
  · intro vs y hy
    cases hy
    refine ⟨rfl, fun k hk => ?_⟩
    show List.lookup k ((BlocksCut.wordsName m, _) :: (BlocksCut.phaseName m, _) :: q.names) = _
    simp only [List.lookup, (pin_beq hk m).2.2, (pin_beq hk m).2.1]

/-- CANDIDATE (round 27). **One cut keeps the pinned bindings**: every continuation of a cut at a
`namesCut` site keeps the cursor's terminal and the binding of every pinned name. -/
theorem resolveCut_pin {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {n : Next (Except String Cursor)}
    (hs : s.namesCut = Bool.true) (h : q.resolveCut s a layout = .ok n) :
    Cursor.Conts (KeepPin q) n := by
  unfold Cursor.resolveCut at h
  split at h
  all_goals first
    | (simp [Statement.namesCut] at hs; done)
    | with_reducible exact (Cursor.resolveGuard_guardCut h).elim fun _ ⟨_, _, hg⟩ => guardCut_pin hg
    | with_reducible exact conts_mono' (fun x hx => by subst hx; exact keepPin_refl _) (Cursor.resolveSt_keeps h)
    | with_reducible exact resolveLd_pin h
    | with_reducible exact conts_mono' (fun x hx => by subst hx; exact keepPin_refl _) (Cursor.resolveWait_keeps h)
    | with_reducible exact resolveBlockBarrier_pin h
    | with_reducible exact resolveRendezvous_pin h
    | cases h

theorem rest_namesCut {p : Cursor} (hC : NCL p.todo) :
    ∀ s ss, p.rest = s :: ss → s.namesCut = Bool.true := by
  intro s ss hs
  have h3 : NCL p.rest := ncl_dropWhile (fun s => !Cursor.site p.signals s) hC
  rw [hs] at h3
  exact nc_head (ncl_cons.1 h3).1

/-- Round 27. A continuation with no terminal whose pinned names are bound as in the frame `f`. -/
def PinCont (f : Expr.Frame) (q : Cursor) : Prop :=
  q.terminal = none ∧ ∀ m ∈ k23Pins, q.names.lookup m = f.names.lookup m

theorem cutAfter_pin {ctx : Worker} {p : Cursor} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {f : Expr.Frame} {n : Next (Except String Cursor)} (hT : p.terminal = none) (hC : NCL p.todo)
    (h : p.cutAfter ctx layout f = .ok n) : Cursor.Conts (PinCont f) n := by
  unfold Cursor.cutAfter at h
  split at h
  · cases h
    trivial
  · rename_i s ss _ hr
    exact conts_mono' (fun x hx => ⟨hx.1, hx.2⟩) (resolveCut_pin (rest_namesCut hC s ss hr) h)
  · cases h
  · rename_i hterm _
    rw [hT] at hterm
    cases hterm

open private mapNext from VeriTile.TileLang.Scale.CursorLoop in
/-- CANDIDATE (round 27). **One cut of the walk keeps the pinned bindings of its frame**, also a
unit iteration's, whose exit restores the frame (`exitTo`). -/
theorem cutIn_pin {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f : Expr.Frame} {n : Next (Except String Cursor)}
    (hT : p.terminal = none) (hC : NCL p.todo) (h : Unroll.cutIn ctx layout p f = .ok n) :
    Cursor.Conts (PinCont f) n := by
  induction hsz : sizeOf p.todo using Nat.strong_induction_on generalizing p f n with
  | _ kk ih =>
  unfold Unroll.cutIn at h
  split at h
  · rename_i s ss _ hp
    split at h
    · rename_i i v Rb t S hu
      obtain ⟨rfl, hR, -⟩ := Unroll.unitHead_spec hu
      rw [hp] at hC
      obtain ⟨c1, -⟩ := ncl_cons.1 hC
      rw [ncl_unit] at c1
      have hsC : NCL (t :: S) := (ncl_append.1 c1).2
      split at h
      · cases h
      · split at h
        · rename_i g _
          obtain ⟨n0, h0, rfl⟩ := Walk.map_ok h
          have hc : Cursor.Conts (fun q' => q'.terminal = none) n0 := by
            split at h0
            · exact conts_mono' (fun _ h => h.1) (ih _ (by show sizeOf (t :: S) < kk; rw [← hsz, hp]; exact cutIn_nested_lt) rfl hsC h0 rfl)
            · exact conts_mono' (fun _ h => h.1)
                (resolveCut_pin (q := Cursor.start g S p.signals) (nc_head (ncl_cons.1 hsC).1) h0)
          cases n0 with
          | finish => trivial
          | emitGroup e es k =>
            intro vs x hx
            obtain ⟨c, hc', hx⟩ := Expr.bind_ok hx
            have hct := hc vs c hc'
            unfold Unroll.exitAt at hx
            split at hx
            · cases hx
              exact ⟨hct, fun _ _ => rfl⟩
            · cases hx
        · cases h
    · exact cutAfter_pin hT hC h
  · exact cutAfter_pin hT hC h

/-! ### The walk: the start segment's frame and every later walk -/

/-- Round 27. The two column buffers as the start frame binds them on rank `r`. -/
def k23Pb (N E r : Nat) : List (Name × Expr.Scalar) :=
  [(`per_rank_buffer, .region (view r "per_rank_buffer" [N, N])),
   (`per_expert_buffer, .region (view r "per_expert_buffer" [N, E / N]))]

/-- Round 27. **The pin list of thread `tx` on rank `r`**: the thread index, the rank and the two
column buffers, with their values. -/
def k23P (N E r tx : Nat) : List (Name × Expr.Scalar) :=
  (`tx, .integer (tx : Int)) :: (`rank, .integer (r : Int)) :: k23Pb N E r

theorem k23P_names (N E r tx : Nat) : ∀ x ∈ k23P N E r tx, x.1 ∈ k23Pins := by
  intro x hx
  simp only [k23P, k23Pb, List.mem_cons, List.not_mem_nil, or_false] at hx
  rcases hx with rfl | rfl | rfl | rfl <;> simp [k23Pins]

theorem pinned_of_cont {P : List (Name × Expr.Scalar)} (hP : ∀ x ∈ P, x.1 ∈ k23Pins) {f : Expr.Frame}
    (hf : Pinned P f) {q : Cursor} (hq : PinCont f q) : ∀ n v, (n, v) ∈ P → q.names.lookup n = some v :=
  fun n v h => (hq.2 n (hP _ h)).trans (hf n v h)

/-- Round 27. Statements that bind no pinned name keep `Pinned`. -/
theorem stmtsFx_pinKeep {ctx : Worker} {lib : Ops.Library} {P : List (Name × Expr.Scalar)} :
    ∀ (l : List Statement), NoPinBind P (Statement.subsL l) → ∀ f g, Pinned P f →
      (stmtsFx ctx l lib).run f = .ok g → Pinned P g
  | [], _, f, g, hf, h => by cases h; exact hf
  | s :: ss, hA, f, g, hf, h => by
    obtain ⟨f1, h1, h2⟩ := Expr.bind_ok h
    have hA' : NoPinBind P (Statement.subsL ss) := fun t ht => hA t (by simp [Statement.subsL, ht])
    exact stmtsFx_pinKeep ss hA' f1 g ((stmtFx_pin (ctx := ctx) (lib := lib) hA s
      (fun t ht => by simp [Statement.subsL, ht])).keeps f f1 hf h1) h2

/-- Round 27. An int32 literal assignment to a name outside `P` pins it in front of `P`. -/
theorem pin_intro {ctx : Worker} {lib : Ops.Library} {P : List (Name × Expr.Scalar)} {f g : Expr.Frame}
    {n : Name} {i : Nat} (hf : Pinned P f) (hn : ∀ x ∈ P, (x.1 == n) = Bool.false)
    (h : (stmtsFx ctx [.assign (.variable n) (.integer i)] lib).run f = .ok g) :
    Pinned ((n, .integer (i : Int)) :: P) g := by
  obtain ⟨g1, h1, h2⟩ := Expr.bind_ok h
  have e : g1 = g := by cases h2; rfl
  subst e
  have hs : Expr.step f (.assign (.variable n) (.integer i)) = .ok g1 := h1
  intro m v hm
  rcases List.mem_cons.1 hm with e | hm
  · cases e; exact step_int_lookup hs
  · show g1.names.lookup m = some v
    rw [step_var_lookup hs (hn _ hm)]; exact hf m v hm

theorem walkL_appendU (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library) :
    ∀ (l m after : List Statement) (K : Walk),
      Unroll.walkL ctx signals chk (l ++ m) after K lib =
        Unroll.walkL ctx signals chk l (m ++ after) (Unroll.walkL ctx signals chk m after K lib) lib
  | [], m, after, K => by simp only [List.nil_append, Unroll.walkL]
  | s :: ss, m, after, K => by
    simp only [List.cons_append, Unroll.walkL, walkL_appendU ctx signals chk lib ss m after K,
      List.append_assoc]

theorem walkS_plain_run {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit} {lib : Ops.Library} {s : Statement}
    {after : List Statement} {K : Walk} {f : Expr.Frame} {fr : Expr.Frame × List Statement}
    (h : plainTop signals s = Bool.true) (hr : (Unroll.walkS ctx signals chk s after K lib).run f = .ok fr) :
    ∃ f1, (stmtFx ctx s lib).run f = .ok f1 ∧ K.run f1 = .ok fr := by
  simp only [plainTop, Bool.and_eq_true, Bool.not_eq_true', Option.isNone_iff_eq_none] at h
  cases s
  case branch => simp at h
  all_goals
    simp only [Unroll.walkS, Unroll.plain, h.1.1, dynamicCells_none_of h.1.2, h.1.2,
      Bool.false_eq_true, if_false] at hr
    first
      | exact Expr.bind_ok hr
      | (split at hr <;> first | cases hr | exact Expr.bind_ok hr)

/-- Round 27. A walk over a plain prefix runs the prefix, then walks on. -/
theorem walkL_plain_run {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit} {lib : Ops.Library} :
    ∀ (l after : List Statement) (K : Walk) (f : Expr.Frame) (fr : Expr.Frame × List Statement),
      l.all (plainTop signals) = Bool.true → (Unroll.walkL ctx signals chk l after K lib).run f = .ok fr →
        ∃ f1, (stmtsFx ctx l lib).run f = .ok f1 ∧ K.run f1 = .ok fr
  | [], after, K, f, fr, _, h => ⟨f, rfl, h⟩
  | s :: ss, after, K, f, fr, hl, h => by
    simp only [List.all_cons, Bool.and_eq_true] at hl
    simp only [Unroll.walkL] at h
    obtain ⟨f1, h1, h2⟩ := walkS_plain_run hl.1 h
    obtain ⟨f2, h3, h4⟩ := walkL_plain_run ss after K f1 fr hl.2 h2
    refine ⟨f2, ?_, h4⟩
    show (stmtFx ctx s lib).run f >>= (stmtsFx ctx ss lib).run = _
    rw [h1]; exact h3

theorem k23Start_code (N E C A T r tx : Nat) :
    Macro.anyNestedList (Cursor.site []) ((k23StartTodo N E C A T r tx).takeWhile fun s => !Cursor.site [] s) =
      Bool.true := by
  have e : Macro.anyNestedList (Cursor.site []) ((k23StartTodo N E C A T r tx).takeWhile fun s => !Cursor.site [] s) =
      Macro.anyNestedList (Cursor.site []) ((k23StartTodo 0 0 0 0 0 0 0).takeWhile fun s => !Cursor.site [] s) := rfl
  rw [e]; decide +kernel

theorem k23BrW_code (tx : Nat) :
    Macro.anyNestedList (Cursor.site []) ([k23BrW tx].takeWhile fun s => !Cursor.site [] s) = Bool.true := by
  rw [show k23BrW tx = k23BrWv (.boolean (WarpOps.elected 32 0 tx)) from rfl]
  generalize WarpOps.elected 32 0 tx = b
  cases b <;> decide +kernel

/-- Round 27. **The start prefix pins `k23P`**: `occ0` and the launch facts keep the buffer
bindings of the start frame, the facts bind `rank` to `r`, `DD:56` binds `tx`, and `DD:57`
binds neither. -/
theorem k23Pre_pins {ctx : Worker} {lib : Ops.Library} {N E C A T r tx : Nat} {f g : Expr.Frame}
    (hf : Pinned (k23Pb N E r) f)
    (h : (stmtsFx ctx (k23F1 N E C A T ++ ([rankL r] ++
      (k23F2 N ++ ([tidL tx] ++ [lanes])))) lib).run f = .ok g) : Pinned (k23P N E r tx) g := by
  obtain ⟨h1, h2, h3⟩ := k23Pre_npb N E C A T
  have nb : ∀ {P : List (Name × Expr.Scalar)}, (∀ x ∈ P, x.1 ∈ k23Pins) → ∀ {l}, NPB k23Pins l →
      NoPinBind P (Statement.subsL l) := fun hP _ h => npb_noPinBind hP h
  have hPb : ∀ x ∈ k23Pb N E r, x.1 ∈ k23Pins := fun x hx => k23P_names N E r tx x (by simp [k23P, hx])
  have hPr : ∀ x ∈ (`rank, Expr.Scalar.integer (r : Int)) :: k23Pb N E r, x.1 ∈ k23Pins :=
    fun x hx => k23P_names N E r tx x (by simp [k23P] at hx ⊢; tauto)
  rw [stmtsFx_run_append] at h
  obtain ⟨g1, e1, h⟩ := Expr.bind_ok h
  rw [stmtsFx_run_append] at h
  obtain ⟨g2, e2, h⟩ := Expr.bind_ok h
  rw [stmtsFx_run_append] at h
  obtain ⟨g3, e3, h⟩ := Expr.bind_ok h
  rw [stmtsFx_run_append] at h
  obtain ⟨g4, e4, h⟩ := Expr.bind_ok h
  have p1 := stmtsFx_pinKeep _ (nb hPb h1) f g1 hf e1
  have p2 : Pinned ((`rank, .integer (r : Int)) :: k23Pb N E r) g2 :=
    pin_intro p1 (fun x hx => by simp [k23Pb] at hx; rcases hx with rfl | rfl <;> rfl) e2
  have p3 := stmtsFx_pinKeep _ (nb hPr h2) g2 g3 p2 e3
  have p4 : Pinned (k23P N E r tx) g4 :=
    pin_intro p3 (fun x hx => by simp [k23Pb] at hx; rcases hx with rfl | rfl | rfl <;> rfl) e4
  exact stmtsFx_pinKeep _ (nb (k23P_names N E r tx) h3) g4 g p4 h

/-- CANDIDATE (round 27). **The start segment's frame pins `k23P`**: the walk of a thread's start
cursor, if it succeeds, ends in a frame that binds `tx` to the thread index, `rank` to `r` and
the two column buffers to rank `r`'s buffers (any CTA `bx`). -/
theorem genK23_start_walk (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {p : Cursor}
    (h : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p)) (σ : DistState)
    {fr : Expr.Frame × List Statement}
    (hw : (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) = .ok fr) : Pinned (k23P N E r tx) fr.1 := by
  obtain ⟨fr0, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx h
  have hfr := toExecFrame_eq hf
  subst hfr
  unfold Unroll.walk at hw
  split at hw
  · obtain ⟨f0, h0, hw⟩ := Expr.bind_ok hw
    have hb : Pinned (k23Pb N E r) f0 := by
      cases h0
      intro n v hm
      simp only [k23Pb, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hm
      rcases hm with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> rfl
    change (Unroll.walkL _ [] _ (((occ0 :: factsL N E C A T r) ++ [tidL tx]) ++ lanes :: [k23BrW tx]) [] _ _).run _ = _ at hw
    rw [k23Pre_eq, walkL_appendU] at hw
    obtain ⟨f1, h1, h2⟩ := walkL_plain_run _ _ _ _ _ (k23Pre_plain N E C A T r tx) hw
    have hp1 := k23Pre_pins hb h1
    let p2 : Cursor := Cursor.start (wFrame r bx tx ⟨σ₀, (genArgs N E C T r bx tx).binders.zip
      ((genArgs N E C T r bx tx).cta.pid.map fun i => Expr.Scalar.integer (Int.ofNat i)) ++
        (genArgs N E C T r bx tx).tensors, (genArgs N E C T r bx tx).tensors.map Prod.fst ++
          (genArgs N E C T r bx tx).binders, none⟩) [k23BrW tx] []
    have hw2 : (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p2
        (genLib plan N E C T r bx tx)).run f1 = .ok fr := by
      unfold Unroll.walk
      rw [if_pos (show Macro.anyNestedList (Cursor.site p2.signals) p2.code = Bool.true from k23BrW_code tx)]
      exact h2
    exact (Unroll.walk_pin (ctx := (genArgs N E C T r bx tx).worker) (lib := genLib plan N E C T r bx tx)
      (k23BrW_noPinBind (fun x hx => by
        have := k23P_names N E r tx x hx
        simpa [k23Pins] using this)) _ p2 (fun _ h => h)).keeps f1 fr.1 hp1
      (by show Prod.fst <$> _ = _; rw [hw2]; rfl)
  · rename_i hc
    exact absurd (k23Start_code N E C A T r tx) hc

/-- Round 27. **Every later walk keeps `Pinned`** (`walk_pin`), at a cursor whose code binds no
pinned name. -/
theorem walk_pinned {ctx : Worker} {lib : Ops.Library} (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) {P : List (Name × Expr.Scalar)} (hP : ∀ x ∈ P, x.1 ∈ k23Pins) (hN : NPB k23Pins p.todo)
    (hp : ∀ n v, (n, v) ∈ P → p.names.lookup n = some v) {σ : DistState} {fr : Expr.Frame × List Statement}
    (hr : (Unroll.walk ctx layout p lib).run (p.frame σ) = .ok fr) : Pinned P fr.1 :=
  (Unroll.walk_pin (ctx := ctx) (lib := lib) (npb_noPinBind hP hN) layout p (fun _ h => h)).keeps
    (p.frame σ) fr.1 hp (by show Prod.fst <$> _ = _; rw [hr]; rfl)

/-! ### `Pinned` along every run -/

/-- CANDIDATE (round 27). **One program step keeps the pins**: at a cursor with no terminal and
with `NCL`, whose walk ends in a frame pinning `P`, every continuation has no terminal and pins
`P` (`cutIn_pin`). -/
theorem genK23_next_pin (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {p : Cursor} (σ : DistState)
    {P : List (Name × Expr.Scalar)} (hP : ∀ x ∈ P, x.1 ∈ k23Pins) (hT : p.terminal = none)
    (hc : NCL p.todo)
    (hw : ∀ fr, (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) = .ok fr → Pinned P fr.1) :
    Cursor.Conts (fun q => q.terminal = none ∧ ∀ n v, (n, v) ∈ P → q.names.lookup n = some v)
      ((Unroll.program (genArgs N E C T r bx tx).worker
      (genArgs N E C T r bx tx).signalRegion (genLib plan N E C T r bx tx)).next (.ok p) σ) := by
  show Cursor.Conts _ (((Unroll.walk _ _ p _).run (p.frame σ) >>= fun fr =>
      Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
  cases hr : (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) with
  | error e => trivial
  | ok fr =>
    show Cursor.Conts _ ((Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
    cases hc' : Unroll.cutIn (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (Nested.resume p fr.2) fr.1 with
    | error e => trivial
    | ok n =>
      have hn := cutIn_pin (p := Nested.resume p fr.2) hT (walk_clean _ p hc (p.frame σ) fr.1 fr.2 hr) hc'
      have hf := hw fr hr
      cases n with
      | finish => trivial
      | emitGroup h t k => exact fun vs x hx => ⟨(hn vs x hx).1, pinned_of_cont hP hf (hn vs x hx)⟩

/-- Round 27. The pin invariant at a program state: a ready cursor is the start cursor, or has no
terminal, binds no pinned name in its code and pins `P`; every continuation of a waiting group has
no terminal and pins `P`. -/
def K23CurPin (l : Dist.Launch (Except String Cursor)) (a : Agent) (P : List (Name × Expr.Scalar)) :
    VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | .ready pc => ∀ p, pc = .ok p → l.start a = some (.ok p) ∨
      (p.terminal = none ∧ NPB k23Pins p.todo ∧ ∀ n v, (n, v) ∈ P → p.names.lookup n = some v)
  | .waiting _ _ k => ∀ vs p, k vs = .ok p →
      p.terminal = none ∧ ∀ n v, (n, v) ∈ P → p.names.lookup n = some v

/-- CANDIDATE (round 27). **`Pinned` along every run**: at every reachable state of every thread
of every CTA, every cursor but the start cursor binds `tx` to the thread index, `rank` to `r` and
the two column buffers to rank `r`'s buffers (`k23P`). No premise but the size bound. -/
theorem genK23_reach_pin (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (h : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) c) :
    K23CurPin (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) (k23P N E r tx) c := by
  induction h with
  | start h => intro p hp; subst hp; exact .inl h
  | @next pc σ c hpc hc ih =>
    have hC := genK23_reach_clean plan env σ₀ hN hr hbx htx hpc
    rw [genK23_program plan env σ₀ hr hbx htx] at hc
    cases pc with
    | error e =>
      change Next.cursor (Next.finish : Next (Except String Cursor)) = some c at hc
      cases hc
    | ok p =>
      have hg : Cursor.Conts (fun q => q.terminal = none ∧
          ∀ n v, (n, v) ∈ k23P N E r tx → q.names.lookup n = some v)
          ((Unroll.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
            (genLib plan N E C T r bx tx)).next (.ok p) σ) := by
        rcases ih p rfl with hs | ⟨hT, hN', hp⟩
        · have hT : p.terminal = none := by
            obtain ⟨_, _, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx hs
            rfl
          exact genK23_next_pin plan N E C T r bx tx σ (k23P_names N E r tx) hT (hC p rfl)
            (fun fr hw => genK23_start_walk plan env σ₀ hN hr hbx htx hs σ hw)
        · exact genK23_next_pin plan N E C T r bx tx σ (k23P_names N E r tx) hT (hC p rfl)
            (fun fr hw => walk_pinned _ p (k23P_names N E r tx) hN' hp hw)
      revert hc hg
      generalize (Unroll.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (genLib plan N E C T r bx tx)).next (.ok p) σ = n
      intro hc hg
      cases n with
      | finish => cases hc
      | emitGroup h t k =>
        cases hc
        exact hg
  | fire hw _ ih =>
    intro p hp
    obtain ⟨hT, hpin⟩ := ih _ _ hp
    exact .inr ⟨hT, genK23_reach_npb plan env σ₀ hN hr hbx htx hw _ _ hp, hpin⟩

/-- CANDIDATE (round 27). **`hpin` holds**: every cursor a reachable waiting group continues with
pins `k23P`. -/
theorem genK23_cont_pinned (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {h : Emission} {t : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) (.waiting h t k))
    (vs : List (Option VeriTile.Triton.MemCell)) {p : Cursor} (hp : k vs = .ok p) :
    ∀ n v, (n, v) ∈ k23P N E r tx → p.names.lookup n = some v :=
  (genK23_reach_pin plan env σ₀ hN hr hbx htx hreach vs p hp).2

/-- CANDIDATE (round 27). **The segment cells at every continuation, with no `hpin` premise**:
every write of the segment a continuation cursor runs is a non-global cell, the cell of an
indexed store of its code at a frame pinning `k23P`, or a write of a call of its code at such a
frame (`genK23_cont_cells` with `genK23_cont_pinned`). -/
theorem genK23_cont_cellsP (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {h : Emission} {t : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) (.waiting h t k))
    (vs : List (Option VeriTile.Triton.MemCell)) {p : Cursor} (hp : k vs = .ok p) (σ : DistState) :
    ∀ q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment (.ok p)).writes σ,
      q ∈ CellOf (genArgs N E C T r bx tx).worker (genLib plan N E C T r bx tx) (k23P N E r tx)
        (Statement.subsL p.todo) :=
  genK23_cont_cells plan env σ₀ hN hr hbx htx hreach (k23P_names N E r tx) vs hp
    (genK23_cont_pinned plan env σ₀ hN hr hbx htx hreach vs hp) σ

/-- CANDIDATE (round 27). **The segment cells at every reachable ready cursor but the start**:
the same bound at a ready cursor, which is the start cursor or pins `k23P` with no pinned name
bound in its code. -/
theorem genK23_ready_cells (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {p : Cursor}
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) (.ready (.ok p)))
    (hns : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) ≠ some (.ok p)) (σ : DistState) :
    ∀ q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment (.ok p)).writes σ,
      q ∈ CellOf (genArgs N E C T r bx tx).worker (genLib plan N E C T r bx tx) (k23P N E r tx)
        (Statement.subsL p.todo) := by
  rcases genK23_reach_pin plan env σ₀ hN hr hbx htx hreach p rfl with hs | ⟨-, hN', hpin⟩
  · exact absurd hs hns
  rw [genK23_program plan env σ₀ hr hbx htx]
  exact Unroll.program_segment_cells _ p hpin (npb_noPinBind (k23P_names N E r tx) hN') σ

#axiomsClean resolveCut_pin
#axiomsClean cutIn_pin
#axiomsClean k23Pre_pins
#axiomsClean genK23_start_walk
#axiomsClean walk_pinned
#axiomsClean genK23_next_pin
#axiomsClean genK23_reach_pin
#axiomsClean genK23_cont_pinned
#axiomsClean genK23_cont_cellsP
#axiomsClean genK23_ready_cells
#print axioms resolveCut_pin
#print axioms cutIn_pin
#print axioms k23Pre_pins
#print axioms genK23_start_walk
#print axioms walk_pinned
#print axioms genK23_next_pin
#print axioms genK23_reach_pin
#print axioms genK23_cont_pinned
#print axioms genK23_cont_cellsP
#print axioms genK23_ready_cells

/-! ## Round 27: the column stores of every reachable code (`NCB`)

`NCB l`: `l` has no `T.atom_add` and no `T.put_warp` (as `NCL`), and no statement of it, at any
depth, stores into a column buffer (`per_rank_buffer`, `per_expert_buffer`) except by an update
of `per_rank_buffer[i, tx]`, the `DD:75` form, and no `T.ld` has a column buffer operand
(`k23ColQ`). The walk and the cuts keep it (restating the round 22 `NCL` closure): a replayed
binding is a variable assignment, and the `T.ld` continuation stores into the site's own `dst`
operand. So every indexed store into a column buffer of every reachable code is an update of
`per_rank_buffer[i, tx]` (`genK23_ready_colStore`, `genK23_cont_colStore`), and with the pins of
round 27 the segment cells of a column buffer are cells of `per_rank_buffer[i, tx]` at a frame
binding `tx` to the thread index and `per_rank_buffer` to rank `r`'s buffer
(`genK23_ready_cellsCol`). -/

/-- Round 27. A column buffer name. -/
def isCol (m : Name) : Bool := m == `per_rank_buffer || m == `per_expert_buffer

/-- Round 27. An argument that names a column buffer cell. -/
def argCol : Argument → Bool
  | .pos (.index m _) | .keyword _ (.index m _) => isCol m
  | _ => Bool.false

/-- Round 27. The coordinates `[i, tx]` of `DD:75`. -/
def dd75Coords : List Index → Bool
  | [.atIndex (.ident i), .atIndex (.ident t)] => i == `i && t == `tx
  | _ => Bool.false

/-- Round 27. `s` itself stores into a column buffer other than by an update of
`per_rank_buffer[i, tx]`, or is a `T.ld` with a column buffer operand. -/
def k23ColQ : Statement → Bool
  | .assign (.index m _) _ => isCol m
  | .update (.index m cs) _ _ => m == `per_expert_buffer || (m == `per_rank_buffer && !dd75Coords cs)
  | .invoke `T.ld args => args.any argCol
  | _ => Bool.false

/-- Round 27. The statement predicate of `NCB`. -/
def k23CQ (s : Statement) : Bool := !s.namesCut || k23ColQ s

def NCB (l : List Statement) : Prop := Macro.anyNestedList k23CQ l = Bool.false

theorem ncb_nil : NCB [] := rfl

theorem ncb_cons {s : Statement} {l : List Statement} :
    NCB (s :: l) ↔ Macro.anyNested k23CQ s = Bool.false ∧ NCB l := by
  simp only [NCB, Macro.anyNestedList, Bool.or_eq_false_iff]

theorem ncb_tail {s : Statement} {l : List Statement} (h : NCB (s :: l)) : NCB l := (ncb_cons.1 h).2

theorem ncb_append : ∀ {l m : List Statement}, NCB (l ++ m) ↔ NCB l ∧ NCB m
  | [], m => by simp [ncb_nil]
  | s :: ss, m => by
    rw [List.cons_append, ncb_cons, ncb_cons, ncb_append]
    exact and_assoc.symm

theorem ncb_head {s : Statement} (h : Macro.anyNested k23CQ s = Bool.false) :
    s.namesCut = Bool.true ∧ k23ColQ s = Bool.false := by
  have h1 := anyNested_false_self h
  simp only [k23CQ, Bool.or_eq_false_iff, Bool.not_eq_false'] at h1
  exact h1

theorem ncb_unit {i : Name} {v : Nat} {B : List Statement} :
    Macro.anyNested k23CQ (Unroll.unit i v B) =
      Macro.anyNestedList k23CQ B := by
  simp [Unroll.unit, Macro.anyNested, Statement.namesCut, k23CQ, k23ColQ]

theorem ncb_units {i : Name} {B : List Statement} (hB : NCB B) : ∀ vs, NCB (Unroll.units i B vs)
  | [] => ncb_nil
  | v :: vs => show NCB (Unroll.unit i v B :: Unroll.units i B vs) from
      ncb_cons.2 ⟨by rw [ncb_unit]; exact hB, ncb_units hB vs⟩

theorem ncb_replayable : ∀ {l : List Statement}, l.all Unroll.replayable = Bool.true → NCB l
  | [], _ => ncb_nil
  | s :: ss, h => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    refine ncb_cons.2 ⟨?_, ncb_replayable h.2⟩
    obtain ⟨n, v, rfl, hv⟩ := replayable_shape h.1
    cases v <;> first
      | (obtain ⟨rfl, rfl⟩ := hv _ _ rfl; rfl)
      | simp [Macro.anyNested, k23CQ, k23ColQ, Statement.namesCut]

theorem ncb_dynamic {cells signals : List Name} {s : Statement} {l : LoopForm} {i : Name}
    {B : List Statement} (h : Unroll.dynamicCells? cells signals s = some (l, i, B))
    (hs : Macro.anyNested k23CQ s = Bool.false) : NCB B := by
  cases s with
  | loop bs it args body =>
    simp only [Unroll.dynamicCells?] at h
    repeat' split at h
    all_goals (try cases h)
    all_goals (simp only [Macro.anyNested, Bool.or_eq_false_iff] at hs; exact hs.2)
  | _ => simp [Unroll.dynamicCells?] at h

theorem ncb_branch {c : Value} {yes no : List Statement}
    (h : Macro.anyNested k23CQ (.branch c yes no) = Bool.false) : NCB yes ∧ NCB no := by
  simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
  exact ⟨h.1.2, h.2⟩

theorem ncb_dropWhile (p : Statement → Bool) : ∀ {l : List Statement}, NCB l → NCB (l.dropWhile p)
  | [], h => h
  | s :: ss, h => by
    simp only [List.dropWhile]
    split
    · exact ncb_dropWhile p (ncb_tail h)
    · exact h


theorem resolveSt_colc {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (tl : NCB q.todo) (h : q.resolveSt a args = .ok n) :
    Cursor.Conts (fun q' => NCB q'.todo) n := by
  obtain ⟨x, rfl, -⟩ := resolveSt_writes h
  intro vs y hy
  cases hy
  exact tl

theorem resolveLd_colc {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (hs : args.any argCol = Bool.false) (tl : NCB q.todo)
    (h : q.resolveLd a args = .ok n) : Cursor.Conts (fun q' => NCB q'.todo) n := by
  obtain ⟨-, -, -, -, -, dn, cs, -, k, -, -, -, hv, -, -, rfl, hk, -⟩ := Cursor.resolveLd_spec h
  intro vs x hx
  obtain ⟨cell, v, -, hl, rfl⟩ := hk vs x hx
  obtain ⟨i, rfl⟩ := Cursor.loadValue_literal hl
  refine ncb_cons.2 ⟨?_, tl⟩
  have hd : isCol dn = Bool.false := by
    rcases scaleArg_mem hv with hm | ⟨k', hm⟩
    · simpa [argCol] using List.any_eq_false.1 hs _ hm
    · simpa [argCol] using List.any_eq_false.1 hs _ hm
  unfold MemCut.literal
  split <;> simp [Macro.anyNested, Statement.namesCut, k23CQ, k23ColQ, hd]

theorem resolveWait_colc {q : Cursor} {a : Agent} {rel : Comm.Relation}
    {args : List Argument} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {n : Next (Except String Cursor)} (tl : NCB q.todo) (h : q.resolveWait a rel args layout = .ok n) :
    Cursor.Conts (fun q' => NCB q'.todo) n := by
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, rfl⟩ := Cursor.resolveWait_spec h
  intro vs x hx
  cases hx
  exact tl

theorem resolveBlockBarrier_colc {q : Cursor} {s : Statement} {a : Agent}
    {n : Next (Except String Cursor)} (hN : NCB (s :: q.todo)) (tl : NCB q.todo)
    (h : q.resolveBlockBarrier s a = .ok n) : Cursor.Conts (fun q' => NCB q'.todo) n := by
  obtain ⟨-, -, -, -, k, -, -, -, -, rfl⟩ := Cursor.resolveBlockBarrier_spec h
  intro vs x hx
  cases hx
  show NCB (if k % 2 = 0 then s :: q.todo else q.todo)
  split
  · exact hN
  · exact tl

theorem resolveRendezvous_colc {q : Cursor} {s : Statement} {a : Agent} {release : Bool}
    {m : Name} {n : Next (Except String Cursor)} (hN : NCB (s :: q.todo)) (tl : NCB q.todo)
    (h : q.resolveRendezvous s a release m = .ok n) : Cursor.Conts (fun q' => NCB q'.todo) n := by
  obtain ⟨x, -, -, ⟨e, -, rfl⟩ | ⟨-, rfl⟩⟩ := Cursor.resolveRendezvous_spec h
  · intro vs y hy
    cases hy
    exact hN
  · intro vs y hy
    cases hy
    show NCB (if x.phase % 2 = 0 then s :: q.todo else q.todo)
    split
    · exact hN
    · exact tl

theorem guardCut_colc {q : Cursor} {s : Statement} {a : Agent} {p : Addr}
    {reading : Frontend.SignalRegion.Reading} {mode : Dist.Mode}
    {n : Next (Except String Cursor)} (hN : NCB (s :: q.todo)) (h : q.guardCut s a p reading mode = .ok n) :
    Cursor.Conts (fun q' => NCB q'.todo) n := by
  obtain ⟨-, c, yes, no, hform, rfl⟩ := Cursor.guardCut_eq h
  obtain ⟨kg, he, hk, -⟩ := Cursor.signalGuard_shape a p mode (q.guardValue p reading c)
    (fun b => .ok {q with todo := (if b then yes else no) ++ q.todo})
  rw [he]
  intro vs x hx
  obtain ⟨b, hb⟩ := hk vs x hx
  cases hb
  obtain ⟨h1, tl⟩ := ncb_cons.1 hN
  refine ncb_append.2 ⟨?_, tl⟩
  rcases hform with ⟨y, n', rfl, rfl, rfl⟩ | ⟨body, rfl, rfl, rfl⟩
  · obtain ⟨hy, hn⟩ := ncb_branch h1
    cases b
    · simpa using hn
    · simpa using hy
  · have hb : NCB body := by
      have h2 := h1
      simp only [Macro.anyNested, Bool.or_eq_false_iff] at h2
      exact h2.2
    cases b
    · simpa using ncb_nil
    · simpa using ncb_append.2 ⟨hb, ncb_cons.2 ⟨h1, ncb_nil⟩⟩

theorem resolveCut_colc {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {n : Next (Except String Cursor)}
    (hN : NCB (s :: q.todo)) (h : q.resolveCut s a layout = .ok n) :
    Cursor.Conts (fun q' => NCB q'.todo) n := by
  have tl := ncb_tail hN
  have hs := (ncb_head (ncb_cons.1 hN).1).1
  have hq := (ncb_head (ncb_cons.1 hN).1).2
  unfold Cursor.resolveCut at h
  split at h
  all_goals first
    | (simp [Statement.namesCut] at hs; done)
    | with_reducible exact (Cursor.resolveGuard_guardCut h).elim fun _ ⟨_, _, hg⟩ => guardCut_colc hN hg
    | with_reducible exact resolveSt_colc tl h
    | exact resolveLd_colc (by simpa [k23ColQ] using hq) tl h
    | with_reducible exact resolveWait_colc tl h
    | with_reducible exact resolveBlockBarrier_colc hN tl h
    | with_reducible exact resolveRendezvous_colc hN tl h
    | cases h

theorem cutAfter_colc {ctx : Worker} {p : Cursor} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {f : Expr.Frame} {n : Next (Except String Cursor)}
    (hN : NCB p.todo) (h : p.cutAfter ctx layout f = .ok n) :
    Cursor.Conts (fun q' => NCB q'.todo) n := by
  unfold Cursor.cutAfter at h
  split at h
  · cases h
    trivial
  · rename_i s ss _ hr
    refine resolveCut_colc ?_ h
    rw [Cursor.todo_split] at hN
    have h2 := (ncb_append.1 hN).2
    rw [hr] at h2
    exact h2
  · cases h
  · obtain ⟨ops, -, hk⟩ := Expr.bind_ok h
    cases hk
    exact conts_mono' (fun x hx => by rw [hx.1]; exact ncb_nil) (Cursor.emitActions_todo _ ops)


def WalkColc (W : Walk) : Prop := ∀ f g r, W.run f = .ok (g, r) → NCB r

theorem dynK_colc {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit} {i : Name} {B : List Statement}
    {Wb : Walk} {after : List Statement} {K : Walk} (hK : WalkColc K)
    (hB : WalkColc Wb) (hBc : NCB B) (hA : NCB after) :
    ∀ vs, WalkColc (Unroll.dynK ctx signals chk i B Wb after K vs)
  | [] => hK
  | v :: vs => by
    intro f g r h
    obtain ⟨⟨g0, r0⟩, hgr, hk⟩ := Expr.bind_ok h
    have h0 := hB _ _ _ hgr
    cases r0 with
    | nil => exact dynK_colc hK hB hBc hA vs _ _ _ hk
    | cons t S =>
      simp only [Unroll.iterCont] at hk
      split at hk
      · obtain ⟨B', hB', hl⟩ := Expr.bind_ok hk
        obtain ⟨-, -, hr⟩ := Walk.map_ok hl
        cases hr
        obtain ⟨Rb, -, rfl, hR, -⟩ := Unroll.scopeStop_spec hB'
        refine ncb_cons.2 ⟨?_, ncb_append.2 ⟨ncb_units hBc vs, hA⟩⟩
        rw [ncb_unit]
        exact ncb_append.2 ⟨ncb_replayable hR, h0⟩
      · cases hk

theorem walk_colc {ctx : Worker} {lib : Ops.Library} (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (hN : NCB p.todo) : WalkColc (Unroll.walk ctx layout p lib) := by
  have leafR : ∀ chk (r : List Statement), NCB r → WalkColc (Walk.leaf chk r) := fun chk r hr f g r' h => by
    obtain ⟨-, -, he⟩ := Walk.map_ok h
    cases he
    exact hr
  have nilR : ∀ chk, WalkColc (Walk.leaf chk []) := fun chk => leafR chk [] ncb_nil
  unfold Unroll.walk
  split
  · intro f g r h
    obtain ⟨f0, -, h1⟩ := Expr.bind_ok h
    refine Unroll.walkL_rec ctx p.signals (Unroll.check ctx layout p) lib
      (fun W l => NCB l → WalkColc W)
      (fun s after _ hN' => leafR _ _ hN')
      (fun e _ _ f0 _ _ h => by cases h)
      (fun s _ K hK hN' f0 g r h => by
        obtain ⟨f1, -, h1⟩ := Expr.bind_ok h
        exact hK (ncb_tail hN') f1 g r h1)
      (fun c yes no after K k hb hv hP hN' f0 g r h => ?_)
      (fun s after K l i B hd hK hB hN' f0 g r h => ?_)
      (fun _ => nilR _)
      p.todo [] _ (fun _ => nilR _) (by simpa using hN) f0 g r h1
    · obtain ⟨v, -, hk⟩ := Expr.bind_ok h
      by_cases hv' : ∃ b : Bool, v = .boolean b
      · obtain ⟨b, rfl⟩ := hv'
        rw [hb] at hk
        obtain ⟨h1, h2⟩ := ncb_cons.1 hN'
        obtain ⟨hy, hn⟩ := ncb_branch h1
        refine hP b (ncb_append.2 ⟨?_, h2⟩) f0 g r hk
        cases b
        · simpa using hn
        · simpa using hy
      · rw [hv v fun b h => hv' ⟨b, h⟩] at hk
        cases hk
    · obtain ⟨vs, -, hk⟩ := Expr.bind_ok h
      obtain ⟨h1, h2⟩ := ncb_cons.1 hN'
      have hBc := ncb_dynamic hd h1
      exact dynK_colc (hK h2) (hB hBc) hBc h2 vs f0 g r hk
  · intro f g r h
    have h' : (fun x => (x, p.rest)) <$> (p.checkedEffect ctx layout lib).run f = .ok (g, r) := h
    cases hc : (p.checkedEffect ctx layout lib).run f with
    | error e => rw [hc] at h'; cases h'
    | ok g0 =>
    rw [hc] at h'
    cases h'
    rw [Cursor.todo_split] at hN
    exact (ncb_append.1 hN).2

open private mapNext from VeriTile.TileLang.Scale.CursorLoop in
theorem cutIn_colc {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f : Expr.Frame} {n : Next (Except String Cursor)}
    (hN : NCB p.todo) (h : Unroll.cutIn ctx layout p f = .ok n) :
    Cursor.Conts (fun q' => NCB q'.todo) n := by
  induction hsz : sizeOf p.todo using Nat.strong_induction_on generalizing p f n with
  | _ kk ih =>
  unfold Unroll.cutIn at h
  split at h
  · rename_i s ss _ hp
    split at h
    · rename_i i v Rb t S hu
      obtain ⟨rfl, hR, -⟩ := Unroll.unitHead_spec hu
      rw [hp] at hN
      obtain ⟨h1, hss⟩ := ncb_cons.1 hN
      rw [ncb_unit] at h1
      have hs : NCB (t :: S) := (ncb_append.1 h1).2
      split at h
      · cases h
      · split at h
        · rename_i g _
          obtain ⟨n0, h0, rfl⟩ := Walk.map_ok h
          have hc : Cursor.Conts (fun q' => NCB q'.todo) n0 := by
            split at h0
            · exact ih _ (by show sizeOf (t :: S) < kk; rw [← hsz, hp]; exact cutIn_nested_lt) hs h0 rfl
            · exact resolveCut_colc (q := Cursor.start g S p.signals) hs h0
          cases n0 with
          | finish => trivial
          | emitGroup e es k =>
            intro vs x hx
            obtain ⟨c, hc', hx⟩ := Expr.bind_ok hx
            have hct := hc vs c hc'
            unfold Unroll.exitAt at hx
            split at hx
            · cases hx
              exact ncb_cons.2 ⟨by rw [ncb_unit]; exact ncb_append.2 ⟨ncb_replayable hR, hct⟩, hss⟩
            · cases hx
        · cases h
    · exact cutAfter_colc hN h
  · exact cutAfter_colc hN h


theorem k23StartTodo_colc (N E C A T r tx : Nat) :
    NCB (k23StartTodo N E C A T r tx) := by
  have e : Macro.anyNestedList k23CQ (k23StartTodo N E C A T r tx) =
      Macro.anyNestedList k23CQ (k23StartTodo 0 0 0 0 0 0 0) := rfl
  unfold NCB
  rw [e]
  decide +kernel

theorem genK23_start_colc (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx tx : Nat} (hN : N < int32Limit) (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128)
    {p : Cursor} (h : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p)) :
    NCB p.todo := by
  obtain ⟨fr, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx h
  exact k23StartTodo_colc N E C A T r tx

theorem genK23_next_colc (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {p : Cursor}
    (σ : DistState) (hi : NCB p.todo) :
    Cursor.Conts (fun q => NCB q.todo) ((Unroll.program (genArgs N E C T r bx tx).worker
      (genArgs N E C T r bx tx).signalRegion (genLib plan N E C T r bx tx)).next (.ok p) σ) := by
  show Cursor.Conts _ (((Unroll.walk _ _ p _).run (p.frame σ) >>= fun fr =>
      Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
  cases hr : (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) with
  | error e => trivial
  | ok fr =>
    show Cursor.Conts _ ((Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
    cases hc : Unroll.cutIn (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (Nested.resume p fr.2) fr.1 with
    | error e => trivial
    | ok n =>
      have hn := cutIn_colc (walk_colc _ p hi (p.frame σ) fr.1 fr.2 hr) hc
      cases n with
      | finish => trivial
      | emitGroup h t k => exact hn

def K23CurColc : VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | .ready pc => ∀ p, pc = .ok p → NCB p.todo
  | .waiting _ _ k => ∀ vs p, k vs = .ok p → NCB p.todo

theorem genK23_reach_colc (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (h : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) c) : K23CurColc c := by
  induction h with
  | start h => intro p hp; subst hp; exact genK23_start_colc plan env σ₀ hN hr hbx htx h
  | @next pc σ c hpc hc ih =>
    rw [genK23_program plan env σ₀ hr hbx htx] at hc
    cases pc with
    | error e =>
      change Next.cursor (Next.finish : Next (Except String Cursor)) = some c at hc
      cases hc
    | ok p =>
      have hg := genK23_next_colc plan N E C T r bx tx σ (ih p rfl)
      revert hc hg
      generalize (Unroll.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (genLib plan N E C T r bx tx)).next (.ok p) σ = n
      intro hc hg
      cases n with
      | finish => cases hc
      | emitGroup h t k =>
        cases hc
        exact hg
  | fire _ _ ih => exact fun p hp => ih _ _ hp


theorem dd75Coords_spec {cs : List Index} (h : dd75Coords cs = Bool.true) :
    cs = [.atIndex (.ident `i), .atIndex (.ident `tx)] := by
  unfold dd75Coords at h
  split at h
  · simp only [Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨rfl, rfl⟩ := h
    rfl
  · cases h

/-- Round 27. Under `NCB`, an indexed store of the code into a column buffer is an update of
`per_rank_buffer[i, tx]`. -/
theorem ncb_colStore {l : List Statement} (h : NCB l) {n : Name} {cs : List Index}
    (hs : StoreAt (Statement.subsL l) n cs) (hn : isCol n = Bool.true) :
    n = `per_rank_buffer ∧ cs = [.atIndex (.ident `i), .atIndex (.ident `tx)] := by
  rcases hs with ⟨x, hx⟩ | ⟨o, x, hx⟩
  · have := anyNestedList_subsL l h _ hx
    simp [k23CQ, k23ColQ, Statement.namesCut, hn] at this
  · have := anyNestedList_subsL l h _ hx
    simp only [isCol, Bool.or_eq_true, beq_iff_eq] at hn
    rcases hn with rfl | rfl
    · simp [k23CQ, k23ColQ, Statement.namesCut] at this
      exact ⟨rfl, dd75Coords_spec this⟩
    · simp [k23CQ, k23ColQ, Statement.namesCut] at this

/-- CANDIDATE (round 27). **The column stores of reachable code, ready cursors**: at every
reachable ready cursor of every thread of every CTA, every indexed store of the code into a
column buffer is an update of `per_rank_buffer[i, tx]` (`DD:75`). No premise but the size bound. -/
theorem genK23_ready_colStore (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {p : Cursor}
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) (.ready (.ok p)))
    {n : Name} {cs : List Index} (hs : StoreAt (Statement.subsL p.todo) n cs) (hn : isCol n = Bool.true) :
    n = `per_rank_buffer ∧ cs = [.atIndex (.ident `i), .atIndex (.ident `tx)] :=
  ncb_colStore (genK23_reach_colc plan env σ₀ hN hr hbx htx hreach p rfl) hs hn

/-- CANDIDATE (round 27). **The column stores of reachable code, continuations**: the same at
every continuation of a reachable waiting group. -/
theorem genK23_cont_colStore (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {h : Emission} {t : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) (.waiting h t k))
    (vs : List (Option VeriTile.Triton.MemCell)) {p : Cursor} (hp : k vs = .ok p)
    {n : Name} {cs : List Index} (hs : StoreAt (Statement.subsL p.todo) n cs) (hn : isCol n = Bool.true) :
    n = `per_rank_buffer ∧ cs = [.atIndex (.ident `i), .atIndex (.ident `tx)] :=
  ncb_colStore (genK23_reach_colc plan env σ₀ hN hr hbx htx hreach vs p hp) hs hn

/-- CANDIDATE (round 27). **The segment cells at a reachable ready cursor, by column**: at every
reachable ready cursor but the start, every write of the segment is a non-global cell; or a cell
of `per_rank_buffer[i, tx]` at a frame pinning `k23P` (`tx` the thread index, `per_rank_buffer`
rank `r`'s buffer); or the cell of an indexed store into a name that is not a column buffer, at
such a frame; or a write of a call of the code at such a frame (`genK23_ready_cells`,
`genK23_ready_colStore`). Not shown here: that a name other than the two column buffers is never
bound to a column buffer region, and that no call writes a column cell. -/
theorem genK23_ready_cellsCol (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {p : Cursor}
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) (.ready (.ok p)))
    (hns : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) ≠ some (.ok p)) (σ : DistState) :
    ∀ q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment (.ok p)).writes σ,
      (∀ g, q.space ≠ .global g) ∨
      (∃ f, Pinned (k23P N E r tx) f ∧ q ∈ Expr.indexCell f `per_rank_buffer [.atIndex (.ident `i), .atIndex (.ident `tx)]) ∨
      (∃ n cs, isCol n = Bool.false ∧ StoreAt (Statement.subsL p.todo) n cs ∧
        ∃ f, Pinned (k23P N E r tx) f ∧ q ∈ Expr.indexCell f n cs) ∨
      (∃ c args, Statement.invoke c args ∈ Statement.subsL p.todo ∧ ∃ f k, Pinned (k23P N E r tx) f ∧
        contractFor (genArgs N E C T r bx tx).worker.toContext f (.invoke c args)
          (genArgs N E C T r bx tx).worker.agent (genLib plan N E C T r bx tx) = .ok k ∧ ∃ σ, q ∈ k.writes σ) := by
  intro q hq
  rcases genK23_ready_cells plan env σ₀ hN hr hbx htx hreach hns σ q hq with h1 | ⟨n, cs, hs, f, hf, hc⟩ | h3
  · exact .inl h1
  · cases hn : isCol n
    · exact .inr (.inr (.inl ⟨n, cs, hn, hs, f, hf, hc⟩))
    · obtain ⟨rfl, rfl⟩ := genK23_ready_colStore plan env σ₀ hN hr hbx htx hreach hs hn
      exact .inr (.inl ⟨f, hf, hc⟩)
  · exact .inr (.inr (.inr h3))

#axiomsClean resolveCut_colc
#axiomsClean walk_colc
#axiomsClean cutIn_colc
#axiomsClean genK23_reach_colc
#axiomsClean genK23_ready_colStore
#axiomsClean genK23_cont_colStore
#axiomsClean genK23_ready_cellsCol
#print axioms resolveCut_colc
#print axioms walk_colc
#print axioms cutIn_colc
#print axioms genK23_reach_colc
#print axioms genK23_ready_colStore
#print axioms genK23_cont_colStore
#print axioms genK23_ready_cellsCol


/-! ## Round 28: no name but the two column buffers is bound to a column region (`ColOK`)

`ColOK names`: every buffer that `names` binds to a name other than `per_rank_buffer` and
`per_expert_buffer` is local or outside the two column regions (`NotCol`), in the style of
`StoreHome`. An expression step rebinds a buffer only to the name that held it, an allocation
binds a local buffer, and loop scopes bind integers, so a walk keeps `ColOK` together with the
pins of round 27 (`walk_pinCol`), and its write bound `CellOfC` gives the writing frame both. -/

/-- Round 28. A local cell, or a cell outside the two column regions. -/
def NotCol (p : Addr) : Prop := (∀ g, p.space ≠ .global g) ∨ p.region ∉ k23ColRegions

theorem notCol_baseClosed : BaseClosed NotCol := by
  rintro p q hs hr (h | h)
  · exact .inl fun q' => hs ▸ h q'
  · exact .inr (hr ▸ h)

theorem notCol_local (p : Addr) (h : ∀ q, p.space ≠ .global q) : NotCol p := .inl h

/-- Round 28. **The alias invariant**: a name bound to a column-region buffer is a column buffer. -/
def ColOK (names : List (Name × Expr.Scalar)) : Prop :=
  ∀ n r, (n, Expr.Scalar.region r) ∈ names → isCol n = Bool.false → NotCol r.base

theorem colOK_storeHome {names : List (Name × Expr.Scalar)} (h : ColOK names) {L : List Name}
    (hL : ∀ n ∈ L, isCol n = Bool.false) : StoreHome L NotCol names :=
  fun n r hm hn => h n r hm (hL n hn)

theorem colOK_append {xs ys : List (Name × Expr.Scalar)} (hx : ∀ n r, (n, Expr.Scalar.region r) ∉ xs)
    (hy : ColOK ys) : ColOK (xs ++ ys) := by
  intro n r hm hc
  rcases List.mem_append.1 hm with hm | hm
  · exact absurd hm (hx n r)
  · exact hy n r hm hc

theorem regionsIn_colOK {names names' : List (Name × Expr.Scalar)} (h : RegionsIn names names')
    (hs : ColOK names) : ColOK names' := fun n r hm hc => hs n r (h n r hm) hc

/-- Round 28. The pins of `P` and the alias invariant. -/
def PinCol (P : List (Name × Expr.Scalar)) (f : Expr.Frame) : Prop := Pinned P f ∧ ColOK f.names

/-- Round 28. `CellOf` with frames that also satisfy `ColOK`. -/
def CellOfC (ctx : Worker) (lib : Ops.Library) (P : List (Name × Expr.Scalar)) (L : List Statement) :
    Set Addr :=
  {q | (∀ g, q.space ≠ .global g) ∨
    (∃ n cs, StoreAt L n cs ∧ ∃ f, PinCol P f ∧ q ∈ Expr.indexCell f n cs) ∨
    (∃ c args, Statement.invoke c args ∈ L ∧ ∃ f k, PinCol P f ∧
      contractFor ctx.toContext f (.invoke c args) ctx.agent lib = .ok k ∧ ∃ σ, q ∈ k.writes σ)}

section
variable {ctx : Worker} {lib : Ops.Library} {P : List (Name × Expr.Scalar)} {L : List Statement}

theorem stepFx_pinCol (hA : NoPinBind P L) (s : Statement) (hs : s ∈ L) :
    FxPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) (stepFx s) where
  keeps f f' h hr := by
    refine ⟨(stepFx_pin (ctx := ctx) (lib := lib) hA s hs).keeps f f' h.1 hr, ?_⟩
    obtain ⟨ns, w, rfl, -, -, hn⟩ := (Expr.step_congr f f.memory s (fun _ _ => rfl)).2.2 f' hr
    exact fun n r hm hc => h.2 n r (hn n r hm) hc
  writes f h p hp := by
    cases s with
    | assign dst x =>
      cases dst with
      | index n coords => exact .inr (.inl ⟨n, coords, .inl ⟨x, hs⟩, f, h, hp⟩)
      | _ => simp [stepFx, Expr.stepWrites] at hp
    | update dst o x =>
      cases dst with
      | index n coords => exact .inr (.inl ⟨n, coords, .inr ⟨o, x, hs⟩, f, h, hp⟩)
      | _ => simp [stepFx, Expr.stepWrites] at hp
    | _ => simp [stepFx, Expr.stepWrites] at hp

theorem allocFx_pinCol (a : Allocation) (ha : ∀ v, (a.name, v) ∉ P) :
    FxPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) (allocFx ctx a) where
  keeps f f' h hr := by
    refine ⟨(allocFx_pin (ctx := ctx) (lib := lib) (L := L) a ha).keeps f f' h.1 hr, ?_⟩
    intro n r hm hc
    have hs : StoreHome [n] NotCol f.names := by
      intro n' r' hm' hn'
      simp only [List.mem_singleton] at hn'
      subst hn'
      exact h.2 _ _ hm' hc
    exact (allocFx_stores (N := [n]) notCol_local ctx a).keeps f f' hs hr n r hm (by simp)
  writes _ _ p hp := by simp [allocFx] at hp

theorem invokeFx_pinCol (n : Name) (args : List Argument) (hs : Statement.invoke n args ∈ L) :
    FxPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) (invokeFx ctx (.invoke n args) lib) where
  keeps f f' h hr := by
    simp only [invokeFx, applyContract] at hr
    obtain ⟨k, -, hr⟩ := Expr.bind_ok hr
    split at hr <;> cases hr
    exact h
  writes f h p hp := by
    simp only [invokeFx] at hp
    split at hp
    · rename_i k hkb; exact .inr (.inr ⟨n, args, hs, f, k, h, hkb, f.memory, hp⟩)
    · simp at hp

theorem scope_pinCol {Q : Addr → Prop} {bs : List (Name × Expr.Scalar)} {body : Fx}
    (hbs : ∀ x ∈ bs, ∀ v, (x.1, v) ∉ P) (hbr : ∀ n r, (n, Expr.Scalar.region r) ∉ bs)
    (hb : FxPin (PinCol P) (PinCol P) Q body) : FxPin (PinCol P) (PinCol P) Q (Fx.scope bs body) where
  keeps f f' h hr := by
    obtain ⟨g, -, hr⟩ := Expr.bind_ok hr
    cases hr; exact h
  writes f h p hp := hb.writes _ ⟨pinned_bind bs hbs h.1 _, colOK_append hbr h.2⟩ p hp

mutual
/-- Round 28. **Statements** keep `PinCol` and write only cells of `CellOfC`. -/
theorem stmtFx_pinCol (hA : NoPinBind P L) :
    ∀ (s : Statement), (∀ t ∈ s.subs, t ∈ L) →
      FxPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) (stmtFx ctx s lib)
  | .assign dst x, hL => by
    have hs := hL _ (Statement.mem_subs_self _)
    cases dst <;> cases x
    all_goals first
      | exact stepFx_pinCol hA _ hs
      | (simp only [stmtFx]
         split
         · rename_i a ha
           have he := List.find?_some ha
           simp only [beq_iff_eq] at he
           exact allocFx_pinCol a (by rw [he]; exact hA _ hs _ (by simp [Statement.binders]))
         · exact stepFx_pinCol hA _ hs)
  | .annotate .., hL => stepFx_pinCol hA _ (hL _ (Statement.mem_subs_self _))
  | .update .., hL => stepFx_pinCol hA _ (hL _ (Statement.mem_subs_self _))
  | .invoke n args, hL => invokeFx_pinCol n args (hL _ (Statement.mem_subs_self _))
  | .ret .., hL => stepFx_pinCol hA _ (hL _ (Statement.mem_subs_self _))
  | .kernel .., hL => stepFx_pinCol hA _ (hL _ (Statement.mem_subs_self _))
  | .role .., hL => stepFx_pinCol hA _ (hL _ (Statement.mem_subs_self _))
  | .assertStatic .., hL => stepFx_pinCol hA _ (hL _ (Statement.mem_subs_self _))
  | .breakLoop, hL => stepFx_pinCol hA _ (hL _ (Statement.mem_subs_self _))
  | .continueLoop, hL => stepFx_pinCol hA _ (hL _ (Statement.mem_subs_self _))
  | .whileLoop cv code, hL =>
    FxPin.counter (stmtsFx_pinCol hA code (fun t h => hL t (by simp [Statement.subs, h]))) cv code
  | .branch c yes no, hL => by
    refine FxPin.cond fun _ r _ _ => FxPin.mono ?_ (fun _ h => h.1) (fun _ h => h)
    cases r with
    | boolean b =>
      cases b
      · exact stmtsFx_pinCol hA no (fun t h => hL t (by simp [Statement.subs, h]))
      · exact stmtsFx_pinCol hA yes (fun t h => hL t (by simp [Statement.subs, h]))
    | _ => exact FxPin.fail _
  | .loop bs iter args code, hL => by
    simp only [stmtFx]
    split
    · rename_i l hl
      have hB := hA _ (hL _ (Statement.mem_subs_self _))
      refine FxPin.cond fun f plan _ hf => FxPin.mono
        (FxPin.iter plan fun b hb => scope_pinCol
          (fun x hx v => hB x.1 (by simp only [Statement.binders, hl]; exact loopPlan_binders hf b hb x hx) v)
          (loopPlan_integer hf b hb)
          (stmtsFx_pinCol hA code (fun t h => hL t (by simp [Statement.subs, h]))))
        (fun _ h => h.1) (fun _ h => h)
    · exact FxPin.fail _

/-- Round 28. **Statement lists.** -/
theorem stmtsFx_pinCol (hA : NoPinBind P L) :
    ∀ (ss : List Statement), (∀ t ∈ Statement.subsL ss, t ∈ L) →
      FxPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) (stmtsFx ctx ss lib)
  | [], _ => FxPin.ok fun _ h => h
  | s :: ss, hL =>
    FxPin.seq (stmtFx_pinCol hA s (fun t h => hL t (by simp [Statement.subsL, h])))
      (stmtsFx_pinCol hA ss (fun t h => hL t (by simp [Statement.subsL, h])))
end

open private store from VeriTile.TileLang.Scale.Cursor in
theorem writeback_pinCol (pending : Option LocalWord) :
    FxPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) (LocalWord.writeback ctx pending) := by
  unfold LocalWord.writeback
  split
  · exact FxPin.ok fun _ h => h
  split
  · split
    · rename_i hth hsp
      refine ⟨fun f f' h hr => (by cases hr; exact h), fun _ _ p hp => ?_⟩
      simp only [store, Set.mem_singleton_iff] at hp
      subst hp
      exact .inl fun q h => by rw [hsp] at h; cases h
    · exact FxPin.fail _
  · exact FxPin.fail _

theorem flat_pinCol (hA : NoPinBind P L) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (hL : ∀ t ∈ Statement.subsL p.todo, t ∈ L) :
    WalkPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) (Nested.flat ctx layout p lib) := by
  have h : FxPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) (p.checkedEffect ctx layout lib) := by
    unfold Cursor.checkedEffect Cursor.effect
    refine FxPin.seq ?_ (FxPin.cond fun _ _ _ _ => FxPin.ok fun _ h => h.1)
    split
    · exact FxPin.fail _
    · rename_i code hc
      have : code = p.code := by
        unfold Cursor.localPrefix at hc
        split at hc
        · cases hc
        · cases hc; rfl
      subst this
      exact FxPin.seq (writeback_pinCol _)
        (stmtsFx_pinCol hA _ fun t h => hL t (Statement.subsL_takeWhile _ _ t h))
  refine ⟨fun f f' hs hr => ?_, h.writes⟩
  obtain ⟨g, hg, rfl⟩ := Walk.map_ok hr
  obtain ⟨g₀, hg₀, rfl⟩ := Walk.map_ok hg
  exact h.keeps f g₀ hs hg₀

theorem scopeW_pinCol {O : Expr.Frame → Prop} {i : Name} {v : Nat} {W : Walk}
    {κ : Expr.Frame → List Statement → Walk} (hi : ∀ w, (i, w) ∉ P)
    (hW : WalkPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) W)
    (hκ : ∀ g r, WalkPin (PinCol P) O (· ∈ CellOfC ctx lib P L) (κ g r)) :
    WalkPin (PinCol P) O (· ∈ CellOfC ctx lib P L) (Unroll.scopeW i v W κ) where
  keeps f f' h hr := by
    obtain ⟨fr, hfr, rfl⟩ := Walk.map_ok hr
    obtain ⟨gr, -, hk⟩ := Expr.bind_ok hfr
    exact (hκ gr.1 gr.2).keeps { f with memory := gr.1.memory } fr.1 h
      (by show Prod.fst <$> _ = _; rw [hk]; rfl)
  writes f h p hp := by
    simp only [Walk.fx, Unroll.scopeW, Set.mem_union] at hp
    rcases hp with hp | hp
    · exact hW.writes _ ⟨pinned_bind [(i, .integer v)] (by simpa using hi) h.1 [i],
        colOK_append (xs := [(i, .integer v)]) (by simp) h.2⟩ p hp
    · split at hp
      · rename_i gr _
        exact (hκ gr.1 gr.2).writes { f with memory := gr.1.memory } h p hp
      · simp at hp

theorem dynK_pinCol {signals : List Name} {chk : List Statement → Expr.Frame → Except String Unit}
    {i : Name} {B : List Statement} {Wb : Walk} {after : List Statement} {K : Walk}
    (hi : ∀ w, (i, w) ∉ P)
    (hK : WalkPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) K)
    (hB : WalkPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) Wb) :
    ∀ vs, WalkPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L)
      (Unroll.dynK ctx signals chk i B Wb after K vs)
  | [] => hK
  | v :: vs => scopeW_pinCol hi hB fun g r => by
      cases r with
      | nil => exact dynK_pinCol hi hK hB vs
      | cons t S =>
        simp only [Unroll.iterCont]
        split
        · exact WalkPin.cond fun _ _ _ _ => WalkPin.leaf (fun _ h => h.1) _ _
        · exact WalkPin.fail _

/-- CANDIDATE (round 28). **The walk keeps `PinCol`** and writes only cells of `CellOfC`
(`Unroll.walk_pin` with the alias invariant). -/
theorem walk_pinCol (hA : NoPinBind P L) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (hL : ∀ t ∈ Statement.subsL p.todo, t ∈ L) :
    WalkPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) (Unroll.walk ctx layout p lib) := by
  unfold Unroll.walk
  split
  · refine WalkPin.seq (writeback_pinCol _) ?_
    refine Unroll.walkL_rec ctx p.signals (Unroll.check ctx layout p) lib
      (fun W l => (∀ t ∈ Statement.subsL l, t ∈ L) →
        WalkPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) W)
      (fun s after _ _ => WalkPin.leaf (fun _ h => h) _ _)
      (fun e _ _ => WalkPin.fail e)
      (fun s _ _ hK hL => WalkPin.seq
        (stmtFx_pinCol hA s fun t h => hL t (by simp [Statement.subsL, h]))
        (hK fun t h => hL t (by simp [Statement.subsL, h])))
      (fun c yes no after K k hb hv hP hL => ?_)
      (fun s after K l i B hd hK hB hL => WalkPin.cond fun f vs _ hvs =>
        WalkPin.mono (dynK_pinCol (hA s (hL s (by simp [Statement.subsL, Statement.mem_subs_self])) i
            (Unroll.dynamicCells_binder hd))
          (hK fun t h => hL t (by simp [Statement.subsL, h]))
          (hB fun t h => hL t (by simp [Statement.subsL, Unroll.dynamicCells_subs hd t h])) vs)
          (fun _ h => h.1) (fun _ h => h))
      (fun _ => WalkPin.leaf (fun _ h => h) _ _) p.todo [] _ (fun _ => WalkPin.leaf (fun _ h => h) _ _)
      (by simpa using hL)
    refine WalkPin.cond fun _ v _ _ => WalkPin.mono ?_ (fun _ h => h.1) (fun _ h => h)
    by_cases hv' : ∃ b : Bool, v = .boolean b
    · obtain ⟨b, rfl⟩ := hv'
      rw [hb]
      refine hP b fun t ht => hL t ?_
      rw [Statement.subsL_append] at ht
      simp only [Statement.subsL, Statement.subs, List.mem_append, List.mem_cons] at ht ⊢
      cases b <;> simp only [Bool.false_eq_true, if_false, if_true] at ht <;> tauto
    · rw [hv v fun b h => hv' ⟨b, h⟩]
      exact WalkPin.fail _
  · exact flat_pinCol hA layout p hL

/-- CANDIDATE (round 28). **The segment, with the alias invariant**: at a cursor that pins `P`
(bound by no statement of its code) and satisfies `ColOK`, every write of the program segment
is a non-global cell, an indexed-store cell or a call write at a frame satisfying `PinCol P`. -/
theorem program_segment_cellsC (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (hp : ∀ n v, (n, v) ∈ P → p.names.lookup n = some v) (hc : ColOK p.names)
    (hA : NoPinBind P (Statement.subsL p.todo)) (σ : DistState) :
    ∀ q ∈ ((Unroll.program ctx layout lib).segment (.ok p)).writes σ,
      q ∈ CellOfC ctx lib P (Statement.subsL p.todo) := by
  intro q hq
  exact (walk_pinCol hA layout p (fun _ h => h)).writes { p.frame (.single default) with memory := σ }
    ⟨hp, hc⟩ q hq

/-- CANDIDATE (round 28). **A walk keeps `ColOK`** (`walk_pinCol` with no pins). -/
theorem walk_colOK (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (hc : ColOK p.names) {σ : DistState} {fr : Expr.Frame × List Statement}
    (hr : (Unroll.walk ctx layout p lib).run (p.frame σ) = .ok fr) : ColOK fr.1.names :=
  ((walk_pinCol (P := []) (L := Statement.subsL p.todo) (fun _ _ _ _ _ h => by simp at h) layout p
    (fun _ h => h)).keeps (p.frame σ) fr.1 ⟨fun _ _ h => by simp at h, hc⟩
    (by show Prod.fst <$> _ = _; rw [hr]; rfl)).2

end

/-! ### `ColOK` along every run -/

/-- Round 28. **The start frame satisfies `ColOK`**: the exchange cells are local, the scalars
bind no region, and every tensor is bound to its own name, in its own region. -/
theorem genK23_start_colOK {N E C T r bx tx : Nat} {σ₀ : DistState} {fr : Expr.Frame}
    (h : (genArgs N E C T r bx tx).toExecFrame σ₀ none = .ok fr) : ColOK (wFrame r bx tx fr).names := by
  intro n reg hm hn
  rcases List.mem_append.1 hm with hm | hm
  · simp only [wxs, WarpShuffle.bindings, List.mem_cons, Prod.mk.injEq, Expr.Scalar.region.injEq,
      List.not_mem_nil, or_false] at hm
    rcases hm with ⟨-, rfl⟩ | ⟨-, rfl⟩ <;> exact .inl (by simp)
  · unfold ScaleArgs.toExecFrame at h
    split at h
    · cases h
    split at h
    · cases h
    cases h
    rcases List.mem_append.1 hm with hm | hm
    · have := (List.of_mem_zip hm).2
      simp at this
    · simp only [genArgs, tensors, List.mem_cons, Prod.mk.injEq, Expr.Scalar.region.injEq,
        List.not_mem_nil, or_false] at hm
      rcases hm with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ |
          ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ |
          ⟨rfl, rfl⟩
      all_goals first
        | (simp [isCol] at hn; done)
        | exact .inr (by simp [view, k23ColRegions])

theorem genK23_start_colOKc (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx tx : Nat} (hN : N < int32Limit) (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128)
    {p : Cursor} (h : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p)) :
    ColOK p.names := by
  obtain ⟨fr, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx h
  exact genK23_start_colOK hf

/-- CANDIDATE (round 28). **One program step keeps `ColOK`**: the walk keeps it (`walk_colOK`),
and a cut at a `namesCut` site binds a buffer only where the walk's frame does (`cutIn_names`). -/
theorem genK23_next_colOK (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {p : Cursor} (σ : DistState)
    (hc : NCL p.todo) (hi : ColOK p.names) :
    Cursor.Conts (fun q => ColOK q.names) ((Unroll.program (genArgs N E C T r bx tx).worker
      (genArgs N E C T r bx tx).signalRegion (genLib plan N E C T r bx tx)).next (.ok p) σ) := by
  show Cursor.Conts _ (((Unroll.walk _ _ p _).run (p.frame σ) >>= fun fr =>
      Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
  cases hr : (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) with
  | error e => trivial
  | ok fr =>
    have hs : ColOK fr.1.names := walk_colOK _ p hi hr
    show Cursor.Conts _ ((Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
    cases hc' : Unroll.cutIn (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (Nested.resume p fr.2) fr.1 with
    | error e => trivial
    | ok n =>
      have hn := Unroll.cutIn_names (rest_namesCut (walk_clean _ p hc (p.frame σ) fr.1 fr.2 hr)) hc'
      cases n with
      | finish => trivial
      | emitGroup h t k => exact fun vs q hq => regionsIn_colOK (hn vs q hq) hs

/-- Round 28. `ColOK` at a program state: at a ready cursor, and at every continuation of a
waiting group. -/
def K23CurColOK : VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | .ready pc => ∀ p, pc = .ok p → ColOK p.names
  | .waiting _ _ k => ∀ vs p, k vs = .ok p → ColOK p.names

/-- CANDIDATE (round 28). **(1) The alias invariant along every run**: at every reachable state
of every thread of every CTA (`bx ≥ 1` included), every cursor binds a buffer in a column region
only to `per_rank_buffer` or `per_expert_buffer`. No premise but the size bound. -/
theorem genK23_reach_colOK (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (h : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) c) : K23CurColOK c := by
  induction h with
  | start h => intro p hp; subst hp; exact genK23_start_colOKc plan env σ₀ hN hr hbx htx h
  | @next pc σ c hpc hc ih =>
    have hC := genK23_reach_clean plan env σ₀ hN hr hbx htx hpc
    rw [genK23_program plan env σ₀ hr hbx htx] at hc
    cases pc with
    | error e =>
      change Next.cursor (Next.finish : Next (Except String Cursor)) = some c at hc
      cases hc
    | ok p =>
      have hg := genK23_next_colOK plan N E C T r bx tx σ (hC p rfl) (ih p rfl)
      revert hc hg
      generalize (Unroll.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (genLib plan N E C T r bx tx)).next (.ok p) σ = n
      intro hc hg
      cases n with
      | finish => cases hc
      | emitGroup h t k =>
        cases hc
        exact hg
  | fire _ _ ih => exact fun p hp => ih _ _ hp

/-- CANDIDATE (round 28). **The segment cells at a reachable ready cursor but the start, with the
alias invariant**: `genK23_ready_cells` with frames that also satisfy `ColOK`. -/
theorem genK23_ready_cellsC (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {p : Cursor}
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) (.ready (.ok p)))
    (hns : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) ≠ some (.ok p)) (σ : DistState) :
    ∀ q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment (.ok p)).writes σ,
      q ∈ CellOfC (genArgs N E C T r bx tx).worker (genLib plan N E C T r bx tx) (k23P N E r tx)
        (Statement.subsL p.todo) := by
  rcases genK23_reach_pin plan env σ₀ hN hr hbx htx hreach p rfl with hs | ⟨-, hN', hpin⟩
  · exact absurd hs hns
  rw [genK23_program plan env σ₀ hr hbx htx]
  exact program_segment_cellsC _ p hpin (genK23_reach_colOK plan env σ₀ hN hr hbx htx hreach p rfl)
    (npb_noPinBind (k23P_names N E r tx) hN') σ
/-- Round 28. `s` itself is a tile-operator call with a column buffer operand, other than the
`DD:91` copy `T.copy(per_rank_buffer, rank_prefix_matrix)`. -/
def k23CallQ : Statement → Bool
  | .invoke `T.copy [.pos (.ident `per_rank_buffer), .pos (.ident `rank_prefix_matrix)] => Bool.false
  | .invoke c args => ((tileSignatureAt .tileScale c).isSome || (tileSignature? c).isSome) &&
      (argHeadNames args).any isCol
  | _ => Bool.false

/-- Round 28. The statement predicate of `NCB2`: `k23CQ`, or a call of `k23CallQ`. -/
def k23CQ2 (s : Statement) : Bool := k23CQ s || k23CallQ s

def NCB2 (l : List Statement) : Prop := Macro.anyNestedList k23CQ2 l = Bool.false

theorem nc2_nil : NCB2 [] := rfl

theorem nc2_cons {s : Statement} {l : List Statement} :
    NCB2 (s :: l) ↔ Macro.anyNested k23CQ2 s = Bool.false ∧ NCB2 l := by
  simp only [NCB2, Macro.anyNestedList, Bool.or_eq_false_iff]

theorem nc2_tail {s : Statement} {l : List Statement} (h : NCB2 (s :: l)) : NCB2 l := (nc2_cons.1 h).2

theorem nc2_append : ∀ {l m : List Statement}, NCB2 (l ++ m) ↔ NCB2 l ∧ NCB2 m
  | [], m => by simp [nc2_nil]
  | s :: ss, m => by
    rw [List.cons_append, nc2_cons, nc2_cons, nc2_append]
    exact and_assoc.symm

theorem nc2_head {s : Statement} (h : Macro.anyNested k23CQ2 s = Bool.false) :
    s.namesCut = Bool.true ∧ k23ColQ s = Bool.false ∧ k23CallQ s = Bool.false := by
  have h1 := anyNested_false_self h
  simp only [k23CQ2, k23CQ, Bool.or_eq_false_iff, Bool.not_eq_false'] at h1
  exact ⟨h1.1.1, h1.1.2, h1.2⟩

theorem nc2_unit {i : Name} {v : Nat} {B : List Statement} :
    Macro.anyNested k23CQ2 (Unroll.unit i v B) =
      Macro.anyNestedList k23CQ2 B := by
  simp [Unroll.unit, Macro.anyNested, Statement.namesCut, k23CQ2, k23CQ, k23CallQ, k23ColQ]

theorem nc2_units {i : Name} {B : List Statement} (hB : NCB2 B) : ∀ vs, NCB2 (Unroll.units i B vs)
  | [] => nc2_nil
  | v :: vs => show NCB2 (Unroll.unit i v B :: Unroll.units i B vs) from
      nc2_cons.2 ⟨by rw [nc2_unit]; exact hB, nc2_units hB vs⟩

theorem nc2_replayable : ∀ {l : List Statement}, l.all Unroll.replayable = Bool.true → NCB2 l
  | [], _ => nc2_nil
  | s :: ss, h => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    refine nc2_cons.2 ⟨?_, nc2_replayable h.2⟩
    obtain ⟨n, v, rfl, hv⟩ := replayable_shape h.1
    cases v <;> first
      | (obtain ⟨rfl, rfl⟩ := hv _ _ rfl; rfl)
      | simp [Macro.anyNested, k23CQ2, k23CQ, k23ColQ, k23CallQ, Statement.namesCut]

theorem nc2_dynamic {cells signals : List Name} {s : Statement} {l : LoopForm} {i : Name}
    {B : List Statement} (h : Unroll.dynamicCells? cells signals s = some (l, i, B))
    (hs : Macro.anyNested k23CQ2 s = Bool.false) : NCB2 B := by
  cases s with
  | loop bs it args body =>
    simp only [Unroll.dynamicCells?] at h
    repeat' split at h
    all_goals (try cases h)
    all_goals (simp only [Macro.anyNested, Bool.or_eq_false_iff] at hs; exact hs.2)
  | _ => simp [Unroll.dynamicCells?] at h

theorem nc2_branch {c : Value} {yes no : List Statement}
    (h : Macro.anyNested k23CQ2 (.branch c yes no) = Bool.false) : NCB2 yes ∧ NCB2 no := by
  simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
  exact ⟨h.1.2, h.2⟩

theorem nc2_dropWhile (p : Statement → Bool) : ∀ {l : List Statement}, NCB2 l → NCB2 (l.dropWhile p)
  | [], h => h
  | s :: ss, h => by
    simp only [List.dropWhile]
    split
    · exact nc2_dropWhile p (nc2_tail h)
    · exact h


theorem resolveSt_colc2 {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (tl : NCB2 q.todo) (h : q.resolveSt a args = .ok n) :
    Cursor.Conts (fun q' => NCB2 q'.todo) n := by
  obtain ⟨x, rfl, -⟩ := resolveSt_writes h
  intro vs y hy
  cases hy
  exact tl

theorem resolveLd_colc2 {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (hs : args.any argCol = Bool.false) (tl : NCB2 q.todo)
    (h : q.resolveLd a args = .ok n) : Cursor.Conts (fun q' => NCB2 q'.todo) n := by
  obtain ⟨-, -, -, -, -, dn, cs, -, k, -, -, -, hv, -, -, rfl, hk, -⟩ := Cursor.resolveLd_spec h
  intro vs x hx
  obtain ⟨cell, v, -, hl, rfl⟩ := hk vs x hx
  obtain ⟨i, rfl⟩ := Cursor.loadValue_literal hl
  refine nc2_cons.2 ⟨?_, tl⟩
  have hd : isCol dn = Bool.false := by
    rcases scaleArg_mem hv with hm | ⟨k', hm⟩
    · simpa [argCol] using List.any_eq_false.1 hs _ hm
    · simpa [argCol] using List.any_eq_false.1 hs _ hm
  unfold MemCut.literal
  split <;> simp [Macro.anyNested, Statement.namesCut, k23CQ2, k23CQ, k23CallQ, k23ColQ, hd]

theorem resolveWait_colc2 {q : Cursor} {a : Agent} {rel : Comm.Relation}
    {args : List Argument} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {n : Next (Except String Cursor)} (tl : NCB2 q.todo) (h : q.resolveWait a rel args layout = .ok n) :
    Cursor.Conts (fun q' => NCB2 q'.todo) n := by
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, rfl⟩ := Cursor.resolveWait_spec h
  intro vs x hx
  cases hx
  exact tl

theorem resolveBlockBarrier_colc2 {q : Cursor} {s : Statement} {a : Agent}
    {n : Next (Except String Cursor)} (hN : NCB2 (s :: q.todo)) (tl : NCB2 q.todo)
    (h : q.resolveBlockBarrier s a = .ok n) : Cursor.Conts (fun q' => NCB2 q'.todo) n := by
  obtain ⟨-, -, -, -, k, -, -, -, -, rfl⟩ := Cursor.resolveBlockBarrier_spec h
  intro vs x hx
  cases hx
  show NCB2 (if k % 2 = 0 then s :: q.todo else q.todo)
  split
  · exact hN
  · exact tl

theorem resolveRendezvous_colc2 {q : Cursor} {s : Statement} {a : Agent} {release : Bool}
    {m : Name} {n : Next (Except String Cursor)} (hN : NCB2 (s :: q.todo)) (tl : NCB2 q.todo)
    (h : q.resolveRendezvous s a release m = .ok n) : Cursor.Conts (fun q' => NCB2 q'.todo) n := by
  obtain ⟨x, -, -, ⟨e, -, rfl⟩ | ⟨-, rfl⟩⟩ := Cursor.resolveRendezvous_spec h
  · intro vs y hy
    cases hy
    exact hN
  · intro vs y hy
    cases hy
    show NCB2 (if x.phase % 2 = 0 then s :: q.todo else q.todo)
    split
    · exact hN
    · exact tl

theorem guardCut_colc2 {q : Cursor} {s : Statement} {a : Agent} {p : Addr}
    {reading : Frontend.SignalRegion.Reading} {mode : Dist.Mode}
    {n : Next (Except String Cursor)} (hN : NCB2 (s :: q.todo)) (h : q.guardCut s a p reading mode = .ok n) :
    Cursor.Conts (fun q' => NCB2 q'.todo) n := by
  obtain ⟨-, c, yes, no, hform, rfl⟩ := Cursor.guardCut_eq h
  obtain ⟨kg, he, hk, -⟩ := Cursor.signalGuard_shape a p mode (q.guardValue p reading c)
    (fun b => .ok {q with todo := (if b then yes else no) ++ q.todo})
  rw [he]
  intro vs x hx
  obtain ⟨b, hb⟩ := hk vs x hx
  cases hb
  obtain ⟨h1, tl⟩ := nc2_cons.1 hN
  refine nc2_append.2 ⟨?_, tl⟩
  rcases hform with ⟨y, n', rfl, rfl, rfl⟩ | ⟨body, rfl, rfl, rfl⟩
  · obtain ⟨hy, hn⟩ := nc2_branch h1
    cases b
    · simpa using hn
    · simpa using hy
  · have hb : NCB2 body := by
      have h2 := h1
      simp only [Macro.anyNested, Bool.or_eq_false_iff] at h2
      exact h2.2
    cases b
    · simpa using nc2_nil
    · simpa using nc2_append.2 ⟨hb, nc2_cons.2 ⟨h1, nc2_nil⟩⟩

theorem resolveCut_colc2 {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {n : Next (Except String Cursor)}
    (hN : NCB2 (s :: q.todo)) (h : q.resolveCut s a layout = .ok n) :
    Cursor.Conts (fun q' => NCB2 q'.todo) n := by
  have tl := nc2_tail hN
  have hs := (nc2_head (nc2_cons.1 hN).1).1
  have hq := (nc2_head (nc2_cons.1 hN).1).2.1
  unfold Cursor.resolveCut at h
  split at h
  all_goals first
    | (simp [Statement.namesCut] at hs; done)
    | with_reducible exact (Cursor.resolveGuard_guardCut h).elim fun _ ⟨_, _, hg⟩ => guardCut_colc2 hN hg
    | with_reducible exact resolveSt_colc2 tl h
    | exact resolveLd_colc2 (by simpa [k23ColQ] using hq) tl h
    | with_reducible exact resolveWait_colc2 tl h
    | with_reducible exact resolveBlockBarrier_colc2 hN tl h
    | with_reducible exact resolveRendezvous_colc2 hN tl h
    | cases h

theorem cutAfter_colc2 {ctx : Worker} {p : Cursor} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {f : Expr.Frame} {n : Next (Except String Cursor)}
    (hN : NCB2 p.todo) (h : p.cutAfter ctx layout f = .ok n) :
    Cursor.Conts (fun q' => NCB2 q'.todo) n := by
  unfold Cursor.cutAfter at h
  split at h
  · cases h
    trivial
  · rename_i s ss _ hr
    refine resolveCut_colc2 ?_ h
    rw [Cursor.todo_split] at hN
    have h2 := (nc2_append.1 hN).2
    rw [hr] at h2
    exact h2
  · cases h
  · obtain ⟨ops, -, hk⟩ := Expr.bind_ok h
    cases hk
    exact conts_mono' (fun x hx => by rw [hx.1]; exact nc2_nil) (Cursor.emitActions_todo _ ops)


def WalkColc2 (W : Walk) : Prop := ∀ f g r, W.run f = .ok (g, r) → NCB2 r

theorem dynK_colc2 {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit} {i : Name} {B : List Statement}
    {Wb : Walk} {after : List Statement} {K : Walk} (hK : WalkColc2 K)
    (hB : WalkColc2 Wb) (hBc : NCB2 B) (hA : NCB2 after) :
    ∀ vs, WalkColc2 (Unroll.dynK ctx signals chk i B Wb after K vs)
  | [] => hK
  | v :: vs => by
    intro f g r h
    obtain ⟨⟨g0, r0⟩, hgr, hk⟩ := Expr.bind_ok h
    have h0 := hB _ _ _ hgr
    cases r0 with
    | nil => exact dynK_colc2 hK hB hBc hA vs _ _ _ hk
    | cons t S =>
      simp only [Unroll.iterCont] at hk
      split at hk
      · obtain ⟨B', hB', hl⟩ := Expr.bind_ok hk
        obtain ⟨-, -, hr⟩ := Walk.map_ok hl
        cases hr
        obtain ⟨Rb, -, rfl, hR, -⟩ := Unroll.scopeStop_spec hB'
        refine nc2_cons.2 ⟨?_, nc2_append.2 ⟨nc2_units hBc vs, hA⟩⟩
        rw [nc2_unit]
        exact nc2_append.2 ⟨nc2_replayable hR, h0⟩
      · cases hk

theorem walk_colc2 {ctx : Worker} {lib : Ops.Library} (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (hN : NCB2 p.todo) : WalkColc2 (Unroll.walk ctx layout p lib) := by
  have leafR : ∀ chk (r : List Statement), NCB2 r → WalkColc2 (Walk.leaf chk r) := fun chk r hr f g r' h => by
    obtain ⟨-, -, he⟩ := Walk.map_ok h
    cases he
    exact hr
  have nilR : ∀ chk, WalkColc2 (Walk.leaf chk []) := fun chk => leafR chk [] nc2_nil
  unfold Unroll.walk
  split
  · intro f g r h
    obtain ⟨f0, -, h1⟩ := Expr.bind_ok h
    refine Unroll.walkL_rec ctx p.signals (Unroll.check ctx layout p) lib
      (fun W l => NCB2 l → WalkColc2 W)
      (fun s after _ hN' => leafR _ _ hN')
      (fun e _ _ f0 _ _ h => by cases h)
      (fun s _ K hK hN' f0 g r h => by
        obtain ⟨f1, -, h1⟩ := Expr.bind_ok h
        exact hK (nc2_tail hN') f1 g r h1)
      (fun c yes no after K k hb hv hP hN' f0 g r h => ?_)
      (fun s after K l i B hd hK hB hN' f0 g r h => ?_)
      (fun _ => nilR _)
      p.todo [] _ (fun _ => nilR _) (by simpa using hN) f0 g r h1
    · obtain ⟨v, -, hk⟩ := Expr.bind_ok h
      by_cases hv' : ∃ b : Bool, v = .boolean b
      · obtain ⟨b, rfl⟩ := hv'
        rw [hb] at hk
        obtain ⟨h1, h2⟩ := nc2_cons.1 hN'
        obtain ⟨hy, hn⟩ := nc2_branch h1
        refine hP b (nc2_append.2 ⟨?_, h2⟩) f0 g r hk
        cases b
        · simpa using hn
        · simpa using hy
      · rw [hv v fun b h => hv' ⟨b, h⟩] at hk
        cases hk
    · obtain ⟨vs, -, hk⟩ := Expr.bind_ok h
      obtain ⟨h1, h2⟩ := nc2_cons.1 hN'
      have hBc := nc2_dynamic hd h1
      exact dynK_colc2 (hK h2) (hB hBc) hBc h2 vs f0 g r hk
  · intro f g r h
    have h' : (fun x => (x, p.rest)) <$> (p.checkedEffect ctx layout lib).run f = .ok (g, r) := h
    cases hc : (p.checkedEffect ctx layout lib).run f with
    | error e => rw [hc] at h'; cases h'
    | ok g0 =>
    rw [hc] at h'
    cases h'
    rw [Cursor.todo_split] at hN
    exact (nc2_append.1 hN).2

open private mapNext from VeriTile.TileLang.Scale.CursorLoop in
theorem cutIn_colc2 {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f : Expr.Frame} {n : Next (Except String Cursor)}
    (hN : NCB2 p.todo) (h : Unroll.cutIn ctx layout p f = .ok n) :
    Cursor.Conts (fun q' => NCB2 q'.todo) n := by
  induction hsz : sizeOf p.todo using Nat.strong_induction_on generalizing p f n with
  | _ kk ih =>
  unfold Unroll.cutIn at h
  split at h
  · rename_i s ss _ hp
    split at h
    · rename_i i v Rb t S hu
      obtain ⟨rfl, hR, -⟩ := Unroll.unitHead_spec hu
      rw [hp] at hN
      obtain ⟨h1, hss⟩ := nc2_cons.1 hN
      rw [nc2_unit] at h1
      have hs : NCB2 (t :: S) := (nc2_append.1 h1).2
      split at h
      · cases h
      · split at h
        · rename_i g _
          obtain ⟨n0, h0, rfl⟩ := Walk.map_ok h
          have hc : Cursor.Conts (fun q' => NCB2 q'.todo) n0 := by
            split at h0
            · exact ih _ (by show sizeOf (t :: S) < kk; rw [← hsz, hp]; exact cutIn_nested_lt) hs h0 rfl
            · exact resolveCut_colc2 (q := Cursor.start g S p.signals) hs h0
          cases n0 with
          | finish => trivial
          | emitGroup e es k =>
            intro vs x hx
            obtain ⟨c, hc', hx⟩ := Expr.bind_ok hx
            have hct := hc vs c hc'
            unfold Unroll.exitAt at hx
            split at hx
            · cases hx
              exact nc2_cons.2 ⟨by rw [nc2_unit]; exact nc2_append.2 ⟨nc2_replayable hR, hct⟩, hss⟩
            · cases hx
        · cases h
    · exact cutAfter_colc2 hN h
  · exact cutAfter_colc2 hN h


theorem k23StartTodo_colc2 (N E C A T r tx : Nat) :
    NCB2 (k23StartTodo N E C A T r tx) := by
  have e : Macro.anyNestedList k23CQ2 (k23StartTodo N E C A T r tx) =
      Macro.anyNestedList k23CQ2 (k23StartTodo 0 0 0 0 0 0 0) := rfl
  unfold NCB2
  rw [e]
  decide +kernel

theorem genK23_start_colc2 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx tx : Nat} (hN : N < int32Limit) (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128)
    {p : Cursor} (h : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p)) :
    NCB2 p.todo := by
  obtain ⟨fr, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx h
  exact k23StartTodo_colc2 N E C A T r tx

theorem genK23_next_colc2 (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {p : Cursor}
    (σ : DistState) (hi : NCB2 p.todo) :
    Cursor.Conts (fun q => NCB2 q.todo) ((Unroll.program (genArgs N E C T r bx tx).worker
      (genArgs N E C T r bx tx).signalRegion (genLib plan N E C T r bx tx)).next (.ok p) σ) := by
  show Cursor.Conts _ (((Unroll.walk _ _ p _).run (p.frame σ) >>= fun fr =>
      Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
  cases hr : (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) with
  | error e => trivial
  | ok fr =>
    show Cursor.Conts _ ((Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
    cases hc : Unroll.cutIn (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (Nested.resume p fr.2) fr.1 with
    | error e => trivial
    | ok n =>
      have hn := cutIn_colc2 (walk_colc2 _ p hi (p.frame σ) fr.1 fr.2 hr) hc
      cases n with
      | finish => trivial
      | emitGroup h t k => exact hn

def K23CurColc2 : VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | .ready pc => ∀ p, pc = .ok p → NCB2 p.todo
  | .waiting _ _ k => ∀ vs p, k vs = .ok p → NCB2 p.todo

theorem genK23_reach_colc2 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (h : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) c) : K23CurColc2 c := by
  induction h with
  | start h => intro p hp; subst hp; exact genK23_start_colc2 plan env σ₀ hN hr hbx htx h
  | @next pc σ c hpc hc ih =>
    rw [genK23_program plan env σ₀ hr hbx htx] at hc
    cases pc with
    | error e =>
      change Next.cursor (Next.finish : Next (Except String Cursor)) = some c at hc
      cases hc
    | ok p =>
      have hg := genK23_next_colc2 plan N E C T r bx tx σ (ih p rfl)
      revert hc hg
      generalize (Unroll.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (genLib plan N E C T r bx tx)).next (.ok p) σ = n
      intro hc hg
      cases n with
      | finish => cases hc
      | emitGroup h t k =>
        cases hc
        exact hg
  | fire _ _ ih => exact fun p hp => ih _ _ hp

/-- Round 28. Under `NCB2`, a tile-operator call of the code with a column buffer operand is the
`DD:91` copy. -/
theorem nc2_call {l : List Statement} (h : NCB2 l) {c : Name} {args : List Argument}
    (hs : Statement.invoke c args ∈ Statement.subsL l) : k23CallQ (.invoke c args) = Bool.false := by
  have := anyNestedList_subsL l h _ hs
  simp only [k23CQ2, Bool.or_eq_false_iff] at this
  exact this.2

/-! ### (2) The call contracts: `T.copy` writes only its destination

`threadLib_call_writes`: every contract of the per-thread library writes only cells in the
regions its operands name (`threadLibraryAt_builderStores` with that region set, #2804 P17), and a
`T.copy` contract writes only cells of its `dst` operand (the proof of
`threadCopyBuilder_stores`, which reads only `dst`). `T.clear` has the one operand `buffer`. With
`NCB2` and `ColOK`, no call of reachable code writes a column cell (`genK23_ready_colOnly`). -/

/-- CANDIDATE (round 28). **A `T.copy` contract writes only cells of its `dst` operand**. -/
theorem threadCopy_writes_dst {plan : Ops.FillPlan} {mode : TileLang.Mode} {R : VeriTile.Triton.RoundingModel}
    {a : Agent} {names : List (Name × Expr.Scalar)} {c : TileOpCall} {k : Ops.Contract}
    (h : Ops.threadCopyBuilder plan mode R a names c = .ok k) (σ : DistState) {p : Addr}
    (hp : p ∈ k.writes σ) :
    ∃ d, FromOperand names (c.operand? `dst) d ∧ p.space = d.base.space ∧ p.region = d.base.region := by
  simp only [Ops.threadCopyBuilder] at h
  obtain ⟨src, hsrc, h⟩ := Expr.bind_ok h
  obtain ⟨dst, hdst, h⟩ := Expr.bind_ok h
  split at h
  · obtain ⟨_, -, h⟩ := Expr.bind_ok h
    cases h
    obtain ⟨j, -, rfl⟩ := List.mem_map.1 hp
    exact ⟨dst, copySide_from hdst, rfl, rfl⟩
  · split at h
    · cases h
    · split at h
      · cases h
      · simp only [Ops.copyBuilder] at h
        by_cases hpe : ((c.operand? `src_pe).isSome || (c.operand? `dst_pe).isSome) = Bool.true
        · rw [if_pos hpe] at h
          cases h
        rw [if_neg hpe] at h
        simp only [pure_bind] at h
        obtain ⟨src', hsrc', h⟩ := Expr.bind_ok h
        obtain ⟨dst', hdst', h⟩ := Expr.bind_ok h
        split at h
        · cases h
        cases h
        obtain ⟨j, -, rfl⟩ := List.mem_map.1 hp
        exact ⟨dst', copySide_from hdst', rfl, rfl⟩

/-- CANDIDATE (round 28). **The call contracts of the per-thread library**: every write of a
contract is a cell in the region of a buffer that an operand of the call names, and a `T.copy`
contract writes only cells of its `dst` operand. -/
theorem threadLib_call_writes {ctx : Worker} {mode : TileLang.Mode} {support : Ops.GemmSupport}
    {R : VeriTile.Triton.RoundingModel} {plan : Ops.FillPlan} {f : Expr.Frame} {s : Statement}
    {k : Ops.Contract}
    (h : contractFor ctx.toContext f s ctx.agent (Ops.threadLibraryAt mode support R plan) = .ok k)
    (σ : DistState) {p : Addr} (hp : p ∈ k.writes σ) :
    ∃ m call, s.tileOpAt m = .ok call ∧
      (call.contract = `T.copy → ∃ d, FromOperand f.names (call.operand? `dst) d ∧
        p.space = d.base.space ∧ p.region = d.base.region) ∧
      ∃ key v n r, (key, some v) ∈ call.operands ∧ v.headName? = some n ∧
        (n, Expr.Scalar.region r) ∈ f.names ∧ p.space = r.base.space ∧ p.region = r.base.region := by
  simp only [contractFor] at h
  obtain ⟨call, hc, h⟩ := Expr.bind_ok h
  split at h
  · rename_i B hB
    refine ⟨_, call, hc, fun hcon => ?_, ?_⟩
    · rw [hcon] at hB
      simp only [Ops.threadLibraryAt, Option.some.injEq] at hB
      subst hB
      exact threadCopy_writes_dst h σ hp
    · let Q : Addr → Prop := fun p => ∃ key v n r, (key, some v) ∈ call.operands ∧ v.headName? = some n ∧
        (n, Expr.Scalar.region r) ∈ f.names ∧ p.space = r.base.space ∧ p.region = r.base.region
      have hQ : BaseClosed Q := by
        rintro p q hs hr ⟨key, v, n, r, h1, h2, h3, h4, h5⟩
        exact ⟨key, v, n, r, h1, h2, h3, hs.trans h4, hr.trans h5⟩
      exact threadLibraryAt_builderStores (a := ctx.agent) hQ mode support R plan _ B hB f.names call k
        (fun key v hm n hn r hr => ⟨key, v, n, r, hm, hn, hr, rfl, rfl⟩) h σ p hp
  · cases h

/-- Round 28. The `DD:91` copy binds `T.copy` with `dst := rank_prefix_matrix`, in both modes. -/
theorem copy91_call {m : TileLang.Mode} {call : TileOpCall}
    (h : (Statement.invoke `T.copy [.pos (.ident `per_rank_buffer), .pos (.ident `rank_prefix_matrix)]).tileOpAt m
      = .ok call) :
    call.contract = `T.copy ∧ call.operand? `dst = some (.ident `rank_prefix_matrix) := by
  have key : ∀ m, ((Statement.invoke `T.copy [.pos (.ident `per_rank_buffer),
      .pos (.ident `rank_prefix_matrix)]).tileOpAt m).toOption.map (fun c => (c.contract, c.operand? `dst)) =
      some (`T.copy, some (.ident `rank_prefix_matrix)) := by
    intro m; cases m <;> rfl
  have e := key m
  rw [h] at e
  simpa [Except.toOption] using e

/-- Round 28. A call that binds has a tile signature in one of the two modes. -/
theorem tileOpAt_sig {m : TileLang.Mode} {c : Name} {args : List Argument} {call : TileOpCall}
    (h : (Statement.invoke c args).tileOpAt m = .ok call) :
    ((tileSignatureAt .tileScale c).isSome || (tileSignature? c).isSome) = Bool.true := by
  cases m with
  | tileLang =>
    rw [Statement.tileOpAt_tileLang] at h
    cases hs : tileSignature? c with
    | none => simp [Statement.tileOp, hs] at h
    | some _ => simp
  | tileScale =>
    cases hs : tileSignatureAt .tileScale c with
    | none =>
      simp only [Statement.tileOpAt, hs, show (TileLang.Mode.tileScale == TileLang.Mode.tileLang) = Bool.false from rfl,
        Bool.false_eq_true, if_false] at h
      cases h
    | some _ => simp

/-- CANDIDATE (round 28). **(3) Only `DD:75` writes a column cell in a segment**: at every
reachable ready cursor but the start, of every thread of every CTA, a segment write into a global
cell of a column region is a cell of `per_rank_buffer[i, tx]` at a frame pinning `k23P` (`tx` the
thread index, `per_rank_buffer` rank `r`'s buffer). Indexed stores into other names hit no column
region (`ColOK`), and no call does: a call with a column operand is the `DD:91` copy (`NCB2`),
whose contract writes only `rank_prefix_matrix` (`threadLib_call_writes`, `copy91_call`). -/
theorem genK23_ready_colOnly (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {p : Cursor}
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) (.ready (.ok p)))
    (hns : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) ≠ some (.ok p)) (σ : DistState) :
    ∀ q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment (.ok p)).writes σ,
      ∀ g, q.space = .global g → q.region ∈ k23ColRegions →
      ∃ f, PinCol (k23P N E r tx) f ∧
        q ∈ Expr.indexCell f `per_rank_buffer [.atIndex (.ident `i), .atIndex (.ident `tx)] := by
  intro q hq g hg hcr
  have hnc : ¬ NotCol q := by
    rintro (h | h)
    · exact h g hg
    · exact h hcr
  rcases genK23_ready_cellsC plan env σ₀ hN hr hbx htx hreach hns σ q hq with
    h1 | ⟨n, cs, hs, f, hf, hc⟩ | ⟨c, args, hin, f, k, hf, hk, σ', hw⟩
  · exact absurd hg (h1 g)
  · cases hn : isCol n
    · exact absurd (indexCell_store notCol_baseClosed (colOK_storeHome hf.2 (L := [n]) (by simp [hn]))
        (by simp) hc) hnc
    · obtain ⟨rfl, rfl⟩ := genK23_ready_colStore plan env σ₀ hN hr hbx htx hreach hs hn
      exact ⟨f, hf, hc⟩
  · exfalso
    obtain ⟨m, call, hcall, hcopy, key, v, n, r', hm, hn, hr', h1, h2⟩ := threadLib_call_writes hk σ' hw
    cases hcn : isCol n
    · exact hnc (notCol_baseClosed _ _ h1 h2 (hf.2 n r' hr' hcn))
    · have hq2 := nc2_call (genK23_reach_colc2 plan env σ₀ hN hr hbx htx hreach p rfl) hin
      obtain ⟨c', args', he, hv⟩ := tileOpAt_operand hcall hm
      cases he
      have hany : (argHeadNames args).any isCol = Bool.true :=
        List.any_eq_true.2 ⟨n, mem_argHeadNames hv hn, hcn⟩
      unfold k23CallQ at hq2
      split at hq2
      · rename_i heq
        injection heq with e1 e2
        subst e1 e2
        obtain ⟨hct, hdst⟩ := copy91_call hcall
        obtain ⟨d, ⟨w, n', r₀, hw', hn', hm', e1, e2⟩, d1, d2⟩ := hcopy hct
        rw [hdst] at hw'
        cases hw'
        simp only [Value.headName?, Option.some.injEq] at hn'
        subst hn'
        exact hnc (notCol_baseClosed _ _ (d1.trans e1) (d2.trans e2)
          (hf.2 _ r₀ hm' (by simp [isCol])))
      · rename_i heq
        injection heq with e1 e2
        subst e1 e2
        rw [tileOpAt_sig hcall, hany] at hq2
        cases hq2
      · rename_i hx
        exact hx c args rfl

/-- CANDIDATE (round 28). **The column cells a segment writes, by owner**: at every reachable
ready cursor but the start, of thread `tx'` of CTA `bx` on rank `r'`, a segment write into a
column cell of `(r, tx)` (`K23Col`) is a `per_rank_buffer` cell of `r`'s own rank (`r' = r`,
`tx < N`, a cell `prbAddr N r tx j`), written by `DD:75` at a frame pinning `k23P N E r' tx'`.
No segment writes a `per_expert_buffer` column cell. -/
theorem genK23_ready_colOwner (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r' bx tx' : Nat} (hr : r' < N) (hbx : bx < N + 1)
    (htx : tx' < 128) {p : Cursor}
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r' bx tx') (.ready (.ok p)))
    (hns : (genK23Launch plan env σ₀ N E C A T).start (genAgent r' bx tx') ≠ some (.ok p)) (σ : DistState)
    {q : Addr} (hq : q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r' bx tx')).segment (.ok p)).writes σ)
    {r tx : Nat} (hc : K23Col N E r tx q) :
    r' = r ∧ tx < N ∧ (∃ j < N, q = prbAddr N r tx j) ∧ ∃ f, PinCol (k23P N E r' tx') f ∧
      q ∈ Expr.indexCell f `per_rank_buffer [.atIndex (.ident `i), .atIndex (.ident `tx)] := by
  have hg : q.space = .global r := by
    rcases hc with ⟨-, j, -, rfl⟩ | ⟨-, j, -, rfl⟩ <;> rfl
  obtain ⟨f, hf, hcell⟩ := genK23_ready_colOnly plan env σ₀ hN hr hbx htx hreach hns σ q hq r hg (k23Col_region hc)
  obtain ⟨e1, e2⟩ := indexCell_pinned hf.1 (n := `per_rank_buffer) (r := view r' "per_rank_buffer" [N, N])
    (by simp [k23P, k23Pb]) hcell
  rcases hc with ⟨hlt, j, hj, rfl⟩ | ⟨-, j, -, rfl⟩
  · simp only [prbAddr, view, Space.global.injEq] at e1
    exact ⟨e1.symm, hlt, ⟨j, hj, rfl⟩, f, hf, hcell⟩
  · simp [pebAddr, view] at e2

end VeriTile.Bench.DeepEP.GeneratedK23
