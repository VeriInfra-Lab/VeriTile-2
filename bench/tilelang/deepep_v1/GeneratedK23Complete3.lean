import bench.tilelang.deepep_v1.GeneratedK23Complete2

/-! # #2597 K23, round 91 F: CTA 0 from `DD:65` through the `DD:70` return, at every size

UNSIGNED, CANDIDATE, NO CLAIM. It states no ledger result, changes no signed statement and no
frozen definition, and changes no earlier statement: every declaration here is new.

Round 90 F ran every CTA `bx ≥ 1` to completion and took every CTA 0 thread through its `DD:61`
return (`genK23G_to61`). This round continues CTA 0, at every `N`, `E`, `C` and memory.

- **From a walk to a run** (`genK23H_walk_run`). `Fire` depends on the payload of an emission, and
  `UWalk` records only the trace entry, so the walk here, `EWalk`, records the whole emission. It
  forgets to a `UWalk` (`EWalk.toUWalk`). In every run, a thread with an `EWalk` from its program
  state fires the whole walk, given a trace-and-memory property, indexed by the emissions left,
  that its segments keep and each emission's firing carries forward.
- **C1, `DD:65`–`70`** (`genK23H_c1_lt`, `genK23H_c1_ge`, `genK23H_c1_phase`). A thread `tx < N`
  fires the `DD:66` store, the `E / N` `DD:68` stores, the word release into word `r` of rank
  `tx`, and the arrival; a thread `tx ≥ N` fires the arrival alone. The stored values are the
  `num_tokens_*` values of `σ` (`K23Range`), the stores are accessible by `K23SymmUsed`, and the
  release fires because the word is a `nat` cell (`K23WordInitCounting`) that it bumps by one.
- **C2, the `DD:70` return** (`genK23H_c2_one`, `genK23H_c2_phase`, `genK23H_to70`). The counter
  then counts `2 · 128 N` (`K23Roster`), so every return fires.
- **C3, patched `73`–`74`** (`genK23H_load73`, `genK23H_c3A_phase`, `genK23H_c3B_phase`,
  `genK23H_to74`). A thread `tx < N` loads its word, which is `nat (n + 1)` with `n + 1 < 2^32`
  (`K23WordInitBound`), so `MemCut.loadValue` succeeds; every thread then passes the `74`
  `T.sync_threads()`.

Not covered: C4 (`DD:73`–`87`, which needs a value invariant on the column cells), C5, `Complete`,
and race freedom.
-/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap

/-! ## A walk of one agent's own emissions, and the run it gives -/

/-- Round 91 F. **`UWalk` with the emissions**: as `UWalk`, but each step names the whole
emission (actor, event and payload), the walk ends at a program state satisfying `Fin`, and it has
no `stop`. `Fire` depends on the payload, so a run can be built from this walk and not from the
trace entries alone. It forgets to a `UWalk` (`EWalk.toUWalk`). -/
inductive EWalk {P : Type} (l : Launch P) (a : Agent) (G : DistState → Prop) (Fin : P → Prop) :
    P → List Emission → Prop
  | nil {pc : P} (hf : Fin pc) : EWalk l a G Fin pc []
  | cons {pc : P} {x : Emission} {xs : List Emission} (hact : x.actor = a) (hni : ∀ t, x.event ≠ .initiate t)
      (h : ∀ σ, G σ → ∃ k, (l.program a).next pc σ = .emitGroup x [] k)
      (tail : ∀ σ k vs, G σ → (l.program a).next pc σ = .emitGroup x [] k → EWalk l a G Fin (k vs) xs) :
      EWalk l a G Fin pc (x :: xs)

/-- Round 91 F. An emission walk is a `UWalk` of its trace entries. -/
theorem EWalk.toUWalk {P : Type} {l : Launch P} {a : Agent} {G : DistState → Prop} {Fin : P → Prop}
    {pc : P} {xs : List Emission} (w : EWalk l a G Fin pc xs) :
    UWalk l a G pc (xs.map fun x => (x.actor, x.event)) := by
  induction w with
  | nil => exact .nil _
  | @cons pc x xs hact hni h tail ih =>
    refine .cons hni (fun σ hσ => ?_) (fun σ e k vs hσ hn => ?_)
    · obtain ⟨k, hk⟩ := h σ hσ
      exact ⟨x, k, hk, hact, rfl⟩
    · obtain ⟨k', hk⟩ := h σ hσ
      have he := hn.symm.trans hk
      cases he
      exact ih σ k vs hσ hn

/-- Round 91 F. Two emission walks compose. -/
theorem EWalk.append {P : Type} {l : Launch P} {a : Agent} {G : DistState → Prop} {F₁ F₂ : P → Prop}
    {pc : P} {xs ys : List Emission} (w : EWalk l a G F₁ pc xs) (hk : ∀ pc', F₁ pc' → EWalk l a G F₂ pc' ys) :
    EWalk l a G F₂ pc (xs ++ ys) := by
  induction w with
  | nil hf => exact hk _ hf
  | cons hact hni h _ ih => exact .cons hact hni h (fun σ k vs hσ hn => ih σ k vs hσ hn)

/-- CANDIDATE (round 91 F). **An emission walk gives a run, at every size.** In every run of the
generated launch from `σ`, let a thread be ready at `pc` with an emission walk `xs` from `pc` under
a memory premise `G` that holds at every memory of every run. Let `I rest tr m` be a property of
the trace and memory, indexed by the emissions still to fire, that the thread's segment steps keep
(they change only the cells the segment writes), that holds now for `xs`, and such that from every
machine satisfying it for `x :: rest` the next emission `x` is accessible and fires into a state
satisfying it for `rest`. Then the run continues: the thread fires the whole walk, its entries are
appended to the trace, the thread is ready at a program state satisfying `Fin`, no other thread's
state changed, and the property holds for `[]`. -/
theorem genK23H_walk_run (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σ : DistState} {G : DistState → Prop}
    {Fin : Except String Cursor → Prop} {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128)
    (hG : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      G c.mem)
    {I : List Emission → Trace → DistState → Prop}
    (hIseg : ∀ rest pc tr m m', PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) (.ready pc) →
      I rest tr m →
      (∀ q, q ∉ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment pc).writes m →
        m'.cell q = m.cell q) → I rest tr m')
    {pc : Except String Cursor} {xs : List Emission}
    (w : EWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) G Fin pc xs)
    (hIfire : ∀ x rest, (x :: rest) <:+ xs →
      x.event.AccessibleBy (genK23Launch plan env σ₀ N E C A T).symm x.actor ∧
      ∀ s : Machine, I (x :: rest) s.trace s.mem →
        ∃ mem pend v, Fire (genK23Launch plan env σ₀ N E C A T) s x mem pend v ∧
          I rest (s.trace ++ [(x.actor, x.event)]) mem)
    {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c)
    (hpc : c.pc (genAgent r bx tx) = some (.ready pc)) (hI : I xs c.trace c.mem) :
    ∃ sched' c', Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched' c' ∧
      c'.trace = c.trace ++ xs.map (fun x => (x.actor, x.event)) ∧
      (∃ pc', c'.pc (genAgent r bx tx) = some (.ready pc') ∧ Fin pc') ∧
      (∀ b, b ≠ genAgent r bx tx → c'.pc b = c.pc b) ∧ I [] c'.trace c'.mem := by
  induction w generalizing sched c with
  | nil hf => exact ⟨sched, c, run, by simp, ⟨_, hpc, hf⟩, fun _ _ => rfl, hI⟩
  | @cons pc x xs hact hni h tail ih =>
    obtain ⟨k, hk⟩ := h c.mem (hG _ _ run)
    cases pc with
    | error e =>
      have he : ((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).next (.error e) c.mem = .finish := by
        rw [genK23_program plan env σ₀ hr hbx htx]; rfl
      rw [he] at hk; cases hk
    | ok p =>
      obtain ⟨c₁, st1, hp1, ht1, -, ho1⟩ := genK23_segment_step plan env σ₀ hN run hr hbx htx hpc hk
      have hI1 : I (x :: xs) c₁.trace c₁.mem := by
        rw [ht1]
        exact hIseg _ _ _ _ _ ((run_reach run).1 _ _ hpc) hI
          (fun q hq => k23G_seg_frame plan env σ₀ run st1 hpc hq)
      have run1 := Run.k23_snoc run st1
      obtain ⟨hacc, hf⟩ := hIfire x xs (List.suffix_refl _)
      obtain ⟨mem, pend, v, hfire, hI2⟩ := hf c₁.toMachine hI1
      obtain ⟨c₂, st2, ht2, hm2, -, hp2, ho2⟩ := genK23_fire1_step plan env σ₀ hN run1 hp1
        (by rw [hact]; simp [genAgent, Agent.within]) hacc hfire
      have run2 := Run.k23_snoc run1 st2
      have hI2' : I xs c₂.trace c₂.mem := by rw [ht2, hm2]; exact hI2
      obtain ⟨sched', c', run', ht', hp', ho', hI'⟩ := ih c.mem k [v] (hG _ _ run) hk
        (fun y rest hy => hIfire y rest (hy.trans (List.suffix_cons _ _))) run2 hp2 hI2'
      refine ⟨sched', c', run', by rw [ht', ht2, ht1]; simp, hp', fun b hb => ?_, hI'⟩
      rw [ho' b hb, ho2 b hb, ho1 b hb]

#axiomsClean EWalk.toUWalk
#axiomsClean EWalk.append
#axiomsClean genK23H_walk_run

/-! ## The emissions of a CTA 0 thread from `DD:65` through the `DD:70` return -/

/-- Round 91 F. The memory premise of the CTA 0 walks: every global `num_tokens_*` cell holds its
value in `σ`. It holds at every memory of every run from `σ` (`genK23H_ntAt`). -/
def K23NTAt (σ m : DistState) : Prop := ∀ q, ¬ NotNT q → m.cell q = σ.cell q

theorem genK23H_ntAt (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σ : DistState} {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c) :
    K23NTAt σ c.mem :=
  fun _ hq => genK23_nt_frameS plan env σ₀ hN run hq

/-- Round 91 F. The `DD:66` store of CTA 0 thread `(r, tx)`, `tx < N`, of the value `z`. -/
def k23H66 (N r tx : Nat) (z : Int) : Emission :=
  ⟨genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ .plain,
    .store (.of .int (Int32.ofInt z).toInt)⟩

/-- Round 91 F. The `DD:68` store of iteration `v`, of the value `zf v`. -/
def k23H68 (N E r tx : Nat) (zf : Nat → Int) (v : Nat) : Emission :=
  ⟨genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_expert_buffer"⟩, r * (E / N) + v⟩ .plain,
    .store (.of .int (Int32.ofInt (zf v)).toInt)⟩

/-- Round 91 F. The `DD:70` word release of thread `(r, tx)`, `tx < N`, into word `r` of rank `tx`. -/
def k23HRel (N r tx : Nat) : Emission :=
  ⟨genAgent r 0 tx, BlocksCut.wordRelease (view r "barrier_signal" [N]).base 1 r tx, .noValue⟩

/-- Round 91 F. The `DD:70` arrival. -/
def k23HA70 (N r tx : Nat) : Emission := ⟨genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2, .noValue⟩

/-- Round 91 F. The `DD:66` and `DD:68` stores of thread `(r, tx)`. -/
def k23HSt (N E r tx : Nat) (z : Int) (zf : Nat → Int) : List Emission :=
  k23H66 N r tx z :: (List.range (E / N)).map (k23H68 N E r tx zf)

/-- Round 91 F. A global `barrier_signal` word of rank `d`. -/
def k23HW (d t : Nat) : Addr := ⟨.global d, ⟨"barrier_signal"⟩, t⟩

theorem k23HRel_word (N r tx : Nat) : BlocksCut.wordOn (view r "barrier_signal" [N]).base 1 r tx = k23HW tx r := by
  simp [BlocksCut.wordOn, view, k23HW]

theorem k23HW_QB (d t : Nat) : ¬ QB (k23HW d t) := by
  rintro (h | h)
  · exact h d rfl
  · exact h rfl

/-- Round 91 F. `DD:67`–`68`: the walk of the remaining iterations `vs`, at every `N`. -/
theorem genK23H_iters (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hE : E < 2^31)
    {σI : DistState} (zf : Nat → Int)
    (hzf : ∀ v < E / N, (σI.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N) + v⟩).readAs .int = some (zf v) ∧
      -2^31 < (Int32.ofInt (zf v)).toInt)
    (σ σ' σ'' : DistState) (z66 : Int) {R : List Statement} {Fin : Except String Cursor → Prop} {tl : List Emission}
    (hk : ∀ vl wl σl, vl < E / N → -2^31 < wl → wl < 2^31 →
      EWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23NTAt σI) Fin
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σl) vl [rb68 wl] [] R)) tl) :
    ∀ (vs : List Nat) (v : Nat) (w : Int) (σa : DistState), v < E / N → -2^31 < w → w < 2^31 →
      (∀ v' ∈ vs, v' < E / N) →
      EWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23NTAt σI) Fin
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σa) v [rb68 w] vs R))
        (vs.map (k23H68 N E r tx zf) ++ tl)
  | [], v, w, σa, hv, hw0, hw1, _ => hk v w σa hv hw0 hw1
  | v' :: vs, v, w, σa, hv, hw0, hw1, hvs => by
    have hv' : v' < E / N := hvs v' List.mem_cons_self
    have hz : ∀ m, K23NTAt σI m →
        (m.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N) + v'⟩).readAs .int = some (zf v') :=
      fun m hm => by rw [hm _ (not_notNT_expert _ _)]; exact (hzf v' hv').1
    refine .cons rfl (fun _ h => by simp [k23H68] at h) (fun m hm => ⟨_, genK23_dd68_next_cell plan env σ₀ hr htx hlt hE
      σ σ' σ'' σa m hv hv' hw0 hw1 (hz m hm) (hzf v' hv').2⟩) (fun m k _ hm hn => ?_)
    cases hn.symm.trans (genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa m (R := R) (vs := vs)
      hv hv' hw0 hw1 (hz m hm) (hzf v' hv').2)
    exact genK23H_iters plan env σ₀ hr htx hlt hE zf hzf σ σ' σ'' z66 hk vs v' _ m hv' (hzf v' hv').2
      (Int32.toInt_lt _) (fun x hx => hvs x (List.mem_cons_of_mem _ hx))

/-- Round 91 F. `DD:66`–`68`, `tx < N`: from the `DD:65` cursor, the walk of the `DD:66` store and
the `E / N` `DD:68` stores, to the cursor of the last iteration. -/
theorem genK23H_walk66 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hNE : N ≤ E)
    {σI : DistState} {z66 : Int} (hz66 : (σI.cell ⟨.global r, ⟨"num_tokens_per_rank"⟩, tx⟩).readAs .int = some z66)
    (zf : Nat → Int)
    (hzf : ∀ v < E / N, (σI.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N) + v⟩).readAs .int = some (zf v) ∧
      -2^31 < (Int32.ofInt (zf v)).toInt)
    (σA σB : DistState) :
    EWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23NTAt σI)
      (fun pc => ∃ σ'' σl vl wl, vl < E / N ∧ -2^31 < wl ∧ wl < 2^31 ∧
        pc = .ok (cIt (F67 (factFrame N E C A T r tx σA none) σB σ'' z66 σl) vl [rb68 wl] [] (bx0 Bool.true).tail.tail))
      (.ok (q65 (factFrame N E C A T r tx σA none) σB)) (k23HSt N E r tx z66 zf) := by
  have hE : E < 2^31 := hS.2.2.1
  have hk0 : 0 < E / N := Nat.div_pos hNE hS.1
  have hz : ∀ m, K23NTAt σI m → (m.cell ⟨.global r, ⟨"num_tokens_per_rank"⟩, tx⟩).readAs .int = some z66 :=
    fun m hm => by rw [hm _ (not_notNT_rank _ _)]; exact hz66
  refine .cons rfl (fun _ h => by simp [k23H66] at h)
    (fun m hm => ⟨_, genK23_dd66_next plan env σ₀ hr htx hlt σA σB m (hz m hm)⟩) (fun σ'' k _ hm hn => ?_)
  cases hn.symm.trans (genK23_dd66_next plan env σ₀ hr htx hlt σA σB σ'' (hz σ'' hm))
  have h0 : ∀ m, K23NTAt σI m →
      (m.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N)⟩).readAs .int = some (zf 0) := fun m hm => by
    rw [hm _ (not_notNT_expert _ _)]; simpa using (hzf 0 hk0).1
  rw [range_cons hk0, List.map_cons]
  have h67 := fun σ₁ (hm : K23NTAt σI σ₁) => genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66)
    hr htx hlt hNE hE (q65 (factFrame N E C A T r tx σA none) σB) rfl σA σB σ'' σ₁ (h0 σ₁ hm) (hzf 0 hk0).2
  refine .cons rfl (fun _ h => by simp [k23H68] at h) (fun σ₁ hm => ⟨_, h67 σ₁ hm⟩) (fun σ₁ k _ hm hn => ?_)
  cases hn.symm.trans (h67 σ₁ hm)
  have hw := genK23H_iters plan env σ₀ hr htx hlt hE zf hzf σA σB σ'' z66 (R := (bx0 Bool.true).tail.tail) (tl := [])
    (Fin := fun pc => ∃ σ'' σl vl wl, vl < E / N ∧ -2^31 < wl ∧ wl < 2^31 ∧
        pc = .ok (cIt (F67 (factFrame N E C A T r tx σA none) σB σ'' z66 σl) vl [rb68 wl] [] (bx0 Bool.true).tail.tail))
    (fun vl wl σl hvl h0 h1 => .nil ⟨σ'', σl, vl, wl, hvl, h0, h1, rfl⟩) (List.range (E / N)).tail 0 _ σ₁ hk0
    (hzf 0 hk0).2 (Int32.toInt_lt _) (fun x hx => List.mem_range.1 (List.mem_of_mem_tail hx))
  rw [List.append_nil] at hw
  exact hw

/-- Round 91 F. `DD:70`, `tx < N`: after the last iteration, the walk of the word release and the
arrival, to the `DD:70` return cursor `q70lt`. -/
theorem genK23H_walk70 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hE : E < 2^31) {σI : DistState}
    (σA σB σ'' σl : DistState) (z66 : Int) {vl : Nat} {wl : Int} (hvl : vl < E / N) (h0 : -2^31 < wl)
    (h1 : wl < 2^31) :
    EWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23NTAt σI)
      (fun pc => ∃ σ₂ σ₃, pc = .ok (q70lt (factFrame N E C A T r tx σA none) σB σ₂ σ₃ (.integer (Int32.ofInt z66).toInt)))
      (.ok (cIt (F67 (factFrame N E C A T r tx σA none) σB σ'' z66 σl) vl [rb68 wl] [] (bx0 Bool.true).tail.tail))
      [k23HRel N r tx, k23HA70 N r tx] := by
  have h5 := fun σr => genK23_dd68_last_lt plan env σ₀ (C := C) (A := A) (T := T) hr htx hlt hE σA σB σ'' σl σr
    hvl h0 h1 (z66 := z66)
  refine .cons rfl (fun _ h => by simp [k23HRel, BlocksCut.wordRelease] at h) (fun σr _ => ⟨_, h5 σr⟩)
    (fun σr k _ _ hn => ?_)
  cases hn.symm.trans (h5 σr)
  have h6 := fun σa => genK23_dd70_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σA σB σl σa
    (.integer (Int32.ofInt z66).toInt) (bx0 Bool.true).tail.tail.tail
  refine .cons rfl (fun _ h => by simp [k23HA70, BlocksCut.half] at h) (fun σa _ => ⟨_, h6 σa⟩)
    (fun σa k _ _ hn => ?_)
  cases hn.symm.trans (h6 σa)
  exact .nil ⟨σl, σa, rfl⟩

/-- Round 91 F. `DD:70`, `tx ≥ N`: from the `DD:65` cursor, the walk of the arrival alone, to the
`DD:70` return cursor `q70ge`. -/
theorem genK23H_walk70ge (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hσ : σ₀.numRanks = N) (hr : r < N) (htx : tx < 128)
    (hge : N ≤ tx) {σI : DistState} (σA σB : DistState) :
    EWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23NTAt σI)
      (fun pc => ∃ σ'', pc = .ok (q70ge (factFrame N E C A T r tx σA none) σB σ''))
      (.ok (q65 (factFrame N E C A T r tx σA none) σB)) [k23HA70 N r tx] := by
  obtain ⟨p, hs⟩ := genK23_start_ok plan env σ₀ hS hσ hr (bx := 0) (by omega) htx
  have h := fun σ'' => (genK23_cta0_dd70_ge plan env σ₀ hS hr htx hge hs σA σB σ'').2.2
  refine .cons rfl (fun _ h => by simp [k23HA70, BlocksCut.half] at h) (fun σ'' _ => ⟨_, h σ''⟩)
    (fun σ'' k _ _ hn => ?_)
  cases hn.symm.trans (h σ'')
  exact .nil ⟨σ'', rfl⟩

#axiomsClean genK23H_ntAt
#axiomsClean k23HRel_word
#axiomsClean k23HW_QB
#axiomsClean genK23H_iters
#axiomsClean genK23H_walk66
#axiomsClean genK23H_walk70
#axiomsClean genK23H_walk70ge

/-! ## C1: one CTA 0 thread through its `DD:70` arrival, at every size -/

theorem k23H_suffix1 {α : Type} {x a : α} {rest : List α} (h : (x :: rest) <:+ [a]) : x = a ∧ rest = [] := by
  obtain ⟨t, ht⟩ := h
  rcases t with _ | ⟨c, t⟩
  · simpa using ht
  · have := congrArg List.length ht; simp at this

theorem k23H_suffix2 {α : Type} {x a b : α} {rest : List α} (h : (x :: rest) <:+ [a, b]) :
    (x = a ∧ rest = [b]) ∨ (x = b ∧ rest = []) := by
  obtain ⟨t, ht⟩ := h
  rcases t with _ | ⟨c, _ | ⟨d, t⟩⟩
  · exact .inl (by simpa using ht)
  · exact .inr (by simp at ht; exact ⟨ht.2.1, ht.2.2⟩)
  · have := congrArg List.length ht; simp at this

/-- Round 91 F. An access to a global cell of a symmetric region is accessible to every agent. -/
theorem k23H_acc (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) (N E C A T : Nat)
    {g : VeriTile.Triton.RegionName} (hg : env.symm g = Bool.true) (a : Agent) (k : AccessKind) (t o : Nat)
    (m : Dist.Mode) :
    (Event.access k ⟨.global t, g, o⟩ m).AccessibleBy (genK23Launch plan env σ₀ N E C A T).symm a := by
  intro k' p m' hk
  simp [Event.accesses] at hk
  rw [hk.2.1]
  exact ⟨accessible_global a t, .inr hg⟩

/-- Round 91 F. A plain store fires at every machine and keeps every global `barrier_signal`
cell when it stores into another region. -/
theorem k23H_fire_store {P : Type} (l : Launch P) (s : Machine) (a : Agent) (p : Addr)
    (v : VeriTile.Triton.MemCell) (hp : p.region ≠ ⟨"barrier_signal"⟩) :
    ∃ mem pend v', Fire l s ⟨a, .access .store p .plain, .store v⟩ mem pend v' ∧
      ∀ q, ¬ QB q → mem.cell q = s.mem.cell q := by
  refine ⟨_, _, _, Fire.store a p .plain v, fun q hq => Fire.cell_frame (Fire.store a p .plain v) ?_⟩
  intro h
  simp [Event.writeCells] at h
  subst h
  exact hq (.inr hp)

theorem k23H_val_quiet (init : Counter → Nat) (c : Counter) :
    ∀ (ys tr : Trace), (∀ y ∈ ys, ∀ b, y.2.bump? = some b → b.counter ≠ c) →
      Counter.value init (tr ++ ys) c = Counter.value init tr c
  | [], tr, _ => by simp
  | y :: ys, tr, h => by
    rw [show tr ++ y :: ys = (tr ++ [y]) ++ ys by simp,
      k23H_val_quiet init c ys _ (fun z hz => h z (List.mem_cons_of_mem _ hz))]
    unfold Counter.value
    rw [List.foldl_append]
    simp only [List.foldl_cons, List.foldl_nil]
    split
    · rename_i b hb; rw [if_neg (h y List.mem_cons_self b hb)]
    · rfl

theorem k23H_val_A70 (init : Counter → Nat) (tr : Trace) (N r tx : Nat) :
    Counter.value init (tr ++ [((k23HA70 N r tx).actor, (k23HA70 N r tx).event)]) (BlocksCut.counter 0) =
      Counter.value init tr (BlocksCut.counter 0) + 1 := by
  simp [Counter.value, List.foldl_append, k23HA70, BlocksCut.half, Event.bump?, BlocksCut.arrivalMode]
  rfl

/-- Round 91 F. The stores and the word release do not move the `DD:61`/`DD:70` rendezvous counter. -/
theorem k23H_quiet_St (N E r tx : Nat) (z : Int) (zf : Nat → Int) :
    ∀ y ∈ (k23HSt N E r tx z zf ++ [k23HRel N r tx]).map (fun x => (x.actor, x.event)),
      ∀ b, y.2.bump? = some b → b.counter ≠ BlocksCut.counter 0 := by
  intro y hy b hb
  simp only [List.map_append, List.mem_append, List.mem_map, k23HSt, List.mem_cons] at hy
  rcases hy with ⟨x, hx, rfl⟩ | ⟨x, hx, rfl⟩
  · rcases hx with rfl | ⟨v, -, rfl⟩ <;> simp [k23H66, k23H68, Event.bump?] at hb
  · rcases hx with rfl | hx
    · simp [k23HRel, BlocksCut.wordRelease, Event.bump?] at hb
      subst hb; simp [BlocksCut.counter]
    · simp at hx

/-- CANDIDATE (round 91 F). **C1 for one thread `tx < N`, at every size.** In every run from `σ`,
a CTA 0 thread `(r, tx)`, `tx < N`, ready at its `DD:65` cursor, fires its `DD:66` store, its
`E / N` `DD:68` stores (the values are those of `num_tokens_*` in `σ`), its `DD:70` word release and
its `DD:70` arrival. It is then ready at its `DD:70` return cursor, the trace has gained exactly
those entries, no other thread's state changed, the rendezvous counter gained one, every global
`barrier_signal` cell other than word `r` of rank `tx` is kept, and that word went from `nat n` to
`nat (n + 1)`. Premises: `K23Sizes`, `N ≤ E`, `K23SymmUsed` and the cell values `hz66`/`hzf`. -/
theorem genK23H_c1_lt (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hNE : N ≤ E) (hsym : K23SymmUsed env)
    {σ : DistState} {r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N)
    {z66 : Int} (hz66 : (σ.cell ⟨.global r, ⟨"num_tokens_per_rank"⟩, tx⟩).readAs .int = some z66)
    (zf : Nat → Int)
    (hzf : ∀ v < E / N, (σ.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N) + v⟩).readAs .int = some (zf v) ∧
      -2^31 < (Int32.ofInt (zf v)).toInt)
    {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c)
    {σA σB : DistState}
    (hpc : c.pc (genAgent r 0 tx) = some (.ready (.ok (q65 (factFrame N E C A T r tx σA none) σB))))
    {n : Nat} (hn : c.mem.cell (k23HW tx r) = .of .nat n) :
    ∃ sched' c', Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched' c' ∧
      c'.trace = c.trace ++ (k23HSt N E r tx z66 zf ++ [k23HRel N r tx, k23HA70 N r tx]).map (fun x => (x.actor, x.event)) ∧
      (∃ σ₂ σ₃, c'.pc (genAgent r 0 tx) = some (.ready (.ok (q70lt (factFrame N E C A T r tx σA none) σB σ₂ σ₃
        (.integer (Int32.ofInt z66).toInt))))) ∧
      (∀ b, b ≠ genAgent r 0 tx → c'.pc b = c.pc b) ∧
      (∀ q, ¬ QB q → q ≠ k23HW tx r → c'.mem.cell q = c.mem.cell q) ∧ c'.mem.cell (k23HW tx r) = .of .nat (n + 1) := by
  have hN : N < int32Limit := by have := hS.2.1; unfold int32Limit; omega
  have hG := fun sched c (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ)
    sched c) => genK23H_ntAt plan env σ₀ hN run
  have hf1 : ∀ x rest, (x :: rest) <:+ k23HSt N E r tx z66 zf →
      x.event.AccessibleBy (genK23Launch plan env σ₀ N E C A T).symm x.actor ∧
      ∀ s : Machine, (∀ q, ¬ QB q → s.mem.cell q = c.mem.cell q) →
        ∃ mem pend v, Fire (genK23Launch plan env σ₀ N E C A T) s x mem pend v ∧
          (∀ q, ¬ QB q → mem.cell q = c.mem.cell q) := by
    intro x rest hsuf
    have hx := hsuf.subset List.mem_cons_self
    simp only [k23HSt, List.mem_cons, List.mem_map] at hx
    rcases hx with rfl | ⟨v, -, rfl⟩
    · refine ⟨k23H_acc plan env σ₀ N E C A T hsym.1 _ _ _ _ _, fun s hI => ?_⟩
      obtain ⟨mem, pend, v, hf, hfr⟩ := k23H_fire_store (genK23Launch plan env σ₀ N E C A T) s (genAgent r 0 tx)
        ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ (.of .int (Int32.ofInt z66).toInt) (by simp)
      exact ⟨mem, pend, v, hf, fun q hq => (hfr q hq).trans (hI q hq)⟩
    · refine ⟨k23H_acc plan env σ₀ N E C A T hsym.2.1 _ _ _ _ _, fun s hI => ?_⟩
      obtain ⟨mem, pend, v', hf, hfr⟩ := k23H_fire_store (genK23Launch plan env σ₀ N E C A T) s (genAgent r 0 tx)
        ⟨.global tx, ⟨"per_expert_buffer"⟩, r * (E / N) + v⟩ (.of .int (Int32.ofInt (zf v)).toInt) (by simp)
      exact ⟨mem, pend, v', hf, fun q hq => (hfr q hq).trans (hI q hq)⟩
  obtain ⟨sched₁, c₁, run₁, ht₁, ⟨pc₁, hp₁, σ'', σl, vl, wl, hvl, h0, h1, rfl⟩, ho₁, hI₁⟩ :=
    genK23H_walk_run plan env σ₀ hN hr (by omega) htx hG
      (I := fun _ _ m => ∀ q, ¬ QB q → m.cell q = c.mem.cell q)
      (fun _ pc _ m m' hreach hI hfr q hq =>
        (hfr q (fun hw => hq (genK23_segQB plan env σ₀ hN _ _ hreach _ q hw))).trans (hI q hq))
      (genK23H_walk66 plan env σ₀ hS hr htx hlt hNE hz66 zf hzf σA σB)
      (fun x rest hsuf => hf1 x rest hsuf) run hpc (fun _ _ => rfl)
  have hn₁ : c₁.mem.cell (k23HW tx r) = .of .nat n := (hI₁ _ (k23HW_QB _ _)).trans hn
  have hf2 : ∀ x rest, (x :: rest) <:+ [k23HRel N r tx, k23HA70 N r tx] →
      x.event.AccessibleBy (genK23Launch plan env σ₀ N E C A T).symm x.actor ∧
      ∀ s : Machine, ((∀ q, ¬ QB q → q ≠ k23HW tx r → s.mem.cell q = c₁.mem.cell q) ∧
          s.mem.cell (k23HW tx r) = .of .nat (if (x :: rest).length = 2 then n else n + 1)) →
        ∃ mem pend v, Fire (genK23Launch plan env σ₀ N E C A T) s x mem pend v ∧
          ((∀ q, ¬ QB q → q ≠ k23HW tx r → mem.cell q = c₁.mem.cell q) ∧
            mem.cell (k23HW tx r) = .of .nat (if rest.length = 2 then n else n + 1)) := by
    intro x rest hsuf
    rcases k23H_suffix2 hsuf with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · refine ⟨fun k p m hk => ?_, fun s hI => ?_⟩
      · simp [k23HRel, BlocksCut.wordRelease, Event.accesses, Bump.accesses] at hk
        rw [hk.2.1, BlocksCut.wordOn]
        exact ⟨accessible_global _ _, .inr hsym.2.2⟩
      have hc : s.mem.cell (k23HW tx r) = .of .nat n := by simpa using hI.2
      have hf : Fire (genK23Launch plan env σ₀ N E C A T) s (k23HRel N r tx) _ _ _ :=
        Fire.bump (l := genK23Launch plan env σ₀ N E C A T) (s := s) (genAgent r 0 tx)
          ⟨.word (BlocksCut.wordOn (view r "barrier_signal" [N]).base 1 r tx), .add, 1, .atomic .sys .release⟩ n
          (fun _ => by simp [Machine.count?, k23HRel_word, hc])
      obtain ⟨old, hold, hcell⟩ := k23_fire_word_cell hf
      simp [Machine.count?, k23HRel_word, hc] at hold
      subst hold
      refine ⟨_, _, _, hf, fun q hq hqw => ?_, by rw [← k23HRel_word]; simpa using hcell⟩
      rw [Fire.cell_frame hf (fun h => hqw ?_)]
      · exact hI.1 q hq hqw
      · simp only [k23HRel, BlocksCut.wordRelease, Event.writeCells, Set.mem_setOf_eq, Counter.word.injEq] at h
        rw [← h, k23HRel_word]
    · refine ⟨by simp [k23HA70, BlocksCut.half, Event.AccessibleBy, Event.accesses, Bump.accesses, BlocksCut.counter],
        fun s hI => ?_⟩
      have hf : Fire (genK23Launch plan env σ₀ N E C A T) s
          ⟨genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2, .noValue⟩ _ _ _ :=
        Fire.bump (l := genK23Launch plan env σ₀ N E C A T) (s := s) (genAgent r 0 tx) _ _ (fun _ => rfl)
      refine ⟨_, _, _, hf, fun q hq hqw => ?_, ?_⟩
      · rw [Fire.cell_frame hf (k23G_half_noWrite Bool.true N 2 q)]; exact hI.1 q hq hqw
      · rw [Fire.cell_frame hf (k23G_half_noWrite Bool.true N 2 _)]; simpa using hI.2
  obtain ⟨sched₂, c₂, run₂, ht₂, ⟨pc₂, hp₂, σ₂, σ₃, rfl⟩, ho₂, hI₂⟩ :=
    genK23H_walk_run plan env σ₀ hN hr (by omega) htx hG
      (I := fun rest _ m => (∀ q, ¬ QB q → q ≠ k23HW tx r → m.cell q = c₁.mem.cell q) ∧
        m.cell (k23HW tx r) = .of .nat (if rest.length = 2 then n else n + 1))
      (fun _ pc _ m m' hreach hI hfr =>
        ⟨fun q hq hqw => (hfr q (fun hw => hq (genK23_segQB plan env σ₀ hN _ _ hreach _ q hw))).trans (hI.1 q hq hqw),
         (hfr _ (fun hw => k23HW_QB tx r (genK23_segQB plan env σ₀ hN _ _ hreach _ _ hw))).trans hI.2⟩)
      (genK23H_walk70 plan env σ₀ hr htx hlt hS.2.2.1 σA σB σ'' σl z66 hvl h0 h1)
      (fun x rest hsuf => hf2 x rest hsuf) run₁ hp₁ ⟨fun _ _ _ => rfl, by simpa using hn₁⟩
  refine ⟨sched₂, c₂, run₂, by rw [ht₂, ht₁]; simp, ⟨σ₂, σ₃, hp₂⟩, fun b hb => (ho₂ b hb).trans (ho₁ b hb),
    fun q hq hqw => (hI₂.1 q hq hqw).trans (hI₁ q hq), by simpa using hI₂.2⟩

/-- CANDIDATE (round 91 F). **C1 for one thread `tx ≥ N`, at every size.** In every run from `σ`,
a CTA 0 thread `(r, tx)`, `tx ≥ N`, ready at its `DD:65` cursor, fires its `DD:70` arrival (it makes
no store and no release). It is then ready at its `DD:70` return cursor, the trace has gained the
arrival, no other thread's state changed, and every global `barrier_signal` cell is kept. -/
theorem genK23H_c1_ge (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hσ : σ₀.numRanks = N)
    {σ : DistState} {r tx : Nat} (hr : r < N) (htx : tx < 128) (hge : N ≤ tx)
    {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c)
    {σA σB : DistState}
    (hpc : c.pc (genAgent r 0 tx) = some (.ready (.ok (q65 (factFrame N E C A T r tx σA none) σB)))) :
    ∃ sched' c', Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched' c' ∧
      c'.trace = c.trace ++ [((k23HA70 N r tx).actor, (k23HA70 N r tx).event)] ∧
      (∃ σ'', c'.pc (genAgent r 0 tx) = some (.ready (.ok (q70ge (factFrame N E C A T r tx σA none) σB σ'')))) ∧
      (∀ b, b ≠ genAgent r 0 tx → c'.pc b = c.pc b) ∧ (∀ q, ¬ QB q → c'.mem.cell q = c.mem.cell q) := by
  have hN : N < int32Limit := by have := hS.2.1; unfold int32Limit; omega
  obtain ⟨sched', c', run', ht', ⟨pc', hp', σ'', rfl⟩, ho', hI'⟩ :=
    genK23H_walk_run plan env σ₀ hN hr (by omega) htx (fun _ _ run => genK23H_ntAt plan env σ₀ hN run)
      (I := fun _ _ m => ∀ q, ¬ QB q → m.cell q = c.mem.cell q)
      (fun _ pc _ m m' hreach hI hfr q hq =>
        (hfr q (fun hw => hq (genK23_segQB plan env σ₀ hN _ _ hreach _ q hw))).trans (hI q hq))
      (genK23H_walk70ge plan env σ₀ hS hσ hr htx hge (σI := σ) σA σB)
      (fun x rest hsuf => by
        obtain ⟨rfl, rfl⟩ := k23H_suffix1 hsuf
        refine ⟨by simp [k23HA70, BlocksCut.half, Event.AccessibleBy, Event.accesses, Bump.accesses, BlocksCut.counter],
          fun s hI => ?_⟩
        have hf : Fire (genK23Launch plan env σ₀ N E C A T) s
            ⟨genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2, .noValue⟩ _ _ _ :=
          Fire.bump (l := genK23Launch plan env σ₀ N E C A T) (s := s) (genAgent r 0 tx) _ _ (fun _ => rfl)
        exact ⟨_, _, _, hf, fun q hq => by rw [Fire.cell_frame hf (k23G_half_noWrite Bool.true N 2 q)]; exact hI q hq⟩)
      run hpc (fun _ _ => rfl)
  exact ⟨sched', c', run', by rw [ht']; rfl, ⟨σ'', hp'⟩, ho', hI'⟩

#axiomsClean k23H_suffix1
#axiomsClean k23H_suffix2
#axiomsClean k23H_acc
#axiomsClean k23H_fire_store
#axiomsClean k23H_val_quiet
#axiomsClean k23H_val_A70
#axiomsClean k23H_quiet_St
#axiomsClean genK23H_c1_lt
#axiomsClean genK23H_c1_ge

/-! ## The schedule through CTA 0's `DD:61` return, with its counter -/

/-- CANDIDATE (round 91 F). **`genK23G_to61` with the rendezvous count.** As round 90 F's
`genK23G_to61`, and also: every thread outside CTA 0 that is not a CTA `bx ≥ 1` thread is at its
start, and the `DD:61`/`DD:70` rendezvous counter counts `128 N`. -/
theorem genK23H_to61 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hσ : σ₀.numRanks = N)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hTC : T + C + 32 < 2^31)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState} (hR : K23Range N E A B σ)
    (hb : ∀ r bx, r < N → 1 ≤ bx → bx < N + 1 → ∀ j < T, ∃ b, (σ.cell (itrAddr N r j (bx - 1))).readAs .bool = some b)
    (hx : ∀ r bx tx, r < N → 1 ≤ bx → bx < N + 1 → tx < 128 → ∀ k, ∃ z, (σ.cell (exA r bx tx k)).readAs .int = some z)
    (hX : ∀ r bx, r < N → 1 ≤ bx → bx < N + 1 → K23ExchCounts C T r bx σ) :
    ∃ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c ∧
      (∀ r bx tx, r < N → 1 ≤ bx → bx < N + 1 → tx < 128 → c.pc (genAgent r bx tx) = none) ∧
      (∀ x ∈ k23G0All N, ∃ m m', c.pc (genAgent x.1 0 x.2) =
        some (.ready (.ok (q65 (factFrame N E C A T x.1 x.2 m none) m')))) ∧
      (∀ q, ¬ QB q → c.mem.cell q = σ.cell q) ∧
      Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (BlocksCut.counter 0) = 128 * N := by
  obtain ⟨sched₀, c₀, run₀, htr₀, hfin, h0, hm₀⟩ := genK23G_rest_complete plan env σ₀ hN hS hσ hP hNE hTC hro hR hb hx hX
  have hv : Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (BlocksCut.counter 0) =
      (genK23Launch plan env σ₀ N E C A T).initialCount (BlocksCut.counter 0) := by
    rw [htr₀]; exact k23G_val_rest61 _ _ _
  obtain ⟨sched, c, run, htr, hq, -, ho, hm⟩ :=
    genK23G_cta0B plan env σ₀ hN hS hσ hro run₀ h0 hv (k23G0All N) (k23G0All_nodup N) (fun x hx => hx)
  refine ⟨sched, c, run, fun r bx tx hr h1 hbx htx => ?_, fun x hx => hq x hx,
    fun q hq' => (hm q hq').trans (hm₀ q ?_), ?_⟩
  · rw [ho _ (fun x _ he => by have := (genAgent_inj he).2.1; omega)]
    exact hfin r bx tx hr h1 hbx htx
  · rintro (h | ⟨x, -, hl⟩)
    · exact hq' (.inr (by rw [h]; decide))
    · exact k23G_QB_locT hq' _ _ _ hl
  · obtain ⟨L, -, -, -, hi0, -⟩ := hro.1
    rw [htr, k23G_val_rets61, k23G_val_arrs61, hv, hi0]
    simp [k23G0All, List.length_product, Nat.mul_comm]

/-! ## C1: every CTA 0 thread through its `DD:70` arrival -/

theorem k23HW_inj {d t d' t' : Nat} (h : k23HW d t = k23HW d' t') : d = d' ∧ t = t' := by
  simp [k23HW] at h; exact h

theorem k23H_nat_inj {n n' : Nat} (h : (VeriTile.Triton.MemCell.of .nat n) = .of .nat n') : n = n' := by
  have := congrArg (fun c => c.readAs .nat) h
  simpa using this

/-- CANDIDATE (round 91 F). **C1 at every size.** From a configuration of a run where every CTA 0
thread is ready at its `DD:65` cursor and every word `barrier_signal[t]` of every rank `d < N` holds
its value in `σ`, for every list `zs` of distinct CTA 0 threads, the run continues through the
`DD:70` arrival of each thread of `zs` (with its stores and word release when `tx < N`). The
rendezvous counter gains `|zs|`; each thread of `zs` is ready at its `DD:70` return cursor; every
other CTA 0 thread is still at its `DD:65` cursor; no thread outside CTA 0 moved; and word `t` of
rank `d` went from `nat n` to `nat (n + 1)` exactly when thread `(t, d)` is in `zs`. Premises:
`K23Sizes`, `σ₀.numRanks = N`, `N ≤ E`, `K23SymmUsed`, `K23Range` (the `num_tokens_*` values) and
`K23WordInitCounting` (the words are `nat` cells in `σ`). -/
theorem genK23H_c1_phase (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hS : K23Sizes N E C A T) (hσ : σ₀.numRanks = N) (hNE : N ≤ E) (hsym : K23SymmUsed env)
    {σ : DistState} (hR : K23Range N E A B σ) (hWI : K23WordInitCounting N σ)
    {sched₀ : Schedule} {c₀ : Config (Except String Cursor)}
    (run₀ : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched₀ c₀)
    (hq0 : ∀ x ∈ k23G0All N, ∃ m m', c₀.pc (genAgent x.1 0 x.2) =
      some (.ready (.ok (q65 (factFrame N E C A T x.1 x.2 m none) m'))))
    (hw0 : ∀ d t, d < N → t < N → c₀.mem.cell (k23HW d t) = σ.cell (k23HW d t)) :
    ∀ zs : List (Nat × Nat), zs.Nodup → (∀ z ∈ zs, z ∈ k23G0All N) →
    ∃ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c ∧
      Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (BlocksCut.counter 0) =
        Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (BlocksCut.counter 0) + zs.length ∧
      (∀ z ∈ zs, z.2 < N → ∃ m m' σ₂ σ₃ x, c.pc (genAgent z.1 0 z.2) =
        some (.ready (.ok (q70lt (factFrame N E C A T z.1 z.2 m none) m' σ₂ σ₃ x)))) ∧
      (∀ z ∈ zs, N ≤ z.2 → ∃ m m' σ'', c.pc (genAgent z.1 0 z.2) =
        some (.ready (.ok (q70ge (factFrame N E C A T z.1 z.2 m none) m' σ'')))) ∧
      (∀ x ∈ k23G0All N, x ∉ zs → ∃ m m', c.pc (genAgent x.1 0 x.2) =
        some (.ready (.ok (q65 (factFrame N E C A T x.1 x.2 m none) m')))) ∧
      (∀ b, (∀ x ∈ k23G0All N, b ≠ genAgent x.1 0 x.2) → c.pc b = c₀.pc b) ∧
      ∀ d t n, d < N → t < N → σ.cell (k23HW d t) = .of .nat n →
        c.mem.cell (k23HW d t) = .of .nat (if (t, d) ∈ zs then n + 1 else n)
  | [], _, _ => ⟨sched₀, c₀, run₀, rfl, fun _ h => absurd h List.not_mem_nil, fun _ h => absurd h List.not_mem_nil,
      fun x hx _ => hq0 x hx, fun _ _ => rfl, fun d t n hd ht hn => by rw [hw0 d t hd ht, hn]; simp⟩
  | z :: zs, hd, hall => by
    obtain ⟨hzn, hd'⟩ := List.nodup_cons.1 hd
    obtain ⟨sched, c, run, hv, hlt, hge, hq, ho, hw⟩ :=
      genK23H_c1_phase plan env σ₀ hS hσ hNE hsym hR hWI run₀ hq0 hw0 zs hd' (fun y hy => hall y (List.mem_cons_of_mem _ hy))
    obtain ⟨r, tx⟩ := z
    obtain ⟨hr, htx⟩ := mem_k23G0All.1 (hall _ List.mem_cons_self)
    obtain ⟨σA, σB, hpc⟩ := hq _ (hall _ List.mem_cons_self) hzn
    have hne : ∀ y : Nat × Nat, y ≠ (r, tx) → genAgent y.1 0 y.2 ≠ genAgent r 0 tx := fun y hy he => by
      obtain ⟨e1, -, e3⟩ := genAgent_inj he
      exact hy (Prod.ext e1 e3)
    have key : ∃ sched' c', Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched' c' ∧
        Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c'.trace (BlocksCut.counter 0) =
          Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (BlocksCut.counter 0) + 1 ∧
        (tx < N → ∃ σ₂ σ₃ x, c'.pc (genAgent r 0 tx) =
          some (.ready (.ok (q70lt (factFrame N E C A T r tx σA none) σB σ₂ σ₃ x)))) ∧
        (N ≤ tx → ∃ σ'', c'.pc (genAgent r 0 tx) = some (.ready (.ok (q70ge (factFrame N E C A T r tx σA none) σB σ'')))) ∧
        (∀ b, b ≠ genAgent r 0 tx → c'.pc b = c.pc b) ∧
        ∀ d t n, d < N → t < N → σ.cell (k23HW d t) = .of .nat n →
          c'.mem.cell (k23HW d t) = .of .nat (if (t, d) ∈ (r, tx) :: zs then n + 1 else n) := by
      by_cases hl : tx < N
      · have hB : (B : Int) < 2^31 := by
          have h := hR.2.2.2
          have : B ≤ N * N * B := Nat.le_mul_of_pos_left B (Nat.mul_pos hS.1 hS.1)
          exact_mod_cast (show B < 2^31 by omega)
        obtain ⟨z66, hz66, -⟩ := hR.2.1 ⟨.global r, ⟨"num_tokens_per_rank"⟩, tx⟩ (not_notNT_rank _ _)
        choose zf hzf using fun v => hR.2.1 ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N) + v⟩ (not_notNT_expert _ _)
        obtain ⟨n0, hn0⟩ := hWI tx r hl hr
        have hn : c.mem.cell (k23HW tx r) = .of .nat n0 := by
          rw [hw tx r n0 hl hr hn0, if_neg hzn]
        obtain ⟨sched', c', run', ht', hp', ho', hfr', hcell'⟩ := genK23H_c1_lt plan env σ₀ hS hNE hsym hr htx hl hz66 zf
          (fun v _ => ⟨(hzf v).1, by have := (hzf v).2.1; unfold nw at this; omega⟩) run hpc hn
        refine ⟨sched', c', run', ?_, fun _ => let ⟨σ₂, σ₃, h⟩ := hp'; ⟨σ₂, σ₃, _, h⟩, fun h => absurd hl (by omega),
          ho', fun d t n hd ht hσn => ?_⟩
        · rw [ht', show (k23HSt N E r tx z66 zf ++ [k23HRel N r tx, k23HA70 N r tx]).map (fun x => (x.actor, x.event)) =
            (k23HSt N E r tx z66 zf ++ [k23HRel N r tx]).map (fun x => (x.actor, x.event)) ++
              [((k23HA70 N r tx).actor, (k23HA70 N r tx).event)] by simp, ← List.append_assoc, k23H_val_A70,
            k23H_val_quiet _ _ _ _ (k23H_quiet_St N E r tx z66 zf)]
        · by_cases hdt : d = tx ∧ t = r
          · obtain ⟨rfl, rfl⟩ := hdt
            rw [hcell', k23H_nat_inj (hσn.symm.trans hn0)]
            simp
          · have hq : k23HW d t ≠ k23HW tx r := fun h => hdt (k23HW_inj h)
            rw [hfr' _ (k23HW_QB d t) hq, hw d t n hd ht hσn]
            have : (t, d) ≠ (r, tx) := fun h => hdt ⟨(Prod.ext_iff.1 h).2, (Prod.ext_iff.1 h).1⟩
            simp [List.mem_cons, this]
      · obtain ⟨sched', c', run', ht', hp', ho', hfr'⟩ := genK23H_c1_ge plan env σ₀ hS hσ hr htx (by omega) run hpc
        refine ⟨sched', c', run', by rw [ht', k23H_val_A70], fun h => absurd h hl, fun _ => hp', ho',
          fun d t n hd ht hσn => ?_⟩
        rw [hfr' _ (k23HW_QB d t), hw d t n hd ht hσn]
        have : (t, d) ≠ (r, tx) := fun h => by have := (Prod.ext_iff.1 h).2; omega
        simp [List.mem_cons, this]
    obtain ⟨sched', c', run', hv', hlt', hge', ho', hw'⟩ := key
    refine ⟨sched', c', run', by rw [hv', hv, List.length_cons]; omega, ?_, ?_, ?_, ?_, hw'⟩
    · intro y hy hy2
      rcases List.mem_cons.1 hy with rfl | hy
      · obtain ⟨σ₂, σ₃, x, h⟩ := hlt' hy2; exact ⟨σA, σB, σ₂, σ₃, x, h⟩
      · rw [ho' _ (hne y (fun h => hzn (h ▸ hy)))]; exact hlt y hy hy2
    · intro y hy hy2
      rcases List.mem_cons.1 hy with rfl | hy
      · obtain ⟨σ'', h⟩ := hge' hy2; exact ⟨σA, σB, σ'', h⟩
      · rw [ho' _ (hne y (fun h => hzn (h ▸ hy)))]; exact hge y hy hy2
    · intro x hx hxn
      rw [ho' _ (hne x (fun h => hxn (h ▸ List.mem_cons_self)))]
      exact hq x hx (fun h => hxn (List.mem_cons_of_mem _ h))
    · intro b hb'
      rw [ho' b (hb' _ (hall _ List.mem_cons_self))]
      exact ho b hb'

#axiomsClean genK23H_to61
#axiomsClean k23HW_inj
#axiomsClean k23H_nat_inj
#axiomsClean genK23H_c1_phase

/-! ## C2: the `DD:70` return -/

theorem k23H_half3 (N : Nat) :
    BlocksCut.half Bool.true 0 (128 * N) 3 = .wait (BlocksCut.counter 0) .ge (2 * (128 * N)) .plain := by
  simp [BlocksCut.half]

/-- Round 91 F. `DD:70`, `tx < N`: the walk of the return, to the cursor `q71lt` before patched `71`. -/
theorem genK23H_walkR_lt (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) {σI : DistState} (σA σB σ₂ σ₃ : DistState) (x : Expr.Scalar) :
    EWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23NTAt σI)
      (fun pc => ∃ σ₄, pc = .ok (q71lt (factFrame N E C A T r tx σA none) σB σ₂ σ₃ x σ₄))
      (.ok (q70lt (factFrame N E C A T r tx σA none) σB σ₂ σ₃ x)) [ret70Ev N r tx] := by
  have h := fun σ₄ => genK23_dd70_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σA σB σ₂ σ₃ σ₄ x
  refine .cons rfl (fun _ h => by simp [ret70Ev, BlocksCut.half] at h) (fun σ₄ _ => ⟨_, h σ₄⟩) (fun σ₄ k _ _ hn => ?_)
  cases hn.symm.trans (h σ₄)
  exact .nil ⟨σ₄, rfl⟩

/-- Round 91 F. `DD:70`, `tx ≥ N`: the walk of the return, to the cursor `q71ge` before patched `71`. -/
theorem genK23H_walkR_ge (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) {σI : DistState} (σA σB σ'' : DistState) :
    EWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23NTAt σI)
      (fun pc => ∃ σ₄, pc = .ok (q71ge (factFrame N E C A T r tx σA none) σB σ'' σ₄))
      (.ok (q70ge (factFrame N E C A T r tx σA none) σB σ'')) [ret70Ev N r tx] := by
  have h := fun σ₄ => genK23_dd70_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σA σB σ'' σ₄
  refine .cons rfl (fun _ h => by simp [ret70Ev, BlocksCut.half] at h) (fun σ₄ _ => ⟨_, h σ₄⟩) (fun σ₄ k _ _ hn => ?_)
  cases hn.symm.trans (h σ₄)
  exact .nil ⟨σ₄, rfl⟩

/-- CANDIDATE (round 91 F). **C2 for one thread, at every size (the wait fires).** In every run from
`σ`, a CTA 0 thread with a return walk from its program state, at a configuration where the
rendezvous counter counts at least `2 · 128 N`, fires its `DD:70` return. The trace gains the return,
the thread is at the end of the walk, no other thread's state changed, and every global
`barrier_signal` cell is kept. -/
theorem genK23H_c2_one (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σ : DistState} {r tx : Nat} (hr : r < N) (htx : tx < 128)
    {Fin : Except String Cursor → Prop} {pc : Except String Cursor}
    (w : EWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23NTAt σ) Fin pc [ret70Ev N r tx])
    {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c)
    (hpc : c.pc (genAgent r 0 tx) = some (.ready pc))
    (hcnt : 2 * (128 * N) ≤ Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (BlocksCut.counter 0)) :
    ∃ sched' c', Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched' c' ∧
      c'.trace = c.trace ++ [((ret70Ev N r tx).actor, (ret70Ev N r tx).event)] ∧
      (∃ pc', c'.pc (genAgent r 0 tx) = some (.ready pc') ∧ Fin pc') ∧
      (∀ b, b ≠ genAgent r 0 tx → c'.pc b = c.pc b) ∧ (∀ q, ¬ QB q → c'.mem.cell q = c.mem.cell q) := by
  obtain ⟨sched', c', run', ht', hp', ho', hI'⟩ :=
    genK23H_walk_run plan env σ₀ hN hr (by omega) htx (fun _ _ run => genK23H_ntAt plan env σ₀ hN run)
      (I := fun rest tr m => (rest ≠ [] →
          2 * (128 * N) ≤ Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount tr (BlocksCut.counter 0)) ∧
        ∀ q, ¬ QB q → m.cell q = c.mem.cell q)
      (fun _ pc _ m m' hreach hI hfr => ⟨hI.1, fun q hq =>
        (hfr q (fun hw => hq (genK23_segQB plan env σ₀ hN _ _ hreach _ q hw))).trans (hI.2 q hq)⟩)
      w
      (fun x rest hsuf => by
        obtain ⟨rfl, rfl⟩ := k23H_suffix1 hsuf
        refine ⟨by simp [ret70Ev, k23H_half3, Event.AccessibleBy, Event.accesses, BlocksCut.counter], fun s hI => ?_⟩
        have hf : Fire (genK23Launch plan env σ₀ N E C A T) s
            ⟨genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3, .noValue⟩ s.mem s.pending none := by
          rw [k23H_half3]
          exact Fire.wait (l := genK23Launch plan env σ₀ N E C A T) (s := s) (genAgent r 0 tx) (BlocksCut.counter 0) .ge
            (2 * (128 * N)) .plain _ rfl (hI.1 (by simp))
        exact ⟨_, _, _, hf, fun h => absurd rfl h, fun q hq => by
          rw [Fire.cell_frame hf (k23G_half_noWrite Bool.true N 3 q)]; exact hI.2 q hq⟩)
      run hpc ⟨fun _ => hcnt, fun _ _ => rfl⟩
  exact ⟨sched', c', run', by rw [ht']; rfl, hp', ho', hI'.2⟩

/-- Round 91 F. The `DD:70` return does not move the rendezvous counter. -/
theorem k23H_val_R70 (init : Counter → Nat) (tr : Trace) (N r tx : Nat) :
    Counter.value init (tr ++ [((ret70Ev N r tx).actor, (ret70Ev N r tx).event)]) (BlocksCut.counter 0) =
      Counter.value init tr (BlocksCut.counter 0) :=
  k23_val_snoc_none _ _ _ _ (by simp [ret70Ev, k23H_half3, Event.bump?])

/-- Round 91 F. The program state of a CTA 0 thread after its `DD:70` arrival. -/
def K23HAt70 (N E C A T r tx : Nat) (pc : Except String Cursor) : Prop :=
  (tx < N → ∃ m m' σ₂ σ₃ x, pc = .ok (q70lt (factFrame N E C A T r tx m none) m' σ₂ σ₃ x)) ∧
  (N ≤ tx → ∃ m m' σ'', pc = .ok (q70ge (factFrame N E C A T r tx m none) m' σ''))

/-- Round 91 F. The program state of a CTA 0 thread after its `DD:70` return, before patched `71`. -/
def K23HAt71 (N E C A T r tx : Nat) (pc : Except String Cursor) : Prop :=
  (tx < N → ∃ m m' σ₂ σ₃ x σ₄, pc = .ok (q71lt (factFrame N E C A T r tx m none) m' σ₂ σ₃ x σ₄)) ∧
  (N ≤ tx → ∃ m m' σ'' σ₄, pc = .ok (q71ge (factFrame N E C A T r tx m none) m' σ'' σ₄))

/-- CANDIDATE (round 91 F). **C2 at every size.** From a configuration of a run where every CTA 0
thread is ready after its `DD:70` arrival and the rendezvous counter counts at least `2 · 128 N`,
for every list `ys` of distinct CTA 0 threads, the run continues through the `DD:70` return of each
thread of `ys`: each is then ready before patched `71`, every other thread is unchanged, the counter
is unchanged, and every global `barrier_signal` cell is kept. -/
theorem genK23H_c2_phase (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σ : DistState}
    {sched₀ : Schedule} {c₀ : Config (Except String Cursor)}
    (run₀ : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched₀ c₀)
    (h70 : ∀ x ∈ k23G0All N, ∃ pc, c₀.pc (genAgent x.1 0 x.2) = some (.ready pc) ∧ K23HAt70 N E C A T x.1 x.2 pc)
    (hcnt : 2 * (128 * N) ≤ Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (BlocksCut.counter 0)) :
    ∀ ys : List (Nat × Nat), ys.Nodup → (∀ y ∈ ys, y ∈ k23G0All N) →
    ∃ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c ∧
      Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (BlocksCut.counter 0) =
        Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (BlocksCut.counter 0) ∧
      (∀ y ∈ ys, ∃ pc, c.pc (genAgent y.1 0 y.2) = some (.ready pc) ∧ K23HAt71 N E C A T y.1 y.2 pc) ∧
      (∀ b, (∀ y ∈ ys, b ≠ genAgent y.1 0 y.2) → c.pc b = c₀.pc b) ∧
      ∀ q, ¬ QB q → c.mem.cell q = c₀.mem.cell q
  | [], _, _ => ⟨sched₀, c₀, run₀, rfl, fun _ h => absurd h List.not_mem_nil, fun _ _ => rfl, fun _ _ => rfl⟩
  | y :: ys, hd, hall => by
    obtain ⟨hyn, hd'⟩ := List.nodup_cons.1 hd
    obtain ⟨sched, c, run, hv, hq, ho, hm⟩ :=
      genK23H_c2_phase plan env σ₀ hN run₀ h70 hcnt ys hd' (fun z hz => hall z (List.mem_cons_of_mem _ hz))
    obtain ⟨r, tx⟩ := y
    have hyA := hall _ List.mem_cons_self
    obtain ⟨hr, htx⟩ := mem_k23G0All.1 hyA
    have hne : ∀ z : Nat × Nat, z ≠ (r, tx) → genAgent z.1 0 z.2 ≠ genAgent r 0 tx := fun z hz he => by
      obtain ⟨e1, -, e3⟩ := genAgent_inj he
      exact hz (Prod.ext e1 e3)
    obtain ⟨pc, hpc0, hlt, hge⟩ := h70 _ hyA
    have hpc : c.pc (genAgent r 0 tx) = some (.ready pc) := by
      rw [ho _ (fun z hz he => hne z (fun h => hyn (h ▸ hz)) he.symm)]; exact hpc0
    have hc : 2 * (128 * N) ≤ Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace
        (BlocksCut.counter 0) := by rw [hv]; exact hcnt
    have key : ∃ sched' c', Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched' c' ∧
        c'.trace = c.trace ++ [((ret70Ev N r tx).actor, (ret70Ev N r tx).event)] ∧
        (∃ pc', c'.pc (genAgent r 0 tx) = some (.ready pc') ∧ K23HAt71 N E C A T r tx pc') ∧
        (∀ b, b ≠ genAgent r 0 tx → c'.pc b = c.pc b) ∧ (∀ q, ¬ QB q → c'.mem.cell q = c.mem.cell q) := by
      by_cases hl : tx < N
      · obtain ⟨m, m', σ₂, σ₃, x, rfl⟩ := hlt hl
        obtain ⟨sched', c', run', ht', ⟨pc', hp', σ₄, rfl⟩, ho', hm'⟩ := genK23H_c2_one plan env σ₀ hN hr htx
          (genK23H_walkR_lt plan env σ₀ hr htx m m' σ₂ σ₃ x) run hpc hc
        exact ⟨sched', c', run', ht', ⟨_, hp', fun _ => ⟨m, m', σ₂, σ₃, x, σ₄, rfl⟩, fun h => absurd h (by omega)⟩, ho', hm'⟩
      · obtain ⟨m, m', σ'', rfl⟩ := hge (by omega)
        obtain ⟨sched', c', run', ht', ⟨pc', hp', σ₄, rfl⟩, ho', hm'⟩ := genK23H_c2_one plan env σ₀ hN hr htx
          (genK23H_walkR_ge plan env σ₀ hr htx m m' σ'') run hpc hc
        exact ⟨sched', c', run', ht', ⟨_, hp', fun h => absurd h hl, fun _ => ⟨m, m', σ'', σ₄, rfl⟩⟩, ho', hm'⟩
    obtain ⟨sched', c', run', ht', hp', ho', hm'⟩ := key
    refine ⟨sched', c', run', by rw [ht', k23H_val_R70, hv], ?_, ?_, fun q hq => (hm' q hq).trans (hm q hq)⟩
    · intro z hz
      rcases List.mem_cons.1 hz with rfl | hz
      · exact hp'
      · rw [ho' _ (hne z (fun h => hyn (h ▸ hz)))]; exact hq z hz
    · intro b hb'
      rw [ho' b (hb' _ List.mem_cons_self)]
      exact ho b (fun z hz => hb' z (List.mem_cons_of_mem _ hz))

/-! ## The schedule through CTA 0's `DD:70` return -/

/-- CANDIDATE (round 91 F). **The schedule through CTA 0's `DD:70` return, at every size.** Under
the premises of `genK23G_to61`, `K23SymmUsed` and `K23WordInitCounting`, there is a run from `σ` in
which every thread of every CTA `bx ≥ 1` has finished, every CTA 0 thread of every rank has passed
its `DD:70` return (it is ready before patched `71`), the rendezvous counter counts `2 · 128 N`, and
word `t` of rank `d` (`d, t < N`) holds `nat (n + 1)` where `nat n` is its content in `σ`, if
`d < 128` (thread `(t, d)` released it once), and `nat n` otherwise. -/
theorem genK23H_to70 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hσ : σ₀.numRanks = N)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hTC : T + C + 32 < 2^31) (hsym : K23SymmUsed env)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState} (hR : K23Range N E A B σ)
    (hWI : K23WordInitCounting N σ)
    (hb : ∀ r bx, r < N → 1 ≤ bx → bx < N + 1 → ∀ j < T, ∃ b, (σ.cell (itrAddr N r j (bx - 1))).readAs .bool = some b)
    (hx : ∀ r bx tx, r < N → 1 ≤ bx → bx < N + 1 → tx < 128 → ∀ k, ∃ z, (σ.cell (exA r bx tx k)).readAs .int = some z)
    (hX : ∀ r bx, r < N → 1 ≤ bx → bx < N + 1 → K23ExchCounts C T r bx σ) :
    ∃ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c ∧
      (∀ r bx tx, r < N → 1 ≤ bx → bx < N + 1 → tx < 128 → c.pc (genAgent r bx tx) = none) ∧
      (∀ r tx, r < N → tx < 128 → ∃ pc, c.pc (genAgent r 0 tx) = some (.ready pc) ∧ K23HAt71 N E C A T r tx pc) ∧
      Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (BlocksCut.counter 0) = 2 * (128 * N) ∧
      ∀ d t n, d < N → t < N → σ.cell (k23HW d t) = .of .nat n →
        c.mem.cell (k23HW d t) = .of .nat (if d < 128 then n + 1 else n) := by
  obtain ⟨sched₀, c₀, run₀, hfin, hq0, hm0, hv0⟩ := genK23H_to61 plan env σ₀ hN hS hσ hP hNE hTC hro hR hb hx hX
  obtain ⟨sched₁, c₁, run₁, hv₁, hlt₁, hge₁, -, ho₁, hw₁⟩ :=
    genK23H_c1_phase plan env σ₀ hS hσ hNE hsym hR hWI run₀ hq0 (fun d t _ _ => hm0 _ (k23HW_QB d t))
      (k23G0All N) (k23G0All_nodup N) (fun x hx => hx)
  have hlen : (k23G0All N).length = 128 * N := by simp [k23G0All, List.length_product, Nat.mul_comm]
  have hv1 : Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₁.trace (BlocksCut.counter 0) =
      2 * (128 * N) := by rw [hv₁, hv0, hlen]; ring
  have h70 : ∀ x ∈ k23G0All N, ∃ pc, c₁.pc (genAgent x.1 0 x.2) = some (.ready pc) ∧ K23HAt70 N E C A T x.1 x.2 pc := by
    intro x hx
    by_cases hl : x.2 < N
    · obtain ⟨m, m', σ₂, σ₃, y, h⟩ := hlt₁ x hx hl
      exact ⟨_, h, fun _ => ⟨m, m', σ₂, σ₃, y, rfl⟩, fun h => absurd h (by omega)⟩
    · obtain ⟨m, m', σ'', h⟩ := hge₁ x hx (by omega)
      exact ⟨_, h, fun h => absurd h hl, fun _ => ⟨m, m', σ'', rfl⟩⟩
  obtain ⟨sched₂, c₂, run₂, hv₂, hq₂, ho₂, hm₂⟩ :=
    genK23H_c2_phase plan env σ₀ hN run₁ h70 (le_of_eq hv1.symm) (k23G0All N) (k23G0All_nodup N) (fun x hx => hx)
  refine ⟨sched₂, c₂, run₂, fun r bx tx hr h1 hbx htx => ?_, fun r tx hr htx => hq₂ (r, tx) (mem_k23G0All.2 ⟨hr, htx⟩),
    by rw [hv₂, hv1], fun d t n hd ht hn => ?_⟩
  · have hne : ∀ x ∈ k23G0All N, genAgent r bx tx ≠ genAgent x.1 0 x.2 := fun x _ he => by
      have := (genAgent_inj he).2.1; omega
    rw [ho₂ _ hne, ho₁ _ hne]
    exact hfin r bx tx hr h1 hbx htx
  · rw [hm₂ _ (k23HW_QB d t), hw₁ d t n hd ht hn]
    simp [mem_k23G0All, ht]

#axiomsClean k23H_half3
#axiomsClean genK23H_walkR_lt
#axiomsClean genK23H_walkR_ge
#axiomsClean genK23H_c2_one
#axiomsClean k23H_val_R70
#axiomsClean genK23H_c2_phase
#axiomsClean genK23H_to70
#print axioms genK23H_to70

/-! ## C3: the patched `73` acquire load and the patched `74` `T.sync_threads()` -/

/-- CANDIDATE (round 91 F). **The patched `73` load, `tx < N`, at every size.** In every run from
`σ`, a CTA 0 thread `(r, tx)`, `tx < N`, ready before patched `71`, whose word `barrier_signal[tx]`
on its own rank holds `nat n` with `n < 2^32`, runs its segment and fires the acquire load. The load
returns that cell, `MemCut.loadValue` turns it into the int32 `(BitVec.ofNat 32 n).toInt`, and the
thread is ready at the assignment of `barrier_acq[0]` (`q73`). The trace gains the load, no other
thread moved, and every global `barrier_signal` cell is kept. Premise: `K23SymmUsed`. -/
theorem genK23H_load73 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hsym : K23SymmUsed env) {σ : DistState} {r tx : Nat}
    (hr : r < N) (htx : tx < 128) (hlt : tx < N) {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c)
    {m m' σ₂ σ₃ σ₄ : DistState} {x : Expr.Scalar}
    (hpc : c.pc (genAgent r 0 tx) = some (.ready (.ok (q71lt (factFrame N E C A T r tx m none) m' σ₂ σ₃ x σ₄))))
    {n : Nat} (hn : c.mem.cell (k23HW r tx) = .of .nat n) (hn32 : n < 2^32) :
    ∃ sched' c', Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched' c' ∧
      c'.trace = c.trace ++ [(genAgent r 0 tx, ld72Ev r tx)] ∧
      c'.pc (genAgent r 0 tx) = some (.ready (.ok (q73 N E C T r tx (genLib plan N E C T r 0 tx)
        (factFrame N E C A T r tx m none) m' σ₂ σ₃ x σ₄ c.mem (MemCut.literal (BitVec.ofNat 32 n).toInt)))) ∧
      (∀ b, b ≠ genAgent r 0 tx → c'.pc b = c.pc b) ∧ (∀ q, ¬ QB q → c'.mem.cell q = c.mem.cell q) := by
  have hnext := genK23_ld72_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt m m' σ₂ σ₃ σ₄ c.mem x
  obtain ⟨c₁, st1, hp1, ht1, -, ho1⟩ := genK23_segment_step plan env σ₀ hN run hr (by omega) htx hpc hnext
  have hm1 : ∀ q, ¬ QB q → c₁.mem.cell q = c.mem.cell q := fun q hq =>
    k23G_seg_frame plan env σ₀ run st1 hpc
      (fun hw => hq (genK23_segQB plan env σ₀ hN _ _ ((run_reach run).1 _ _ hpc) _ q hw))
  have run1 := Run.k23_snoc run st1
  have hf : Fire (genK23Launch plan env σ₀ N E C A T) c₁.toMachine ⟨genAgent r 0 tx, ld72Ev r tx, .noValue⟩
      c₁.mem c₁.pending (some (c₁.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, tx⟩)) :=
    Fire.load (genAgent r 0 tx) ⟨.global r, ⟨"barrier_signal"⟩, tx⟩ (.atomic .sys .acquire)
  obtain ⟨c₂, st2, ht2, hm2, -, hp2, ho2⟩ := genK23_fire1_step plan env σ₀ hN run1 hp1
    (by simp [genAgent, Agent.within]) (k23H_acc plan env σ₀ N E C A T hsym.2.2 _ _ _ _ _) hf
  have hcell : c₁.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, tx⟩ = .of .nat n := (hm1 _ (k23HW_QB r tx)).trans hn
  refine ⟨_, c₂, Run.k23_snoc run1 st2, by rw [ht2, ht1], ?_, fun b hb => (ho2 b hb).trans (ho1 b hb),
    fun q hq => by rw [hm2]; exact hm1 q hq⟩
  rw [hp2, hcell]
  have h0 : (VeriTile.Triton.MemCell.of .nat n).readAs .int = none := rfl
  have hl : MemCut.loadValue (VeriTile.Triton.MemCell.of .nat n) = .ok (MemCut.literal (BitVec.ofNat 32 n).toInt) := by
    simp [MemCut.loadValue, h0]; omega
  simp only [k72, hl]
  rfl

/-- Round 91 F. Patched `74`, `tx < N`: the walk of the arrival after the load. -/
theorem genK23H_walk74_lt (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) {σI : DistState} (m m' σ₂ σ₃ σ₄ σ₅ : DistState)
    (x : Expr.Scalar) {i : Int} (h0 : -2^31 ≤ i) (h1 : i < 2^31) :
    EWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23NTAt σI)
      (fun pc => pc = .ok (q74lt N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx m none)
        m' σ₂ σ₃ x σ₄ σ₅))
      (.ok (q73 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx m none) m' σ₂ σ₃ x σ₄ σ₅
        (MemCut.literal i))) [⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 0, .noValue⟩] := by
  have h := fun σ₆ => genK23_sync74_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx m m' σ₂ σ₃ σ₄ σ₅
    σ₆ x h0 h1
  refine .cons rfl (fun _ h => by simp [half0_eq] at h) (fun σ₆ _ => ⟨_, h σ₆⟩) (fun σ₆ k _ _ hn => ?_)
  cases hn.symm.trans (h σ₆)
  exact .nil rfl

/-- Round 91 F. Patched `71`–`74`, `tx ≥ N`: the walk of the arrival (the load branch is skipped). -/
theorem genK23H_walk74_ge (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hge : N ≤ tx) {σI : DistState} (m m' σ'' σ₄ : DistState) :
    EWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23NTAt σI)
      (fun pc => ∃ σ₅, pc = .ok (q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx m none)
        m' σ'' σ₄ σ₅))
      (.ok (q71ge (factFrame N E C A T r tx m none) m' σ'' σ₄)) [⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 0, .noValue⟩] := by
  have h := fun σ₅ => genK23_sync74_arrive_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hge m m' σ'' σ₄ σ₅
  refine .cons rfl (fun _ h => by simp [half0_eq] at h) (fun σ₅ _ => ⟨_, h σ₅⟩) (fun σ₅ k _ _ hn => ?_)
  cases hn.symm.trans (h σ₅)
  exact .nil ⟨σ₅, rfl⟩

/-- CANDIDATE (round 91 F). **The patched `74` arrival of one thread, at every size.** In every run
from `σ`, a CTA 0 thread with an arrival walk from its program state fires the arrival
`SyncCut.half ⟨r, [0]⟩ 128 0`; the trace gains it, no other thread moved, every global
`barrier_signal` cell is kept. -/
theorem genK23H_arr74_one (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σ : DistState} {r tx : Nat} (hr : r < N) (htx : tx < 128)
    {Fin : Except String Cursor → Prop} {pc : Except String Cursor}
    (w : EWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23NTAt σ) Fin pc
      [⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 0, .noValue⟩])
    {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c)
    (hpc : c.pc (genAgent r 0 tx) = some (.ready pc)) :
    ∃ sched' c', Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched' c' ∧
      c'.trace = c.trace ++ [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 0)] ∧
      (∃ pc', c'.pc (genAgent r 0 tx) = some (.ready pc') ∧ Fin pc') ∧
      (∀ b, b ≠ genAgent r 0 tx → c'.pc b = c.pc b) ∧ (∀ q, ¬ QB q → c'.mem.cell q = c.mem.cell q) := by
  obtain ⟨sched', c', run', ht', hp', ho', hI'⟩ :=
    genK23H_walk_run plan env σ₀ hN hr (by omega) htx (fun _ _ run => genK23H_ntAt plan env σ₀ hN run)
      (I := fun _ _ m => ∀ q, ¬ QB q → m.cell q = c.mem.cell q)
      (fun _ pc _ m m' hreach hI hfr q hq =>
        (hfr q (fun hw => hq (genK23_segQB plan env σ₀ hN _ _ hreach _ q hw))).trans (hI q hq))
      w
      (fun x rest hsuf => by
        obtain ⟨rfl, rfl⟩ := k23H_suffix1 hsuf
        refine ⟨by rw [half0_eq]; simp [Event.AccessibleBy, Event.accesses, Bump.accesses, SyncCut.phaseObject],
          fun s hI => ?_⟩
        have hf : Fire (genK23Launch plan env σ₀ N E C A T) s
            ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 0, .noValue⟩ _ _ _ :=
          Fire.bump (l := genK23Launch plan env σ₀ N E C A T) (s := s) (genAgent r 0 tx) _
            (Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount s.trace (c114 r 0)) (fun _ => rfl)
        exact ⟨_, _, _, hf, fun q hq => by rw [Fire.cell_frame hf (k23F_half0_noWrite r 0 q)]; exact hI q hq⟩)
      run hpc (fun _ _ => rfl)
  exact ⟨sched', c', run', ht', hp', ho', hI'⟩

/-- CANDIDATE (round 91 F). **The patched `74` return of one thread, at every size (the wait
fires).** As `genK23H_arr74_one`, for the return `SyncCut.half ⟨r, [0]⟩ 128 1`, at a configuration
where CTA `(r, 0)`'s phase object counts at least `128`. -/
theorem genK23H_ret74_one (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σ : DistState} {r tx : Nat} (hr : r < N) (htx : tx < 128)
    {Fin : Except String Cursor → Prop} {pc : Except String Cursor}
    (w : EWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23NTAt σ) Fin pc
      [⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 1, .noValue⟩])
    {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c)
    (hpc : c.pc (genAgent r 0 tx) = some (.ready pc))
    (hcnt : 128 ≤ Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (c114 r 0)) :
    ∃ sched' c', Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched' c' ∧
      c'.trace = c.trace ++ [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 1)] ∧
      (∃ pc', c'.pc (genAgent r 0 tx) = some (.ready pc') ∧ Fin pc') ∧
      (∀ b, b ≠ genAgent r 0 tx → c'.pc b = c.pc b) ∧ (∀ q, ¬ QB q → c'.mem.cell q = c.mem.cell q) := by
  obtain ⟨sched', c', run', ht', hp', ho', hI'⟩ :=
    genK23H_walk_run plan env σ₀ hN hr (by omega) htx (fun _ _ run => genK23H_ntAt plan env σ₀ hN run)
      (I := fun rest tr m => (rest ≠ [] →
          128 ≤ Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount tr (c114 r 0)) ∧
        ∀ q, ¬ QB q → m.cell q = c.mem.cell q)
      (fun _ pc _ m m' hreach hI hfr => ⟨hI.1, fun q hq =>
        (hfr q (fun hw => hq (genK23_segQB plan env σ₀ hN _ _ hreach _ q hw))).trans (hI.2 q hq)⟩)
      w
      (fun x rest hsuf => by
        obtain ⟨rfl, rfl⟩ := k23H_suffix1 hsuf
        refine ⟨by rw [half1_eq]; simp [Event.AccessibleBy, Event.accesses, SyncCut.phaseObject], fun s hI => ?_⟩
        have hf : Fire (genK23Launch plan env σ₀ N E C A T) s
            ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 1, .noValue⟩ _ _ _ :=
          Fire.wait (l := genK23Launch plan env σ₀ N E C A T) (s := s) (genAgent r 0 tx) (c114 r 0) .ge 128
            (.atomic .cta .acquire) _ rfl (hI.1 (by simp))
        exact ⟨_, _, _, hf, fun h => absurd rfl h, fun q hq => by
          rw [Fire.cell_frame hf (fun h => by rw [half1_eq] at h; simp [Event.writeCells] at h)]; exact hI.2 q hq⟩)
      run hpc ⟨fun _ => hcnt, fun _ _ => rfl⟩
  exact ⟨sched', c', run', ht', hp', ho', hI'.2⟩

#axiomsClean genK23H_load73
#axiomsClean genK23H_walk74_lt
#axiomsClean genK23H_walk74_ge
#axiomsClean genK23H_arr74_one
#axiomsClean genK23H_ret74_one

/-! ## C3 for every CTA 0 thread -/

/-- Round 91 F. Patched `74`, `tx < N`: the walk of the return. -/
theorem genK23H_walkR74_lt (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) {σI : DistState} (m m' σ₂ σ₃ σ₄ σ₅ : DistState)
    (x : Expr.Scalar) :
    EWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23NTAt σI)
      (fun pc => ∃ σ₆, pc = .ok ((Cursor.start ((q74lt N E C T r tx (genLib plan N E C T r 0 tx)
        (factFrame N E C A T r tx m none) m' σ₂ σ₃ x σ₄ σ₅).frame σ₆) ((bx0 Bool.true).drop 6) []).barrierNext sync 1))
      (.ok (q74lt N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx m none) m' σ₂ σ₃ x σ₄ σ₅))
      [⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 1, .noValue⟩] := by
  have h := fun σ₆ => genK23_sync74_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx m m' σ₂ σ₃ σ₄ σ₅
    σ₆ x
  refine .cons rfl (fun _ h => by simp [half1_eq] at h) (fun σ₆ _ => ⟨_, h σ₆⟩) (fun σ₆ k _ _ hn => ?_)
  cases hn.symm.trans (h σ₆)
  exact .nil ⟨σ₆, rfl⟩

/-- Round 91 F. Patched `74`, `tx ≥ N`: the walk of the return. -/
theorem genK23H_walkR74_ge (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) {σI : DistState} (m m' σ'' σ₄ σ₅ : DistState) :
    EWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23NTAt σI)
      (fun pc => ∃ σ₆, pc = .ok ((Cursor.start ((q74ge N E C T r tx (genLib plan N E C T r 0 tx)
        (factFrame N E C A T r tx m none) m' σ'' σ₄ σ₅).frame σ₆) ((bx0 Bool.true).drop 6) []).barrierNext sync 1))
      (.ok (q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx m none) m' σ'' σ₄ σ₅))
      [⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 1, .noValue⟩] := by
  have h := fun σ₆ => genK23_sync74_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx m m' σ'' σ₄ σ₅ σ₆
  refine .cons rfl (fun _ h => by simp [half1_eq] at h) (fun σ₆ _ => ⟨_, h σ₆⟩) (fun σ₆ k _ _ hn => ?_)
  cases hn.symm.trans (h σ₆)
  exact .nil ⟨σ₆, rfl⟩

/-- Round 91 F. The program state of a CTA 0 thread after its patched `74` arrival. -/
def K23HAt74A (N E C A T r tx : Nat) (plan : Ops.FillPlan) (pc : Except String Cursor) : Prop :=
  (tx < N → ∃ m m' σ₂ σ₃ x σ₄ σ₅, pc = .ok (q74lt N E C T r tx (genLib plan N E C T r 0 tx)
    (factFrame N E C A T r tx m none) m' σ₂ σ₃ x σ₄ σ₅)) ∧
  (N ≤ tx → ∃ m m' σ'' σ₄ σ₅, pc = .ok (q74ge N E C T r tx (genLib plan N E C T r 0 tx)
    (factFrame N E C A T r tx m none) m' σ'' σ₄ σ₅))

/-- Round 91 F. The program state of a CTA 0 thread after its patched `74` return, before `DD:73`. -/
def K23HAt74 (N E C A T r tx : Nat) (plan : Ops.FillPlan) (pc : Except String Cursor) : Prop :=
  (tx < N → ∃ m m' σ₂ σ₃ x σ₄ σ₅ σ₆, pc = .ok ((Cursor.start ((q74lt N E C T r tx (genLib plan N E C T r 0 tx)
    (factFrame N E C A T r tx m none) m' σ₂ σ₃ x σ₄ σ₅).frame σ₆) ((bx0 Bool.true).drop 6) []).barrierNext sync 1)) ∧
  (N ≤ tx → ∃ m m' σ'' σ₄ σ₅ σ₆, pc = .ok ((Cursor.start ((q74ge N E C T r tx (genLib plan N E C T r 0 tx)
    (factFrame N E C A T r tx m none) m' σ'' σ₄ σ₅).frame σ₆) ((bx0 Bool.true).drop 6) []).barrierNext sync 1))

theorem k23H_val_A74 (init : Counter → Nat) (tr : Trace) (r r' tx : Nat) :
    Counter.value init (tr ++ [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 0)]) (c114 r' 0) =
      Counter.value init tr (c114 r' 0) + (if r = r' then 1 else 0) := by
  by_cases h : r = r'
  · subst h; simp [Counter.value, List.foldl_append, half0_eq, Event.bump?]; rfl
  · rw [if_neg h, Nat.add_zero]
    apply k23H_val_quiet
    intro y hy b hb
    simp only [List.mem_singleton] at hy
    subst hy
    simp [half0_eq, Event.bump?] at hb
    subst hb
    simp [SyncCut.phaseObject, h]

theorem k23H_count0 {N r : Nat} (hr : r < N) : 128 ≤ (k23G0All N).countP (fun z => decide (z.1 = r)) := by
  rw [List.countP_eq_length_filter]
  have hsub : ((List.range 128).map (fun t => (r, t))) ⊆ (k23G0All N).filter (fun z => decide (z.1 = r)) := by
    intro x hx
    obtain ⟨t, ht, rfl⟩ := List.mem_map.1 hx
    rw [List.mem_filter, mem_k23G0All]
    simp only [List.mem_range] at ht
    simp [hr, ht]
  have hnd : ((List.range 128).map (fun t => (r, t))).Nodup :=
    List.Nodup.map (fun a b h => by simpa using h) List.nodup_range
  simpa using (hnd.subperm hsub).length_le

/-- CANDIDATE (round 91 F). **C3, the arrivals, at every size.** From a configuration of a run
where every CTA 0 thread is ready before patched `71` and every word `barrier_signal[tx]` (`tx < N`)
of every rank holds a `nat` below `2^32`, for every list `zs` of distinct CTA 0 threads, the run
continues: each thread of `zs` with `tx < N` fires its patched `73` load (which succeeds), and each
thread of `zs` fires its patched `74` arrival. Each phase object `c114 r 0` gains the number of
threads of `zs` on rank `r`; each thread of `zs` is ready after its arrival; every other thread is
unchanged; every global `barrier_signal` cell is kept. Premise: `K23SymmUsed`. -/
theorem genK23H_c3A_phase (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hsym : K23SymmUsed env) {σ : DistState}
    {sched₀ : Schedule} {c₀ : Config (Except String Cursor)}
    (run₀ : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched₀ c₀)
    (h71 : ∀ x ∈ k23G0All N, ∃ pc, c₀.pc (genAgent x.1 0 x.2) = some (.ready pc) ∧ K23HAt71 N E C A T x.1 x.2 pc)
    (hw : ∀ r tx, r < N → tx < N → ∃ n, c₀.mem.cell (k23HW r tx) = .of .nat n ∧ n < 2^32) :
    ∀ zs : List (Nat × Nat), zs.Nodup → (∀ z ∈ zs, z ∈ k23G0All N) →
    ∃ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c ∧
      (∀ r', Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (c114 r' 0) =
        Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (c114 r' 0) +
          zs.countP (fun z => decide (z.1 = r'))) ∧
      (∀ z ∈ zs, ∃ pc, c.pc (genAgent z.1 0 z.2) = some (.ready pc) ∧ K23HAt74A N E C A T z.1 z.2 plan pc) ∧
      (∀ b, (∀ z ∈ zs, b ≠ genAgent z.1 0 z.2) → c.pc b = c₀.pc b) ∧
      ∀ q, ¬ QB q → c.mem.cell q = c₀.mem.cell q
  | [], _, _ => ⟨sched₀, c₀, run₀, fun _ => by simp, fun _ h => absurd h List.not_mem_nil, fun _ _ => rfl, fun _ _ => rfl⟩
  | z :: zs, hd, hall => by
    obtain ⟨hzn, hd'⟩ := List.nodup_cons.1 hd
    obtain ⟨sched, c, run, hv, hq, ho, hm⟩ :=
      genK23H_c3A_phase plan env σ₀ hN hsym run₀ h71 hw zs hd' (fun y hy => hall y (List.mem_cons_of_mem _ hy))
    obtain ⟨r, tx⟩ := z
    have hzA := hall _ List.mem_cons_self
    obtain ⟨hr, htx⟩ := mem_k23G0All.1 hzA
    have hne : ∀ y : Nat × Nat, y ≠ (r, tx) → genAgent y.1 0 y.2 ≠ genAgent r 0 tx := fun y hy he => by
      obtain ⟨e1, -, e3⟩ := genAgent_inj he
      exact hy (Prod.ext e1 e3)
    obtain ⟨pc, hpc0, hlt, hge⟩ := h71 _ hzA
    have hpc : c.pc (genAgent r 0 tx) = some (.ready pc) := by
      rw [ho _ (fun y hy he => hne y (fun h => hzn (h ▸ hy)) he.symm)]; exact hpc0
    have key : ∃ sched' c', Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched' c' ∧
        (∀ r', Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c'.trace (c114 r' 0) =
          Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (c114 r' 0) + (if r = r' then 1 else 0)) ∧
        (∃ pc', c'.pc (genAgent r 0 tx) = some (.ready pc') ∧ K23HAt74A N E C A T r tx plan pc') ∧
        (∀ b, b ≠ genAgent r 0 tx → c'.pc b = c.pc b) ∧ (∀ q, ¬ QB q → c'.mem.cell q = c.mem.cell q) := by
      by_cases hl : tx < N
      · obtain ⟨m, m', σ₂, σ₃, x, σ₄, rfl⟩ := hlt hl
        obtain ⟨n, hn, hn32⟩ := hw r tx hr hl
        obtain ⟨sched₁, c₁, run₁, ht₁, hp₁, ho₁, hm₁⟩ := genK23H_load73 plan env σ₀ hN hsym hr htx hl run hpc
          ((hm _ (k23HW_QB r tx)).trans hn) hn32
        obtain ⟨h0, h1⟩ := bv32_range (BitVec.ofNat 32 n)
        obtain ⟨sched₂, c₂, run₂, ht₂, ⟨pc₂, hp₂, rfl⟩, ho₂, hm₂⟩ := genK23H_arr74_one plan env σ₀ hN hr htx
          (genK23H_walk74_lt plan env σ₀ hr htx m m' σ₂ σ₃ σ₄ c.mem x h0 h1) run₁ hp₁
        refine ⟨sched₂, c₂, run₂, fun r' => ?_, ⟨_, hp₂, fun _ => ⟨m, m', σ₂, σ₃, x, σ₄, c.mem, rfl⟩,
          fun h => absurd hl (by omega)⟩, fun b hb => (ho₂ b hb).trans (ho₁ b hb),
          fun q hq => (hm₂ q hq).trans (hm₁ q hq)⟩
        rw [ht₂, k23H_val_A74, ht₁, k23_val_snoc_none _ _ _ _ (by simp [ld72Ev, Event.bump?])]
      · obtain ⟨m, m', σ'', σ₄, rfl⟩ := hge (by omega)
        obtain ⟨sched₂, c₂, run₂, ht₂, ⟨pc₂, hp₂, σ₅, rfl⟩, ho₂, hm₂⟩ := genK23H_arr74_one plan env σ₀ hN hr htx
          (genK23H_walk74_ge plan env σ₀ hr htx (by omega) m m' σ'' σ₄) run hpc
        exact ⟨sched₂, c₂, run₂, fun r' => by rw [ht₂, k23H_val_A74],
          ⟨_, hp₂, fun h => absurd h hl, fun _ => ⟨m, m', σ'', σ₄, σ₅, rfl⟩⟩, ho₂, hm₂⟩
    obtain ⟨sched', c', run', hv', hp', ho', hm'⟩ := key
    refine ⟨sched', c', run', fun r' => ?_, ?_, ?_, fun q hq => (hm' q hq).trans (hm q hq)⟩
    · rw [hv', hv, List.countP_cons]
      by_cases h : r = r' <;> simp [h, Nat.add_assoc]
    · intro y hy
      rcases List.mem_cons.1 hy with rfl | hy
      · exact hp'
      · rw [ho' _ (hne y (fun h => hzn (h ▸ hy)))]; exact hq y hy
    · intro b hb'
      rw [ho' b (hb' _ List.mem_cons_self)]
      exact ho b (fun y hy => hb' y (List.mem_cons_of_mem _ hy))

/-- CANDIDATE (round 91 F). **C3, the returns, at every size.** From a configuration of a run where
every CTA 0 thread is ready after its patched `74` arrival and every phase object `c114 r 0`
(`r < N`) counts at least `128`, for every list `ys` of distinct CTA 0 threads, the run continues
through the patched `74` return of each thread of `ys`: each is then ready before `DD:73`, every
other thread is unchanged, and every global `barrier_signal` cell is kept. -/
theorem genK23H_c3B_phase (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σ : DistState}
    {sched₀ : Schedule} {c₀ : Config (Except String Cursor)}
    (run₀ : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched₀ c₀)
    (h74 : ∀ x ∈ k23G0All N, ∃ pc, c₀.pc (genAgent x.1 0 x.2) = some (.ready pc) ∧ K23HAt74A N E C A T x.1 x.2 plan pc)
    (hcnt : ∀ r, r < N → 128 ≤ Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (c114 r 0)) :
    ∀ ys : List (Nat × Nat), ys.Nodup → (∀ y ∈ ys, y ∈ k23G0All N) →
    ∃ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c ∧
      (∀ r', Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (c114 r' 0) =
        Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (c114 r' 0)) ∧
      (∀ y ∈ ys, ∃ pc, c.pc (genAgent y.1 0 y.2) = some (.ready pc) ∧ K23HAt74 N E C A T y.1 y.2 plan pc) ∧
      (∀ b, (∀ y ∈ ys, b ≠ genAgent y.1 0 y.2) → c.pc b = c₀.pc b) ∧
      ∀ q, ¬ QB q → c.mem.cell q = c₀.mem.cell q
  | [], _, _ => ⟨sched₀, c₀, run₀, fun _ => rfl, fun _ h => absurd h List.not_mem_nil, fun _ _ => rfl, fun _ _ => rfl⟩
  | y :: ys, hd, hall => by
    obtain ⟨hyn, hd'⟩ := List.nodup_cons.1 hd
    obtain ⟨sched, c, run, hv, hq, ho, hm⟩ :=
      genK23H_c3B_phase plan env σ₀ hN run₀ h74 hcnt ys hd' (fun z hz => hall z (List.mem_cons_of_mem _ hz))
    obtain ⟨r, tx⟩ := y
    have hyA := hall _ List.mem_cons_self
    obtain ⟨hr, htx⟩ := mem_k23G0All.1 hyA
    have hne : ∀ z : Nat × Nat, z ≠ (r, tx) → genAgent z.1 0 z.2 ≠ genAgent r 0 tx := fun z hz he => by
      obtain ⟨e1, -, e3⟩ := genAgent_inj he
      exact hz (Prod.ext e1 e3)
    obtain ⟨pc, hpc0, hlt, hge⟩ := h74 _ hyA
    have hpc : c.pc (genAgent r 0 tx) = some (.ready pc) := by
      rw [ho _ (fun z hz he => hne z (fun h => hyn (h ▸ hz)) he.symm)]; exact hpc0
    have hc : 128 ≤ Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (c114 r 0) := by
      rw [hv]; exact hcnt r hr
    have key : ∃ sched' c', Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched' c' ∧
        c'.trace = c.trace ++ [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 1)] ∧
        (∃ pc', c'.pc (genAgent r 0 tx) = some (.ready pc') ∧ K23HAt74 N E C A T r tx plan pc') ∧
        (∀ b, b ≠ genAgent r 0 tx → c'.pc b = c.pc b) ∧ (∀ q, ¬ QB q → c'.mem.cell q = c.mem.cell q) := by
      by_cases hl : tx < N
      · obtain ⟨m, m', σ₂, σ₃, x, σ₄, σ₅, rfl⟩ := hlt hl
        obtain ⟨sched', c', run', ht', ⟨pc', hp', σ₆, rfl⟩, ho', hm'⟩ := genK23H_ret74_one plan env σ₀ hN hr htx
          (genK23H_walkR74_lt plan env σ₀ hr htx m m' σ₂ σ₃ σ₄ σ₅ x) run hpc hc
        exact ⟨sched', c', run', ht', ⟨_, hp', fun _ => ⟨m, m', σ₂, σ₃, x, σ₄, σ₅, σ₆, rfl⟩,
          fun h => absurd h (by omega)⟩, ho', hm'⟩
      · obtain ⟨m, m', σ'', σ₄, σ₅, rfl⟩ := hge (by omega)
        obtain ⟨sched', c', run', ht', ⟨pc', hp', σ₆, rfl⟩, ho', hm'⟩ := genK23H_ret74_one plan env σ₀ hN hr htx
          (genK23H_walkR74_ge plan env σ₀ hr htx m m' σ'' σ₄ σ₅) run hpc hc
        exact ⟨sched', c', run', ht', ⟨_, hp', fun h => absurd h hl, fun _ => ⟨m, m', σ'', σ₄, σ₅, σ₆, rfl⟩⟩, ho', hm'⟩
    obtain ⟨sched', c', run', ht', hp', ho', hm'⟩ := key
    refine ⟨sched', c', run', fun r' => ?_, ?_, ?_, fun q hq => (hm' q hq).trans (hm q hq)⟩
    · rw [ht', k23_val_snoc_none _ _ _ _ (by simp [half1_eq, Event.bump?]), hv]
    · intro z hz
      rcases List.mem_cons.1 hz with rfl | hz
      · exact hp'
      · rw [ho' _ (hne z (fun h => hyn (h ▸ hz)))]; exact hq z hz
    · intro b hb'
      rw [ho' b (hb' _ List.mem_cons_self)]
      exact ho b (fun z hz => hb' z (List.mem_cons_of_mem _ hz))

/-- CANDIDATE (round 91 F). **The schedule through CTA 0's patched `74` return, at every size.**
Under the premises of `genK23G_to61`, `K23SymmUsed` and `K23WordInit`, there is a run from `σ` in
which every thread of every CTA `bx ≥ 1` has finished, every CTA 0 thread of every rank has fired
its patched `73` load (when `tx < N`; the load succeeds) and passed its patched `74`
`T.sync_threads()` (it is ready before `DD:73`), and word `t` of rank `d` (`d, t < N`) holds
`nat (n + 1)` where `nat n` is its content in `σ`, if `d < 128`, and `nat n` otherwise. -/
theorem genK23H_to74 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hσ : σ₀.numRanks = N)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hTC : T + C + 32 < 2^31) (hsym : K23SymmUsed env)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState} (hR : K23Range N E A B σ)
    (hWI : K23WordInit N σ)
    (hb : ∀ r bx, r < N → 1 ≤ bx → bx < N + 1 → ∀ j < T, ∃ b, (σ.cell (itrAddr N r j (bx - 1))).readAs .bool = some b)
    (hx : ∀ r bx tx, r < N → 1 ≤ bx → bx < N + 1 → tx < 128 → ∀ k, ∃ z, (σ.cell (exA r bx tx k)).readAs .int = some z)
    (hX : ∀ r bx, r < N → 1 ≤ bx → bx < N + 1 → K23ExchCounts C T r bx σ) :
    ∃ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c ∧
      (∀ r bx tx, r < N → 1 ≤ bx → bx < N + 1 → tx < 128 → c.pc (genAgent r bx tx) = none) ∧
      (∀ r tx, r < N → tx < 128 → ∃ pc, c.pc (genAgent r 0 tx) = some (.ready pc) ∧ K23HAt74 N E C A T r tx plan pc) ∧
      ∀ d t n, d < N → t < N → σ.cell (k23HW d t) = .of .nat n →
        c.mem.cell (k23HW d t) = .of .nat (if d < 128 then n + 1 else n) := by
  obtain ⟨sched₀, c₀, run₀, hfin, h71, -, hw₀⟩ :=
    genK23H_to70 plan env σ₀ hN hS hσ hP hNE hTC hsym hro hR hWI.1 hb hx hX
  have hw : ∀ r tx, r < N → tx < N → ∃ n, c₀.mem.cell (k23HW r tx) = .of .nat n ∧ n < 2^32 := by
    intro r tx hr hl
    obtain ⟨n, hn⟩ := hWI.1 r tx hr hl
    have hb2 := hWI.2 r tx n hr hl hn
    refine ⟨if r < 128 then n + 1 else n, hw₀ r tx n hr hl hn, ?_⟩
    split
    · exact lt_of_le_of_lt (Nat.succ_le_of_lt hb2) (by norm_num)
    · exact lt_trans hb2 (by norm_num)
  obtain ⟨sched₁, c₁, run₁, hv₁, h74, ho₁, hm₁⟩ := genK23H_c3A_phase plan env σ₀ hN hsym run₀
    (fun x hx => h71 x.1 x.2 (mem_k23G0All.1 hx).1 (mem_k23G0All.1 hx).2) hw
    (k23G0All N) (k23G0All_nodup N) (fun x hx => hx)
  obtain ⟨sched₂, c₂, run₂, -, hq₂, ho₂, hm₂⟩ := genK23H_c3B_phase plan env σ₀ hN run₁ h74
    (fun r hr => by rw [hv₁ r]; exact le_add_left (k23H_count0 hr)) (k23G0All N) (k23G0All_nodup N) (fun x hx => hx)
  refine ⟨sched₂, c₂, run₂, fun r bx tx hr h1 hbx htx => ?_, fun r tx hr htx => hq₂ (r, tx) (mem_k23G0All.2 ⟨hr, htx⟩),
    fun d t n hd ht hn => by rw [hm₂ _ (k23HW_QB d t), hm₁ _ (k23HW_QB d t)]; exact hw₀ d t n hd ht hn⟩
  have hne : ∀ x ∈ k23G0All N, genAgent r bx tx ≠ genAgent x.1 0 x.2 := fun x _ he => by
    have := (genAgent_inj he).2.1; omega
  rw [ho₂ _ hne, ho₁ _ hne]
  exact hfin r bx tx hr h1 hbx htx

#axiomsClean genK23H_walkR74_lt
#axiomsClean genK23H_walkR74_ge
#axiomsClean k23H_val_A74
#axiomsClean k23H_count0
#axiomsClean genK23H_c3A_phase
#axiomsClean genK23H_c3B_phase
#axiomsClean genK23H_to74
#print axioms genK23H_to74

end VeriTile.Bench.DeepEP.GeneratedK23
