import bench.tilelang.deepep_v1.GeneratedK23Complete2

/-! # #2597 K23, round 91 F: CTA 0 from `DD:65` through the `DD:70` return, at every size

UNSIGNED, CANDIDATE, NO CLAIM. It states no ledger result, changes no signed statement and no
frozen definition, and changes no earlier statement: every declaration here is new.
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

end VeriTile.Bench.DeepEP.GeneratedK23
