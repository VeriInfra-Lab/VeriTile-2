import bench.tilelang.deepep_v1.GeneratedK23Complete3

/-! # #2597 K23, round 92 F: CTA 0 from `DD:73` to the finish, and a completing schedule

UNSIGNED, CANDIDATE, NO CLAIM. It states no ledger result, changes no signed statement and no
frozen definition, and changes no earlier statement: every declaration here is new.
-/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap

/-! ## Events and counters -/

theorem k23J_sh_even (c : Cta) {k : Nat} (hk : k % 2 = 0) : SyncCut.half c 128 k = SyncCut.half c 128 0 := by
  simp [SyncCut.half, hk]

theorem k23J_sh_odd (r : Nat) {k : Nat} (hk : k % 2 = 1) :
    SyncCut.half ⟨r, [0]⟩ 128 k = .wait (c114 r 0) .ge ((k / 2 + 1) * 128) (.atomic .cta .acquire) := by
  simp [SyncCut.half, hk]

theorem k23J_bh4 (N : Nat) : BlocksCut.half Bool.true 0 (128 * N) 4 = BlocksCut.half Bool.true 0 (128 * N) 2 := by
  simp [BlocksCut.half]

theorem k23J_bh5 (N : Nat) :
    BlocksCut.half Bool.true 0 (128 * N) 5 = .wait (BlocksCut.counter 0) .ge (3 * (128 * N)) .plain := by
  simp [BlocksCut.half]

/-- Round 92 F. A CTA 0 `T.sync_threads()` half moves no counter but `c114 r 0`. -/
theorem k23J_val_sync (init : Counter → Nat) (tr : Trace) (a : Agent) (r k : Nat) {c : Counter}
    (hc : c ≠ c114 r 0) :
    Counter.value init (tr ++ [(a, SyncCut.half ⟨r, [0]⟩ 128 k)]) c = Counter.value init tr c := by
  apply k23H_val_quiet
  intro y hy b hb
  simp only [List.mem_singleton] at hy
  subst hy
  by_cases h : k % 2 = 0
  · rw [k23J_sh_even _ h, half0_eq] at hb
    simp only [Event.bump?, Option.some.injEq] at hb
    subst hb
    exact fun e => hc e.symm
  · rw [k23J_sh_odd r (by omega)] at hb
    simp [Event.bump?] at hb

/-- Round 92 F. A `DD:70`/`DD:99` half moves no counter but the rendezvous counter. -/
theorem k23J_val_blocks (init : Counter → Nat) (tr : Trace) (a : Agent) (N k : Nat) {c : Counter}
    (hc : c ≠ BlocksCut.counter 0) :
    Counter.value init (tr ++ [(a, BlocksCut.half Bool.true 0 (128 * N) k)]) c = Counter.value init tr c := by
  apply k23H_val_quiet
  intro y hy b hb
  simp only [List.mem_singleton] at hy
  subst hy
  unfold BlocksCut.half at hb
  split at hb
  · simp only [Event.bump?, Option.some.injEq] at hb
    subst hb
    exact fun e => hc e.symm
  · simp [Event.bump?] at hb

/-- Round 92 F. A word release moves no rendezvous or phase counter. -/
theorem k23J_val_rel (init : Counter → Nat) (tr : Trace) (N r tx : Nat) {c : Counter}
    (hc : ∀ p, c ≠ .word p) :
    Counter.value init (tr ++ [((k23HRel N r tx).actor, (k23HRel N r tx).event)]) c = Counter.value init tr c := by
  apply k23H_val_quiet
  intro y hy b hb
  simp only [List.mem_singleton] at hy
  subst hy
  simp only [k23HRel, BlocksCut.wordRelease, Event.bump?, Option.some.injEq] at hb
  subst hb
  exact fun e => hc _ e.symm

#axiomsClean k23J_sh_even
#axiomsClean k23J_sh_odd
#axiomsClean k23J_bh4
#axiomsClean k23J_bh5
#axiomsClean k23J_val_sync
#axiomsClean k23J_val_blocks
#axiomsClean k23J_val_rel

/-! ## One emission at a time, under any memory premise that holds along the runs -/

/-- CANDIDATE (round 92 F). **A CTA 0 `T.sync_threads()` arrival fires** at an even phase `k`
(the same event as phase `0`), under any walk premise `G` that holds at every run memory. -/
theorem genK23J_sarr (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σ : DistState} {G : DistState → Prop}
    (hG : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      G c.mem)
    {r tx k : Nat} (hr : r < N) (htx : tx < 128) (hk : k % 2 = 0)
    {Fin : Except String Cursor → Prop} {pc : Except String Cursor}
    (w : EWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G Fin pc
      [⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 k, .noValue⟩])
    {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c)
    (hpc : c.pc (genAgent r 0 tx) = some (.ready pc)) :
    ∃ sched' c', Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched' c' ∧
      c'.trace = c.trace ++ [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 0)] ∧
      (∃ pc', c'.pc (genAgent r 0 tx) = some (.ready pc') ∧ Fin pc') ∧
      (∀ b, b ≠ genAgent r 0 tx → c'.pc b = c.pc b) ∧ (∀ q, ¬ QB q → c'.mem.cell q = c.mem.cell q) := by
  rw [k23J_sh_even _ hk] at w
  obtain ⟨sched', c', run', ht', hp', ho', hI'⟩ :=
    genK23H_walk_run plan env σ₀ hN hr (by omega) htx hG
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

/-- CANDIDATE (round 92 F). **A CTA 0 `T.sync_threads()` return fires** at an odd phase `k`, at a
configuration where `c114 r 0` counts at least `(k / 2 + 1) · 128`. -/
theorem genK23J_sret (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σ : DistState} {G : DistState → Prop}
    (hG : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      G c.mem)
    {r tx k : Nat} (hr : r < N) (htx : tx < 128) (hk : k % 2 = 1)
    {Fin : Except String Cursor → Prop} {pc : Except String Cursor}
    (w : EWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G Fin pc
      [⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 k, .noValue⟩])
    {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c)
    (hpc : c.pc (genAgent r 0 tx) = some (.ready pc))
    (hcnt : (k / 2 + 1) * 128 ≤ Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (c114 r 0)) :
    ∃ sched' c', Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched' c' ∧
      c'.trace = c.trace ++ [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 k)] ∧
      (∃ pc', c'.pc (genAgent r 0 tx) = some (.ready pc') ∧ Fin pc') ∧
      (∀ b, b ≠ genAgent r 0 tx → c'.pc b = c.pc b) ∧ (∀ q, ¬ QB q → c'.mem.cell q = c.mem.cell q) := by
  rw [k23J_sh_odd r hk] at w ⊢
  obtain ⟨sched', c', run', ht', hp', ho', hI'⟩ :=
    genK23H_walk_run plan env σ₀ hN hr (by omega) htx hG
      (I := fun rest tr m => (rest ≠ [] →
          (k / 2 + 1) * 128 ≤ Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount tr (c114 r 0)) ∧
        ∀ q, ¬ QB q → m.cell q = c.mem.cell q)
      (fun _ pc _ m m' hreach hI hfr => ⟨hI.1, fun q hq =>
        (hfr q (fun hw => hq (genK23_segQB plan env σ₀ hN _ _ hreach _ q hw))).trans (hI.2 q hq)⟩)
      w
      (fun x rest hsuf => by
        obtain ⟨rfl, rfl⟩ := k23H_suffix1 hsuf
        refine ⟨by simp [Event.AccessibleBy, Event.accesses, SyncCut.phaseObject], fun s hI => ?_⟩
        have hf : Fire (genK23Launch plan env σ₀ N E C A T) s
            ⟨genAgent r 0 tx, .wait (c114 r 0) .ge ((k / 2 + 1) * 128) (.atomic .cta .acquire), .noValue⟩ _ _ _ :=
          Fire.wait (l := genK23Launch plan env σ₀ N E C A T) (s := s) (genAgent r 0 tx) (c114 r 0) .ge
            ((k / 2 + 1) * 128) (.atomic .cta .acquire) _ rfl (hI.1 (by simp))
        exact ⟨_, _, _, hf, fun h => absurd rfl h, fun q hq => by
          rw [Fire.cell_frame hf (fun h => by simp [Event.writeCells] at h)]; exact hI.2 q hq⟩)
      run hpc ⟨fun _ => hcnt, fun _ _ => rfl⟩
  exact ⟨sched', c', run', ht', hp', ho', hI'.2⟩

/-- CANDIDATE (round 92 F). **A `DD:99` arrival fires** (no word release: `tx ≥ N`). -/
theorem genK23J_barr (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σ : DistState} {G : DistState → Prop}
    (hG : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      G c.mem)
    {r tx : Nat} (hr : r < N) (htx : tx < 128)
    {Fin : Except String Cursor → Prop} {pc : Except String Cursor}
    (w : EWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G Fin pc
      [⟨genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 4, .noValue⟩])
    {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c)
    (hpc : c.pc (genAgent r 0 tx) = some (.ready pc)) :
    ∃ sched' c', Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched' c' ∧
      c'.trace = c.trace ++ [((k23HA70 N r tx).actor, (k23HA70 N r tx).event)] ∧
      (∃ pc', c'.pc (genAgent r 0 tx) = some (.ready pc') ∧ Fin pc') ∧
      (∀ b, b ≠ genAgent r 0 tx → c'.pc b = c.pc b) ∧ (∀ q, ¬ QB q → c'.mem.cell q = c.mem.cell q) := by
  rw [k23J_bh4] at w
  obtain ⟨sched', c', run', ht', hp', ho', hI'⟩ :=
    genK23H_walk_run plan env σ₀ hN hr (by omega) htx hG
      (I := fun _ _ m => ∀ q, ¬ QB q → m.cell q = c.mem.cell q)
      (fun _ pc _ m m' hreach hI hfr q hq =>
        (hfr q (fun hw => hq (genK23_segQB plan env σ₀ hN _ _ hreach _ q hw))).trans (hI q hq))
      w
      (fun x rest hsuf => by
        obtain ⟨rfl, rfl⟩ := k23H_suffix1 hsuf
        refine ⟨by simp [BlocksCut.half, Event.AccessibleBy, Event.accesses, Bump.accesses, BlocksCut.counter],
          fun s hI => ?_⟩
        have hf : Fire (genK23Launch plan env σ₀ N E C A T) s
            ⟨genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2, .noValue⟩ _ _ _ :=
          Fire.bump (l := genK23Launch plan env σ₀ N E C A T) (s := s) (genAgent r 0 tx) _ _ (fun _ => rfl)
        exact ⟨_, _, _, hf, fun q hq => by rw [Fire.cell_frame hf (k23G_half_noWrite Bool.true N 2 q)]; exact hI q hq⟩)
      run hpc (fun _ _ => rfl)
  exact ⟨sched', c', run', ht', hp', ho', hI'⟩

/-- CANDIDATE (round 92 F). **The `DD:99` return fires** at a configuration where the rendezvous
counter counts at least `3 · 128 N`. -/
theorem genK23J_bret (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σ : DistState} {G : DistState → Prop}
    (hG : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      G c.mem)
    {r tx : Nat} (hr : r < N) (htx : tx < 128)
    {Fin : Except String Cursor → Prop} {pc : Except String Cursor}
    (w : EWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G Fin pc
      [⟨genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 5, .noValue⟩])
    {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c)
    (hpc : c.pc (genAgent r 0 tx) = some (.ready pc))
    (hcnt : 3 * (128 * N) ≤ Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (BlocksCut.counter 0)) :
    ∃ sched' c', Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched' c' ∧
      c'.trace = c.trace ++ [(genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 5)] ∧
      (∃ pc', c'.pc (genAgent r 0 tx) = some (.ready pc') ∧ Fin pc') ∧
      (∀ b, b ≠ genAgent r 0 tx → c'.pc b = c.pc b) ∧ (∀ q, ¬ QB q → c'.mem.cell q = c.mem.cell q) := by
  rw [k23J_bh5] at w ⊢
  obtain ⟨sched', c', run', ht', hp', ho', hI'⟩ :=
    genK23H_walk_run plan env σ₀ hN hr (by omega) htx hG
      (I := fun rest tr m => (rest ≠ [] →
          3 * (128 * N) ≤ Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount tr (BlocksCut.counter 0)) ∧
        ∀ q, ¬ QB q → m.cell q = c.mem.cell q)
      (fun _ pc _ m m' hreach hI hfr => ⟨hI.1, fun q hq =>
        (hfr q (fun hw => hq (genK23_segQB plan env σ₀ hN _ _ hreach _ q hw))).trans (hI.2 q hq)⟩)
      w
      (fun x rest hsuf => by
        obtain ⟨rfl, rfl⟩ := k23H_suffix1 hsuf
        refine ⟨by simp [Event.AccessibleBy, Event.accesses, BlocksCut.counter], fun s hI => ?_⟩
        have hf : Fire (genK23Launch plan env σ₀ N E C A T) s
            ⟨genAgent r 0 tx, .wait (BlocksCut.counter 0) .ge (3 * (128 * N)) .plain, .noValue⟩ s.mem s.pending none :=
          Fire.wait (l := genK23Launch plan env σ₀ N E C A T) (s := s) (genAgent r 0 tx) (BlocksCut.counter 0) .ge
            (3 * (128 * N)) .plain _ rfl (hI.1 (by simp))
        exact ⟨_, _, _, hf, fun h => absurd rfl h, fun q hq => by
          rw [Fire.cell_frame hf (fun h => by simp [Event.writeCells] at h)]; exact hI.2 q hq⟩)
      run hpc ⟨fun _ => hcnt, fun _ _ => rfl⟩
  exact ⟨sched', c', run', ht', hp', ho', hI'.2⟩

#axiomsClean genK23J_sarr
#axiomsClean genK23J_sret
#axiomsClean genK23J_barr
#axiomsClean genK23J_bret

/-- CANDIDATE (round 92 F). **The `DD:99` word release and arrival of a thread `tx < N` fire.** At
a configuration where word `r` of rank `tx` holds `nat n`, the walk `[release, arrival]` fires: the
word then holds `nat (n + 1)` and every other global `barrier_signal` cell is kept. -/
theorem genK23J_rel99 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hsym : K23SymmUsed env) {σ : DistState} {G : DistState → Prop}
    (hG : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      G c.mem)
    {r tx : Nat} (hr : r < N) (htx : tx < 128)
    {Fin : Except String Cursor → Prop} {pc : Except String Cursor}
    (w : EWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G Fin pc
      [k23HRel N r tx, ⟨genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 4, .noValue⟩])
    {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c)
    (hpc : c.pc (genAgent r 0 tx) = some (.ready pc)) {n : Nat} (hn : c.mem.cell (k23HW tx r) = .of .nat n) :
    ∃ sched' c', Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched' c' ∧
      c'.trace = c.trace ++ [((k23HRel N r tx).actor, (k23HRel N r tx).event), ((k23HA70 N r tx).actor, (k23HA70 N r tx).event)] ∧
      (∃ pc', c'.pc (genAgent r 0 tx) = some (.ready pc') ∧ Fin pc') ∧
      (∀ b, b ≠ genAgent r 0 tx → c'.pc b = c.pc b) ∧
      (∀ q, ¬ QB q → q ≠ k23HW tx r → c'.mem.cell q = c.mem.cell q) ∧ c'.mem.cell (k23HW tx r) = .of .nat (n + 1) := by
  rw [k23J_bh4] at w
  have hf2 : ∀ x rest, (x :: rest) <:+ [k23HRel N r tx, k23HA70 N r tx] →
      x.event.AccessibleBy (genK23Launch plan env σ₀ N E C A T).symm x.actor ∧
      ∀ s : Machine, ((∀ q, ¬ QB q → q ≠ k23HW tx r → s.mem.cell q = c.mem.cell q) ∧
          s.mem.cell (k23HW tx r) = .of .nat (if (x :: rest).length = 2 then n else n + 1)) →
        ∃ mem pend v, Fire (genK23Launch plan env σ₀ N E C A T) s x mem pend v ∧
          ((∀ q, ¬ QB q → q ≠ k23HW tx r → mem.cell q = c.mem.cell q) ∧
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
  obtain ⟨sched₂, c₂, run₂, ht₂, hp₂, ho₂, hI₂⟩ :=
    genK23H_walk_run plan env σ₀ hN hr (by omega) htx hG
      (I := fun rest _ m => (∀ q, ¬ QB q → q ≠ k23HW tx r → m.cell q = c.mem.cell q) ∧
        m.cell (k23HW tx r) = .of .nat (if rest.length = 2 then n else n + 1))
      (fun _ pc _ m m' hreach hI hfr =>
        ⟨fun q hq hqw => (hfr q (fun hw => hq (genK23_segQB plan env σ₀ hN _ _ hreach _ q hw))).trans (hI.1 q hq hqw),
         (hfr _ (fun hw => k23HW_QB tx r (genK23_segQB plan env σ₀ hN _ _ hreach _ _ hw))).trans hI.2⟩)
      w (fun x rest hsuf => hf2 x rest hsuf) run hpc ⟨fun _ _ _ => rfl, by simpa using hn⟩
  exact ⟨sched₂, c₂, run₂, by rw [ht₂]; rfl, hp₂, ho₂, hI₂.1, by simpa using hI₂.2⟩

/-- CANDIDATE (round 92 F). **The patched `105` load, `tx < N`, at every size.** As
`genK23H_load73`, for the second load: a thread ready after its `DD:99` return whose word
`barrier_signal[tx]` on its own rank holds `nat n` with `n < 2^32` fires the load, and it is then
ready at the assignment of `barrier_acq[0]` with the int32 `(BitVec.ofNat 32 n).toInt`. -/
theorem genK23J_load105 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hsym : K23SymmUsed env) {σ : DistState} {r tx : Nat}
    (hr : r < N) (htx : tx < 128) (hlt : tx < N) {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c)
    {x : Cursor} (hx : Names99 N r tx x.names)
    (hpc : c.pc (genAgent r 0 tx) = some (.ready (.ok (r99 x))))
    {n : Nat} (hn : c.mem.cell (k23HW r tx) = .of .nat n) (hn32 : n < 2^32) :
    ∃ sched' c', Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched' c' ∧
      c'.trace = c.trace ++ [(genAgent r 0 tx, ld72Ev r tx)] ∧
      c'.pc (genAgent r 0 tx) = some (.ready (.ok {q105 N E C T r tx (genLib plan N E C T r 0 tx) x c.mem with
        todo := asg73 (MemCut.literal (BitVec.ofNat 32 n).toInt) :: [sync]})) ∧
      (∀ b, b ≠ genAgent r 0 tx → c'.pc b = c.pc b) ∧ (∀ q, ¬ QB q → c'.mem.cell q = c.mem.cell q) := by
  have hnext := genK23_ld105_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt x hx c.mem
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

/-- Round 92 F. After the patched `107` return nothing is left of the branch, so the segment of
the thread runs and keeps the memory. -/
theorem k23J_seg107 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (y : Cursor) (m : DistState) :
    (((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).segment (.ok (e107 N E C T r tx y))).run m =
      some m := by
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx, (program_eq_hides _ _ _ rfl).1]
  rfl

/-- CANDIDATE (round 92 F). **A CTA 0 thread finishes, at every size.** In every run from every
memory, a CTA 0 thread ready after its patched `107` return takes its last segment step and
finishes (`pc = none`): the trace, the memory and every other thread's state are unchanged. -/
theorem genK23J_finish (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit)
    {σ : DistState} {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c)
    {r tx : Nat} (hr : r < N) (htx : tx < 128) {y : Cursor}
    (hpc : c.pc (genAgent r 0 tx) = some (.ready (.ok (e107 N E C T r tx y)))) :
    ∃ c', Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ)
        (sched ++ [.agent (genAgent r 0 tx)]) c' ∧
      c'.pc (genAgent r 0 tx) = none ∧ c'.trace = c.trace ∧ c'.mem = c.mem ∧
      ∀ b, b ≠ genAgent r 0 tx → c'.pc b = c.pc b := by
  have hreach := (run_reach run).1 _ _ hpc
  have hfl := k23_not_inFlight (genK23_noInit_trace plan env σ₀ hN run)
  have st : step (genK23Launch plan env σ₀ N E C A T) c (.agent (genAgent r 0 tx)) _ :=
    .segment hpc rfl (by rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx]; rfl)
      (fun q hq => ⟨genK23_seg_home _ plan env σ₀ hN hr (Nat.succ_pos N) htx hreach c.mem q hq, hfl q⟩)
      (k23J_seg107 plan env σ₀ hr htx y c.mem)
  refine ⟨_, Run.k23_snoc run st, ?_, ?_, rfl, fun b hb => by simp [Function.update_of_ne hb]⟩
  · simp [genK23_finish107 plan env σ₀ hr htx, Next.cursor]
  · simp [Machine.trace, List.filterMap_append, Occurrence.event?]

#axiomsClean genK23J_rel99
#axiomsClean genK23J_load105
#axiomsClean k23J_seg107
#axiomsClean genK23J_finish

/-! ## The walks of a CTA 0 thread from `DD:73` to the finish -/

/-- Round 92 F. What the walks after the patched `74` return read of the cursor `p` before
`DD:73`. -/
structure K23JP (N E C A r tx : Nat) (p : Cursor) : Prop where
  todo : p.todo = (bx0 Bool.true).drop 6
  sig : p.signals = []
  pend : p.pending = none
  term : p.terminal = none
  seg : SegNames N E A r tx p.names
  fi : p.fixed.contains `i = Bool.false
  ph : p.names.lookup SyncCut.phaseName = some (.integer 2)
  n91 : Names91 N C r tx p.names

/-- Round 92 F. Every cursor of `K23HAt74` (91 F) has these facts. -/
theorem k23J_of74 {plan : Ops.FillPlan} {N E C A T r tx : Nat} {p : Cursor}
    (h : K23HAt74 N E C A T r tx plan (.ok p)) : K23JP N E C A r tx p := by
  by_cases hl : tx < N
  · obtain ⟨m, m', σ₂, σ₃, x, σ₄, σ₅, σ₆, he⟩ := h.1 hl
    cases he
    obtain ⟨hs, hi⟩ := segNames_lt plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx)
      m m' σ₂ σ₃ x σ₄ σ₅ σ₆
    exact ⟨rfl, rfl, rfl, rfl, hs, hi, rfl, names91_lt plan m m' σ₂ σ₃ x σ₄ σ₅ σ₆⟩
  · obtain ⟨m, m', σ'', σ₄, σ₅, σ₆, he⟩ := h.2 (by omega)
    cases he
    obtain ⟨hs, hi⟩ := segNames_ge plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx)
      m m' σ'' σ₄ σ₅ σ₆
    exact ⟨rfl, rfl, rfl, rfl, hs, hi, rfl, names91_ge plan m m' σ'' σ₄ σ₅ σ₆⟩

/-- Round 92 F. The cursor `DD:99` is cut on after the word release (`tx < N`) or at once
(`tx ≥ N`). -/
def k23JX (N E C T r tx : Nat) (p : Cursor) : Cursor :=
  if tx < N then (c99 (q88 N E C T r tx p)).wordNext dd70 `barrier_signal 0 else q88 N E C T r tx p

theorem k23J_n99 {N E C A T r tx : Nat} {p : Cursor} (hp : K23JP N E C A r tx p) :
    Names99 N r tx (k23JX N E C T r tx p).names := by
  have h := names99_of (names91_q88 (E := E) (T := T) hp.n91) rfl
  unfold k23JX
  split
  · exact h.skip rfl rfl rfl rfl rfl rfl rfl rfl
  · exact h

/-- Round 92 F. `DD:73`–`DD:87` arrival: the segment `prefix73`, `expert80` runs under `K23SumsInt`. -/
theorem genK23J_walk87A (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hN : N < 2^31) {p : Cursor} (hp : K23JP N E C A r tx p) :
    EWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SumsInt N E A r tx)
      (fun pc => pc = .ok (q87 N E C T r tx p)) (.ok p) [⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2, .noValue⟩] := by
  have h := fun σ hσ => genK23_sync87_arrive plan env σ₀ (C := C) (T := T) hr htx hN p hp.todo hp.sig hp.pend hp.term
    hp.seg hp.fi hp.ph σ hσ
  refine .cons rfl (fun _ h => by simp [SyncCut.half] at h) (fun σ hσ => ⟨_, h σ hσ⟩) (fun σ k _ hσ hn => ?_)
  cases hn.symm.trans (h σ hσ)
  exact .nil rfl

/-- Round 92 F. The `DD:87` return. -/
theorem genK23J_walk87R (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) {G : DistState → Prop} {p : Cursor}
    (hp : K23JP N E C A r tx p) :
    EWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G
      (fun pc => pc = .ok (q88 N E C T r tx p)) (.ok (q87 N E C T r tx p))
      [⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 3, .noValue⟩] := by
  have h := fun σ => genK23_sync87_return plan env σ₀ (C := C) (A := A) (T := T) hr htx p hp.seg σ
  refine .cons rfl (fun _ h => by simp [SyncCut.half] at h) (fun σ _ => ⟨_, h σ⟩) (fun σ k _ _ hn => ?_)
  cases hn.symm.trans (h σ)
  exact .nil rfl

/-- Round 92 F. `DD:91`–`DD:99`, `tx < N`: the copy and clears run (`K23Plan`), then the word
release and the arrival. -/
theorem genK23J_walk99_lt (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hP : K23Plan plan N C)
    {G : DistState → Prop} {p : Cursor} (hp : K23JP N E C A r tx p) :
    EWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G
      (fun pc => pc = .ok (a99 (k23JX N E C T r tx p))) (.ok (q88 N E C T r tx p))
      [k23HRel N r tx, ⟨genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 4, .noValue⟩] := by
  have hL := names91_q88 (E := E) (T := T) hp.n91
  have h1 := genK23_dd99_word plan env σ₀ (E := E) (A := A) (T := T) hr htx hlt hP _ rfl rfl rfl rfl hL
  refine .cons rfl (fun _ h => by simp [k23HRel, BlocksCut.wordRelease] at h) (fun σ _ => ⟨_, h1 σ⟩)
    (fun σ k _ _ hn => ?_)
  cases hn.symm.trans (h1 σ)
  have h2 := genK23_dd99_arrive_lt plan env σ₀ (E := E) (A := A) (T := T) hr htx hlt _ hL
  refine .cons rfl (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, h2 σ⟩) (fun σ k _ _ hn => ?_)
  cases hn.symm.trans (h2 σ)
  exact .nil (by simp [k23JX, hlt])

/-- Round 92 F. `DD:91`–`DD:99`, `tx ≥ N`: the copy and clears run, then the arrival. -/
theorem genK23J_walk99_ge (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hge : N ≤ tx) (hP : K23Plan plan N C)
    {G : DistState → Prop} {p : Cursor} (hp : K23JP N E C A r tx p) :
    EWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G
      (fun pc => pc = .ok (a99 (k23JX N E C T r tx p))) (.ok (q88 N E C T r tx p))
      [⟨genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 4, .noValue⟩] := by
  have hL := names91_q88 (E := E) (T := T) hp.n91
  have h1 := genK23_dd99_arrive_ge plan env σ₀ (E := E) (A := A) (T := T) hr htx hge hP _ rfl rfl rfl rfl hL
  refine .cons rfl (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, h1 σ⟩) (fun σ k _ _ hn => ?_)
  cases hn.symm.trans (h1 σ)
  exact .nil (by simp [k23JX, show ¬ tx < N by omega])

/-- Round 92 F. The `DD:99` return. -/
theorem genK23J_walk99R (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) {G : DistState → Prop} {p : Cursor}
    (hp : K23JP N E C A r tx p) :
    EWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G
      (fun pc => pc = .ok (r99 (k23JX N E C T r tx p))) (.ok (a99 (k23JX N E C T r tx p)))
      [⟨genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 5, .noValue⟩] := by
  have h := genK23_dd99_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx _ (k23J_n99 (T := T) hp)
  refine .cons rfl (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, h σ⟩) (fun σ k _ _ hn => ?_)
  cases hn.symm.trans (h σ)
  exact .nil rfl

/-- Round 92 F. Patched `107`, `tx < N`: the arrival after the `105` load and its assignment. -/
theorem genK23J_walk107A_lt (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) {G : DistState → Prop} {p : Cursor}
    (hp : K23JP N E C A r tx p) (σ : DistState) {i : Int} (h0 : -2^31 ≤ i) (h1 : i < 2^31) :
    EWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G
      (fun pc => pc = .ok ((b104 N E C T r tx (r99 (k23JX N E C T r tx p))).barrierNext sync 4))
      (.ok {q105 N E C T r tx (genLib plan N E C T r 0 tx) (k23JX N E C T r tx p) σ with
        todo := asg73 (MemCut.literal i) :: [sync]})
      [⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 4, .noValue⟩] := by
  have h := fun σ' => genK23_sync107_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx _ (k23J_n99 (T := T) hp)
    σ σ' h0 h1
  refine .cons rfl (fun _ h => by simp [SyncCut.half] at h) (fun σ' _ => ⟨_, h σ'⟩) (fun σ' k _ _ hn => ?_)
  cases hn.symm.trans (h σ')
  exact .nil rfl

/-- Round 92 F. Patched `104`–`107`, `tx ≥ N`: the arrival (the load branch is skipped). -/
theorem genK23J_walk107A_ge (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hge : N ≤ tx) {G : DistState → Prop} {p : Cursor}
    (hp : K23JP N E C A r tx p) :
    EWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G
      (fun pc => pc = .ok ((b104 N E C T r tx (r99 (k23JX N E C T r tx p))).barrierNext sync 4))
      (.ok (r99 (k23JX N E C T r tx p))) [⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 4, .noValue⟩] := by
  have h := genK23_sync107_arrive_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hge _ (k23J_n99 (T := T) hp)
  refine .cons rfl (fun _ h => by simp [SyncCut.half] at h) (fun σ' _ => ⟨_, h σ'⟩) (fun σ' k _ _ hn => ?_)
  cases hn.symm.trans (h σ')
  exact .nil rfl

/-- Round 92 F. The patched `107` return. -/
theorem genK23J_walk107R (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) {G : DistState → Prop} {p : Cursor}
    (hp : K23JP N E C A r tx p) :
    EWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G
      (fun pc => pc = .ok (e107 N E C T r tx (r99 (k23JX N E C T r tx p))))
      (.ok ((b104 N E C T r tx (r99 (k23JX N E C T r tx p))).barrierNext sync 4))
      [⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 5, .noValue⟩] := by
  have h := fun σ' => genK23_sync107_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
    (r99 (k23JX N E C T r tx p)) (names99_rv (k := 5) (names99_rv (k := 4) (k23J_n99 (T := T) hp))).thr σ'
  refine .cons rfl (fun _ h => by simp [SyncCut.half] at h) (fun σ' _ => ⟨_, h σ'⟩) (fun σ' k _ _ hn => ?_)
  cases hn.symm.trans (h σ')
  exact .nil rfl

#axiomsClean k23J_of74
#axiomsClean k23J_n99
#axiomsClean genK23J_walk87A
#axiomsClean genK23J_walk87R
#axiomsClean genK23J_walk99_lt
#axiomsClean genK23J_walk99_ge
#axiomsClean genK23J_walk99R
#axiomsClean genK23J_walk107A_lt
#axiomsClean genK23J_walk107A_ge
#axiomsClean genK23J_walk107R

end VeriTile.Bench.DeepEP.GeneratedK23
