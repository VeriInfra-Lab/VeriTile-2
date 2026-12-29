import bench.tilelang.deepep_v1.GeneratedK23Complete3

/-! # #2597 K23, round 92 F: CTA 0 from `DD:73` to the finish, and a completing schedule

UNSIGNED, CANDIDATE, NO CLAIM. It states no ledger result, changes no signed statement and no
frozen definition, and changes no earlier statement: every declaration here is new.

Round 91 F took every CTA 0 thread through its patched `74` return (`genK23H_to74`). This round
continues CTA 0 to the finish, at every `N`, `E`, `C` and memory, and ends the whole launch.
In the model the run completes at every `N`; for `N > 128` that rests only on the DL-140 reading
of the `T.barrier_blocks` return (per DL-167 the template's word spin would not exit for ranks
`≥ 128`), so the source-faithful range is `N ≤ 128` (see `genK23J_complete`).

- **One emission at a time** (`genK23J_sarr`, `genK23J_sret`, `genK23J_barr`, `genK23J_bret`,
  `genK23J_rel99`, `genK23J_load105`, `genK23J_finish`): 91 F's `genK23H_walk_run` for the
  `T.sync_threads()` halves at every phase, the `DD:99` halves, the `DD:99` word release, the
  patched `105` load and the final segment step, under any walk premise that holds along the runs.
- **The walks** (`genK23J_walk87A` … `genK23J_walk107R`) from the cursor before `DD:73`
  (`K23JP`, which every `K23HAt74` cursor satisfies, `k23J_of74`).
- **A phase combinator** (`genK23J_phase`): a per-thread step that keeps a property `Q` of the
  moved threads gives the phase for every list of distinct CTA 0 threads.
- **C3 again** (`genK23J_c3A`, `genK23J_c3B`): 91 F's phases, now also keeping the rendezvous counter.
- **C4** (`genK23J_c4A`, `genK23J_c4B`): the `DD:73`–`DD:86` segment reads the column cells. At every
  memory of every run they satisfy `K23SumsInt` (round 32's `genK23_hG_range`, closed in round 86
  as `genK23_hG_range_closed`, from `K23Range`), so the segment runs; then the `DD:87` arrival and
  return (each `c114 r 0` reaches `2 · 128`).
- **C5** (`genK23J_c5A` … `genK23J_c5D`): the `DD:91`–`DD:97` segment (`K23Plan`), the `DD:99`
  release (word `nat (n + 1)` to `nat (n + 2)`), arrival and return (the counter reaches `3 · 128 N`),
  the patched `105` load (the word is below `2^32` by `K23WordInitBound`), the patched `107`
  arrival and return (`c114 r 0` reaches `3 · 128`), and the finish.
- **The launch completes** (`genK23J_complete`): under the premises of `genK23H_to74`, there is a
  run from `σ` that ends `Complete`. This is `Completes` without `¬ DataRace`.

Not covered: race freedom (`¬ DataRace`), so neither `Completes` nor
`CanCompleteFromEveryPrefix` is stated.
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

/-! ## From one thread to all CTA 0 threads -/

/-- CANDIDATE (round 92 F). **A phase of CTA 0, from one thread to a list of threads.** Let every
CTA 0 thread satisfy `Pre` at `c₀`, and let `Q zs c` be a property of a configuration after the
threads `zs` have moved. If a thread satisfying `Pre`, not in `zs`, can move at every configuration
of a run satisfying `Q zs` to one satisfying `Q (it :: zs)` where it satisfies `Post`, changing no
other thread, then for every list `zs` of distinct CTA 0 threads there is a run where `Q zs` holds,
every thread of `zs` satisfies `Post`, and no thread outside `zs` moved. -/
theorem genK23J_phase (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) {N E C A T : Nat}
    {σ : DistState} (Pre Post : Nat → Nat → Option (VeriTile.Dist.Cursor (Except String Cursor)) → Prop)
    (Q : List (Nat × Nat) → Config (Except String Cursor) → Prop)
    (hstep : ∀ zs sched c r tx,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      Q zs c → (r, tx) ∉ zs → (r, tx) ∈ k23G0All N → Pre r tx (c.pc (genAgent r 0 tx)) →
      ∃ sched' c', Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched' c' ∧
        Q ((r, tx) :: zs) c' ∧ Post r tx (c'.pc (genAgent r 0 tx)) ∧ ∀ b, b ≠ genAgent r 0 tx → c'.pc b = c.pc b)
    {sched₀ : Schedule} {c₀ : Config (Except String Cursor)}
    (run₀ : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched₀ c₀)
    (hQ : Q [] c₀) (hpre : ∀ x ∈ k23G0All N, Pre x.1 x.2 (c₀.pc (genAgent x.1 0 x.2))) :
    ∀ zs : List (Nat × Nat), zs.Nodup → (∀ z ∈ zs, z ∈ k23G0All N) →
    ∃ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c ∧
      Q zs c ∧ (∀ z ∈ zs, Post z.1 z.2 (c.pc (genAgent z.1 0 z.2))) ∧
      ∀ b, (∀ z ∈ zs, b ≠ genAgent z.1 0 z.2) → c.pc b = c₀.pc b
  | [], _, _ => ⟨sched₀, c₀, run₀, hQ, fun _ h => absurd h List.not_mem_nil, fun _ _ => rfl⟩
  | z :: zs, hd, hall => by
    obtain ⟨hzn, hd'⟩ := List.nodup_cons.1 hd
    obtain ⟨sched, c, run, hq, hpost, ho⟩ := genK23J_phase plan env σ₀ Pre Post Q hstep run₀ hQ hpre zs hd'
      (fun y hy => hall y (List.mem_cons_of_mem _ hy))
    obtain ⟨r, tx⟩ := z
    have hzA := hall _ List.mem_cons_self
    have hne : ∀ y : Nat × Nat, y ≠ (r, tx) → genAgent y.1 0 y.2 ≠ genAgent r 0 tx := fun y hy he => by
      obtain ⟨e1, -, e3⟩ := genAgent_inj he
      exact hy (Prod.ext e1 e3)
    have hp : Pre r tx (c.pc (genAgent r 0 tx)) := by
      rw [ho _ (fun y hy he => hne y (fun h => hzn (h ▸ hy)) he.symm)]; exact hpre _ hzA
    obtain ⟨sched', c', run', hq', hpost', ho'⟩ := hstep zs sched c r tx run hq hzn hzA hp
    refine ⟨sched', c', run', hq', ?_, ?_⟩
    · intro y hy
      rcases List.mem_cons.1 hy with rfl | hy
      · exact hpost'
      · rw [ho' _ (hne y (fun h => hzn (h ▸ hy)))]; exact hpost y hy
    · intro b hb'
      rw [ho' b (hb' _ List.mem_cons_self)]
      exact ho b (fun y hy => hb' y (List.mem_cons_of_mem _ hy))

/-- Round 92 F. A CTA 0 thread is ready at `f p` for a cursor `p` of `K23JP`. -/
def K23JAt (N E C A r tx : Nat) (f : Cursor → Cursor) (o : Option (VeriTile.Dist.Cursor (Except String Cursor))) :
    Prop :=
  ∃ p, K23JP N E C A r tx p ∧ o = some (.ready (.ok (f p)))

theorem k23J_ctr_ph (r : Nat) : BlocksCut.counter 0 ≠ c114 r 0 := by
  simp [BlocksCut.counter, SyncCut.phaseObject]

theorem k23J_ph_ctr (r : Nat) : c114 r 0 ≠ BlocksCut.counter 0 := fun h => k23J_ctr_ph r h.symm

theorem k23J_countP_cons (zs : List (Nat × Nat)) (r tx r' : Nat) :
    ((r, tx) :: zs).countP (fun z => decide (z.1 = r')) = zs.countP (fun z => decide (z.1 = r')) +
      (if r = r' then 1 else 0) := by
  rw [List.countP_cons]; by_cases h : r = r' <;> simp [h]

/-- CANDIDATE (round 92 F). **C3 arrivals with the rendezvous counter** (91 F's
`genK23H_c3A_phase`, which also states that the rendezvous counter does not move). -/
theorem genK23J_c3A (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hsym : K23SymmUsed env) {σ : DistState}
    {sched₀ : Schedule} {c₀ : Config (Except String Cursor)}
    (run₀ : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched₀ c₀)
    (h71 : ∀ x ∈ k23G0All N, ∃ pc, c₀.pc (genAgent x.1 0 x.2) = some (.ready pc) ∧ K23HAt71 N E C A T x.1 x.2 pc)
    (hw : ∀ r tx, r < N → tx < N → ∃ n, c₀.mem.cell (k23HW r tx) = .of .nat n ∧ n < 2^32) :
    ∃ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c ∧
      ((∀ r', Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (c114 r' 0) =
        Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (c114 r' 0) +
          (k23G0All N).countP (fun z => decide (z.1 = r'))) ∧
      Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (BlocksCut.counter 0) =
        Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (BlocksCut.counter 0) ∧
      ∀ q, ¬ QB q → c.mem.cell q = c₀.mem.cell q) ∧
      (∀ z ∈ k23G0All N, ∃ pc, c.pc (genAgent z.1 0 z.2) = some (.ready pc) ∧ K23HAt74A N E C A T z.1 z.2 plan pc) ∧
      ∀ b, (∀ z ∈ k23G0All N, b ≠ genAgent z.1 0 z.2) → c.pc b = c₀.pc b := by
  refine genK23J_phase plan env σ₀ (fun r tx o => ∃ pc, o = some (.ready pc) ∧ K23HAt71 N E C A T r tx pc)
    (fun r tx o => ∃ pc, o = some (.ready pc) ∧ K23HAt74A N E C A T r tx plan pc)
    (fun zs c => (∀ r', Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (c114 r' 0) =
        Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (c114 r' 0) +
          zs.countP (fun z => decide (z.1 = r'))) ∧
      Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (BlocksCut.counter 0) =
        Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (BlocksCut.counter 0) ∧
      ∀ q, ¬ QB q → c.mem.cell q = c₀.mem.cell q) ?_ run₀ ⟨fun _ => by simp, rfl, fun _ _ => rfl⟩
    (fun x hx => let ⟨pc, h1, h2⟩ := h71 x hx; ⟨pc, h1, h2⟩) (k23G0All N) (k23G0All_nodup N) (fun x hx => hx)
  intro zs sched c r tx run hq _ hzA ⟨pc, hpc, hlt, hge⟩
  obtain ⟨hr, htx⟩ := mem_k23G0All.1 hzA
  by_cases hl : tx < N
  · obtain ⟨m, m', σ₂, σ₃, x, σ₄, rfl⟩ := hlt hl
    obtain ⟨n, hn, hn32⟩ := hw r tx hr hl
    obtain ⟨sched₁, c₁, run₁, ht₁, hp₁, ho₁, hm₁⟩ := genK23H_load73 plan env σ₀ hN hsym hr htx hl run hpc
      ((hq.2.2 _ (k23HW_QB r tx)).trans hn) hn32
    obtain ⟨h0, h1⟩ := bv32_range (BitVec.ofNat 32 n)
    obtain ⟨sched₂, c₂, run₂, ht₂, ⟨pc₂, hp₂, rfl⟩, ho₂, hm₂⟩ := genK23H_arr74_one plan env σ₀ hN hr htx
      (genK23H_walk74_lt plan env σ₀ hr htx m m' σ₂ σ₃ σ₄ c.mem x h0 h1) run₁ hp₁
    have hld : ∀ c', Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount
        (c.trace ++ [(genAgent r 0 tx, ld72Ev r tx)]) c' =
        Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace c' :=
      fun c' => k23_val_snoc_none _ _ _ _ (by simp [ld72Ev, Event.bump?])
    refine ⟨sched₂, c₂, run₂, ⟨fun r' => ?_, ?_, fun q hq' => (hm₂ q hq').trans ((hm₁ q hq').trans (hq.2.2 q hq'))⟩,
      ⟨_, hp₂, fun _ => ⟨m, m', σ₂, σ₃, x, σ₄, c.mem, rfl⟩, fun h => absurd hl (by omega)⟩,
      fun b hb => (ho₂ b hb).trans (ho₁ b hb)⟩
    · rw [ht₂, k23H_val_A74, ht₁, hld, hq.1 r', k23J_countP_cons]; dsimp only; omega
    · rw [ht₂, k23J_val_sync _ _ _ r 0 (k23J_ctr_ph r), ht₁, hld, hq.2.1]
  · obtain ⟨m, m', σ'', σ₄, rfl⟩ := hge (by omega)
    obtain ⟨sched₂, c₂, run₂, ht₂, ⟨pc₂, hp₂, σ₅, rfl⟩, ho₂, hm₂⟩ := genK23H_arr74_one plan env σ₀ hN hr htx
      (genK23H_walk74_ge plan env σ₀ hr htx (by omega) m m' σ'' σ₄) run hpc
    refine ⟨sched₂, c₂, run₂, ⟨fun r' => ?_, ?_, fun q hq' => (hm₂ q hq').trans (hq.2.2 q hq')⟩,
      ⟨_, hp₂, fun h => absurd h hl, fun _ => ⟨m, m', σ'', σ₄, σ₅, rfl⟩⟩, ho₂⟩
    · rw [ht₂, k23H_val_A74, hq.1 r', k23J_countP_cons]; dsimp only; omega
    · rw [ht₂, k23J_val_sync _ _ _ r 0 (k23J_ctr_ph r), hq.2.1]

/-- CANDIDATE (round 92 F). **C3 returns with both counters** (91 F's `genK23H_c3B_phase`): each
thread is then ready before `DD:73` at a cursor of `K23JP`. -/
theorem genK23J_c3B (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σ : DistState}
    {sched₀ : Schedule} {c₀ : Config (Except String Cursor)}
    (run₀ : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched₀ c₀)
    (h74 : ∀ x ∈ k23G0All N, ∃ pc, c₀.pc (genAgent x.1 0 x.2) = some (.ready pc) ∧ K23HAt74A N E C A T x.1 x.2 plan pc)
    (hcnt : ∀ r, r < N → 128 ≤ Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (c114 r 0)) :
    ∃ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c ∧
      ((∀ r', Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (c114 r' 0) =
        Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (c114 r' 0)) ∧
      Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (BlocksCut.counter 0) =
        Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (BlocksCut.counter 0) ∧
      ∀ q, ¬ QB q → c.mem.cell q = c₀.mem.cell q) ∧
      (∀ z ∈ k23G0All N, K23JAt N E C A z.1 z.2 id (c.pc (genAgent z.1 0 z.2))) ∧
      ∀ b, (∀ z ∈ k23G0All N, b ≠ genAgent z.1 0 z.2) → c.pc b = c₀.pc b := by
  refine genK23J_phase plan env σ₀ (fun r tx o => ∃ pc, o = some (.ready pc) ∧ K23HAt74A N E C A T r tx plan pc)
    (fun r tx o => K23JAt N E C A r tx id o)
    (fun _ c => (∀ r', Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (c114 r' 0) =
        Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (c114 r' 0)) ∧
      Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (BlocksCut.counter 0) =
        Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (BlocksCut.counter 0) ∧
      ∀ q, ¬ QB q → c.mem.cell q = c₀.mem.cell q) ?_ run₀ ⟨fun _ => rfl, rfl, fun _ _ => rfl⟩
    (fun x hx => let ⟨pc, h1, h2⟩ := h74 x hx; ⟨pc, h1, h2⟩) (k23G0All N) (k23G0All_nodup N) (fun x hx => hx)
  intro zs sched c r tx run hq _ hzA ⟨pc, hpc, hlt, hge⟩
  obtain ⟨hr, htx⟩ := mem_k23G0All.1 hzA
  have hc : 128 ≤ Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (c114 r 0) := by
    rw [hq.1 r]; exact hcnt r hr
  have hw : ∀ c', Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount
      (c.trace ++ [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 1)]) c' =
      Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace c' :=
    fun c' => k23_val_snoc_none _ _ _ _ (by simp [half1_eq, Event.bump?])
  by_cases hl : tx < N
  · obtain ⟨m, m', σ₂, σ₃, x, σ₄, σ₅, rfl⟩ := hlt hl
    obtain ⟨sched', c', run', ht', ⟨pc', hp', σ₆, rfl⟩, ho', hm'⟩ := genK23H_ret74_one plan env σ₀ hN hr htx
      (genK23H_walkR74_lt plan env σ₀ hr htx m m' σ₂ σ₃ σ₄ σ₅ x) run hpc hc
    exact ⟨sched', c', run', ⟨fun r' => by rw [ht', hw, hq.1 r'], by rw [ht', hw, hq.2.1],
      fun q hq' => (hm' q hq').trans (hq.2.2 q hq')⟩,
      ⟨_, k23J_of74 ⟨fun _ => ⟨m, m', σ₂, σ₃, x, σ₄, σ₅, σ₆, rfl⟩, fun h => absurd h (by omega)⟩, hp'⟩, ho'⟩
  · obtain ⟨m, m', σ'', σ₄, σ₅, rfl⟩ := hge (by omega)
    obtain ⟨sched', c', run', ht', ⟨pc', hp', σ₆, rfl⟩, ho', hm'⟩ := genK23H_ret74_one plan env σ₀ hN hr htx
      (genK23H_walkR74_ge plan env σ₀ hr htx m m' σ'' σ₄ σ₅) run hpc hc
    exact ⟨sched', c', run', ⟨fun r' => by rw [ht', hw, hq.1 r'], by rw [ht', hw, hq.2.1],
      fun q hq' => (hm' q hq').trans (hq.2.2 q hq')⟩,
      ⟨_, k23J_of74 ⟨fun h => absurd h hl, fun _ => ⟨m, m', σ'', σ₄, σ₅, σ₆, rfl⟩⟩, hp'⟩, ho'⟩

#axiomsClean genK23J_phase
#axiomsClean k23J_ctr_ph
#axiomsClean k23J_countP_cons
#axiomsClean genK23J_c3A
#axiomsClean genK23J_c3B

/-! ## C4: `DD:73`–`DD:87` -/

/-- CANDIDATE (round 92 F). **C4, the `DD:73`–`DD:86` segment and the `DD:87` arrival, at every
size.** From a configuration of a run where every CTA 0 thread is ready before `DD:73`, the run
continues through each thread's `DD:73`–`DD:86` segment and its `DD:87` arrival. The segment reads
the column cells; at every memory of every run they satisfy `K23SumsInt` (round 32's
`genK23_hG_range`, closed in round 86), from `K23Range`. Each `c114 r 0` gains the number of
threads on rank `r`, the rendezvous counter and every global `barrier_signal` cell are kept. -/
theorem genK23J_c4A (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    {σ : DistState} (hR : K23Range N E A B σ)
    {sched₀ : Schedule} {c₀ : Config (Except String Cursor)}
    (run₀ : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched₀ c₀)
    (h : ∀ x ∈ k23G0All N, K23JAt N E C A x.1 x.2 id (c₀.pc (genAgent x.1 0 x.2))) :
    ∃ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c ∧
      ((∀ r', Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (c114 r' 0) =
        Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (c114 r' 0) +
          (k23G0All N).countP (fun z => decide (z.1 = r'))) ∧
      Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (BlocksCut.counter 0) =
        Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (BlocksCut.counter 0) ∧
      ∀ q, ¬ QB q → c.mem.cell q = c₀.mem.cell q) ∧
      (∀ z ∈ k23G0All N, K23JAt N E C A z.1 z.2 (q87 N E C T z.1 z.2) (c.pc (genAgent z.1 0 z.2))) ∧
      ∀ b, (∀ z ∈ k23G0All N, b ≠ genAgent z.1 0 z.2) → c.pc b = c₀.pc b := by
  have hN2 : N < 2^31 := by have := hS.2.1; omega
  refine genK23J_phase plan env σ₀ (fun r tx o => K23JAt N E C A r tx id o)
    (fun r tx o => K23JAt N E C A r tx (q87 N E C T r tx) o)
    (fun zs c => (∀ r', Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (c114 r' 0) =
        Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (c114 r' 0) +
          zs.countP (fun z => decide (z.1 = r'))) ∧
      Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (BlocksCut.counter 0) =
        Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (BlocksCut.counter 0) ∧
      ∀ q, ¬ QB q → c.mem.cell q = c₀.mem.cell q) ?_ run₀ ⟨fun _ => by simp, rfl, fun _ _ => rfl⟩
    h (k23G0All N) (k23G0All_nodup N) (fun x hx => hx)
  intro zs sched c r tx run hq _ hzA ⟨p, hp, hpc⟩
  obtain ⟨hr, htx⟩ := mem_k23G0All.1 hzA
  obtain ⟨sched', c', run', ht', ⟨pc', hp', rfl⟩, ho', hm'⟩ := genK23J_sarr plan env σ₀ hN
    (fun _ _ run => (genK23_hG_range_closed plan env σ₀ hN hS hP hNE hR r tx hr htx _ _ run).2) hr htx (k := 2)
    (by decide) (genK23J_walk87A plan env σ₀ hr htx hN2 hp) run hpc
  refine ⟨sched', c', run', ⟨fun r' => ?_, ?_, fun q hq' => (hm' q hq').trans (hq.2.2 q hq')⟩, ⟨p, hp, hp'⟩, ho'⟩
  · rw [ht', k23H_val_A74, hq.1 r', k23J_countP_cons]; dsimp only; omega
  · rw [ht', k23J_val_sync _ _ _ r 0 (k23J_ctr_ph r), hq.2.1]

/-- CANDIDATE (round 92 F). **C4, the `DD:87` return, at every size**, where each `c114 r 0`
counts at least `2 · 128`. -/
theorem genK23J_c4B (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σ : DistState}
    {sched₀ : Schedule} {c₀ : Config (Except String Cursor)}
    (run₀ : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched₀ c₀)
    (h : ∀ x ∈ k23G0All N, K23JAt N E C A x.1 x.2 (q87 N E C T x.1 x.2) (c₀.pc (genAgent x.1 0 x.2)))
    (hcnt : ∀ r, r < N → 256 ≤ Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (c114 r 0)) :
    ∃ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c ∧
      ((∀ r', Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (c114 r' 0) =
        Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (c114 r' 0)) ∧
      Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (BlocksCut.counter 0) =
        Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (BlocksCut.counter 0) ∧
      ∀ q, ¬ QB q → c.mem.cell q = c₀.mem.cell q) ∧
      (∀ z ∈ k23G0All N, K23JAt N E C A z.1 z.2 (q88 N E C T z.1 z.2) (c.pc (genAgent z.1 0 z.2))) ∧
      ∀ b, (∀ z ∈ k23G0All N, b ≠ genAgent z.1 0 z.2) → c.pc b = c₀.pc b := by
  refine genK23J_phase plan env σ₀ (fun r tx o => K23JAt N E C A r tx (q87 N E C T r tx) o)
    (fun r tx o => K23JAt N E C A r tx (q88 N E C T r tx) o)
    (fun _ c => (∀ r', Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (c114 r' 0) =
        Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (c114 r' 0)) ∧
      Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (BlocksCut.counter 0) =
        Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (BlocksCut.counter 0) ∧
      ∀ q, ¬ QB q → c.mem.cell q = c₀.mem.cell q) ?_ run₀ ⟨fun _ => rfl, rfl, fun _ _ => rfl⟩
    h (k23G0All N) (k23G0All_nodup N) (fun x hx => hx)
  intro zs sched c r tx run hq _ hzA ⟨p, hp, hpc⟩
  obtain ⟨hr, htx⟩ := mem_k23G0All.1 hzA
  have hw : ∀ c', Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount
      (c.trace ++ [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 3)]) c' =
      Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace c' :=
    fun c' => k23_val_snoc_none _ _ _ _ (by simp [SyncCut.half, Event.bump?])
  obtain ⟨sched', c', run', ht', ⟨pc', hp', rfl⟩, ho', hm'⟩ := genK23J_sret plan env σ₀ hN
    (fun _ _ run => genK23H_ntAt plan env σ₀ hN run) hr htx (k := 3) (by decide)
    (genK23J_walk87R plan env σ₀ hr htx hp) run hpc (by rw [hq.1 r]; exact le_trans (by norm_num) (hcnt r hr))
  exact ⟨sched', c', run', ⟨fun r' => by rw [ht', hw, hq.1 r'], by rw [ht', hw, hq.2.1],
    fun q hq' => (hm' q hq').trans (hq.2.2 q hq')⟩, ⟨p, hp, hp'⟩, ho'⟩

#axiomsClean genK23J_c4A
#axiomsClean genK23J_c4B

/-! ## C5: `DD:91`–`DD:107` and the finish -/

theorem k23J_app2 {α : Type} (l : List α) (x y : α) : l ++ [x, y] = (l ++ [x]) ++ [y] := by simp

theorem k23J_ctr_word (p : Addr) : BlocksCut.counter 0 ≠ .word p := by simp [BlocksCut.counter]

theorem k23J_ph_word (r : Nat) (p : Addr) : c114 r 0 ≠ .word p := by simp [SyncCut.phaseObject]

theorem k23J_val_A70ph (init : Counter → Nat) (tr : Trace) (N r tx r' : Nat) :
    Counter.value init (tr ++ [((k23HA70 N r tx).actor, (k23HA70 N r tx).event)]) (c114 r' 0) =
      Counter.value init tr (c114 r' 0) :=
  k23J_val_blocks init tr _ N 2 (k23J_ph_ctr r')

/-- Round 92 F. The `DD:99` release and arrival: the rendezvous counter gains one, no `c114`
moves. -/
theorem k23J_val_ra (init : Counter → Nat) (tr : Trace) (N r tx r' : Nat) :
    Counter.value init (tr ++ [((k23HRel N r tx).actor, (k23HRel N r tx).event),
        ((k23HA70 N r tx).actor, (k23HA70 N r tx).event)]) (BlocksCut.counter 0) =
      Counter.value init tr (BlocksCut.counter 0) + 1 ∧
    Counter.value init (tr ++ [((k23HRel N r tx).actor, (k23HRel N r tx).event),
        ((k23HA70 N r tx).actor, (k23HA70 N r tx).event)]) (c114 r' 0) =
      Counter.value init tr (c114 r' 0) := by
  rw [k23J_app2, k23H_val_A70, k23J_val_A70ph, k23J_val_rel _ _ _ _ _ k23J_ctr_word,
    k23J_val_rel _ _ _ _ _ (k23J_ph_word r')]
  exact ⟨rfl, rfl⟩

/-- CANDIDATE (round 92 F). **C5, the `DD:91`–`DD:97` segment and the `DD:99` release and arrival,
at every size.** The segment runs under `K23Plan`. A thread `tx < N` releases word `r` of rank `tx`
(a `nat` cell, which goes up by one); every thread arrives. The rendezvous counter gains `|zs|`, no
`c114` moves, and word `t` of rank `d` gains one exactly when thread `(t, d)` is in `zs`. -/
theorem genK23J_c5A (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hP : K23Plan plan N C) (hsym : K23SymmUsed env) {σ : DistState}
    {sched₀ : Schedule} {c₀ : Config (Except String Cursor)}
    (run₀ : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched₀ c₀)
    (h : ∀ x ∈ k23G0All N, K23JAt N E C A x.1 x.2 (q88 N E C T x.1 x.2) (c₀.pc (genAgent x.1 0 x.2)))
    (hw0 : ∀ d t, d < N → t < N → ∃ n, c₀.mem.cell (k23HW d t) = .of .nat n) :
    ∀ zs : List (Nat × Nat), zs.Nodup → (∀ z ∈ zs, z ∈ k23G0All N) →
    ∃ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c ∧
      ((∀ r', Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (c114 r' 0) =
        Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (c114 r' 0)) ∧
      Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (BlocksCut.counter 0) =
        Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (BlocksCut.counter 0) + zs.length ∧
      ∀ d t n, d < N → t < N → c₀.mem.cell (k23HW d t) = .of .nat n →
        c.mem.cell (k23HW d t) = .of .nat (if (t, d) ∈ zs then n + 1 else n)) ∧
      (∀ z ∈ zs, K23JAt N E C A z.1 z.2 (fun p => a99 (k23JX N E C T z.1 z.2 p)) (c.pc (genAgent z.1 0 z.2))) ∧
      ∀ b, (∀ z ∈ zs, b ≠ genAgent z.1 0 z.2) → c.pc b = c₀.pc b := by
  refine genK23J_phase plan env σ₀ (fun r tx o => K23JAt N E C A r tx (q88 N E C T r tx) o)
    (fun r tx o => K23JAt N E C A r tx (fun p => a99 (k23JX N E C T r tx p)) o)
    (fun zs c => (∀ r', Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (c114 r' 0) =
        Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (c114 r' 0)) ∧
      Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (BlocksCut.counter 0) =
        Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (BlocksCut.counter 0) + zs.length ∧
      ∀ d t n, d < N → t < N → c₀.mem.cell (k23HW d t) = .of .nat n →
        c.mem.cell (k23HW d t) = .of .nat (if (t, d) ∈ zs then n + 1 else n)) ?_ run₀
    ⟨fun _ => rfl, rfl, fun d t n _ _ hn => by rw [hn]; simp⟩ h
  intro zs sched c r tx run hq hzn hzA ⟨p, hp, hpc⟩
  obtain ⟨hr, htx⟩ := mem_k23G0All.1 hzA
  have hG := fun sched c (run : Run (genK23Launch plan env σ₀ N E C A T)
    ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c) => genK23H_ntAt plan env σ₀ hN run
  by_cases hl : tx < N
  · obtain ⟨n0, hn0⟩ := hw0 tx r hl hr
    have hn : c.mem.cell (k23HW tx r) = .of .nat n0 := by rw [hq.2.2 tx r n0 hl hr hn0, if_neg hzn]
    obtain ⟨sched', c', run', ht', ⟨pc', hp', rfl⟩, ho', hfr', hcell'⟩ := genK23J_rel99 plan env σ₀ hN hsym hG hr htx
      (genK23J_walk99_lt plan env σ₀ hr htx hl hP hp) run hpc hn
    refine ⟨sched', c', run', ⟨fun r' => ?_, ?_, fun d t n hd ht hσn => ?_⟩, ⟨p, hp, hp'⟩, ho'⟩
    · rw [ht', (k23J_val_ra _ _ N r tx r').2, hq.1 r']
    · rw [ht', (k23J_val_ra _ _ N r tx 0).1, hq.2.1, List.length_cons]; omega
    · by_cases hdt : d = tx ∧ t = r
      · obtain ⟨rfl, rfl⟩ := hdt
        rw [hcell', k23H_nat_inj (hσn.symm.trans hn0)]
        simp
      · have hq' : k23HW d t ≠ k23HW tx r := fun h => hdt (k23HW_inj h)
        rw [hfr' _ (k23HW_QB d t) hq', hq.2.2 d t n hd ht hσn]
        have : (t, d) ≠ (r, tx) := fun h => hdt ⟨(Prod.ext_iff.1 h).2, (Prod.ext_iff.1 h).1⟩
        simp [List.mem_cons, this]
  · obtain ⟨sched', c', run', ht', ⟨pc', hp', rfl⟩, ho', hm'⟩ := genK23J_barr plan env σ₀ hN hG hr htx
      (genK23J_walk99_ge plan env σ₀ hr htx (by omega) hP hp) run hpc
    refine ⟨sched', c', run', ⟨fun r' => ?_, ?_, fun d t n hd ht hσn => ?_⟩, ⟨p, hp, hp'⟩, ho'⟩
    · rw [ht', k23J_val_A70ph, hq.1 r']
    · rw [ht', k23H_val_A70, hq.2.1, List.length_cons]; omega
    · rw [hm' _ (k23HW_QB d t), hq.2.2 d t n hd ht hσn]
      have : (t, d) ≠ (r, tx) := fun h => by have := (Prod.ext_iff.1 h).2; omega
      simp [List.mem_cons, this]

/-- CANDIDATE (round 92 F). **C5, the `DD:99` return, at every size**, where the rendezvous counter
counts at least `3 · 128 N`. -/
theorem genK23J_c5B (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σ : DistState}
    {sched₀ : Schedule} {c₀ : Config (Except String Cursor)}
    (run₀ : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched₀ c₀)
    (h : ∀ x ∈ k23G0All N, K23JAt N E C A x.1 x.2 (fun p => a99 (k23JX N E C T x.1 x.2 p)) (c₀.pc (genAgent x.1 0 x.2)))
    (hcnt : 3 * (128 * N) ≤ Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (BlocksCut.counter 0)) :
    ∃ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c ∧
      (((∀ r', Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (c114 r' 0) =
        Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (c114 r' 0)) ∧
      Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (BlocksCut.counter 0) =
        Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (BlocksCut.counter 0)) ∧
      ∀ q, ¬ QB q → c.mem.cell q = c₀.mem.cell q) ∧
      (∀ z ∈ k23G0All N, K23JAt N E C A z.1 z.2 (fun p => r99 (k23JX N E C T z.1 z.2 p)) (c.pc (genAgent z.1 0 z.2))) ∧
      ∀ b, (∀ z ∈ k23G0All N, b ≠ genAgent z.1 0 z.2) → c.pc b = c₀.pc b := by
  refine genK23J_phase plan env σ₀ (fun r tx o => K23JAt N E C A r tx (fun p => a99 (k23JX N E C T r tx p)) o)
    (fun r tx o => K23JAt N E C A r tx (fun p => r99 (k23JX N E C T r tx p)) o)
    (fun _ c => ((∀ r', Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (c114 r' 0) =
        Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (c114 r' 0)) ∧
      Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (BlocksCut.counter 0) =
        Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (BlocksCut.counter 0)) ∧
      ∀ q, ¬ QB q → c.mem.cell q = c₀.mem.cell q) ?_ run₀ ⟨⟨fun _ => rfl, rfl⟩, fun _ _ => rfl⟩
    h (k23G0All N) (k23G0All_nodup N) (fun x hx => hx)
  intro zs sched c r tx run hq _ hzA ⟨p, hp, hpc⟩
  obtain ⟨hr, htx⟩ := mem_k23G0All.1 hzA
  have hw : ∀ c', Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount
      (c.trace ++ [(genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 5)]) c' =
      Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace c' :=
    fun c' => k23_val_snoc_none _ _ _ _ (by simp [BlocksCut.half, Event.bump?])
  obtain ⟨sched', c', run', ht', ⟨pc', hp', rfl⟩, ho', hm'⟩ := genK23J_bret plan env σ₀ hN
    (fun _ _ run => genK23H_ntAt plan env σ₀ hN run) hr htx (genK23J_walk99R plan env σ₀ hr htx hp) run hpc
    (by rw [hq.1.2]; exact hcnt)
  exact ⟨sched', c', run', ⟨⟨fun r' => by rw [ht', hw, hq.1.1 r'], by rw [ht', hw, hq.1.2]⟩,
    fun q hq' => (hm' q hq').trans (hq.2 q hq')⟩, ⟨p, hp, hp'⟩, ho'⟩

#axiomsClean k23J_app2
#axiomsClean k23J_val_ra
#axiomsClean genK23J_c5A
#axiomsClean genK23J_c5B

/-- CANDIDATE (round 92 F). **C5, the patched `105` load and the patched `107` arrival, at every
size.** A thread `tx < N` loads word `tx` of its own rank, which holds a `nat` below `2^32`, so the
load succeeds (`MemCut.loadValue`); every thread then arrives at the patched `107`
`T.sync_threads()`. Each `c114 r 0` gains the number of threads on rank `r`; every global
`barrier_signal` cell is kept. -/
theorem genK23J_c5C (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hsym : K23SymmUsed env) {σ : DistState}
    {sched₀ : Schedule} {c₀ : Config (Except String Cursor)}
    (run₀ : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched₀ c₀)
    (h : ∀ x ∈ k23G0All N, K23JAt N E C A x.1 x.2 (fun p => r99 (k23JX N E C T x.1 x.2 p)) (c₀.pc (genAgent x.1 0 x.2)))
    (hw : ∀ r tx, r < N → tx < N → ∃ n, c₀.mem.cell (k23HW r tx) = .of .nat n ∧ n < 2^32) :
    ∃ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c ∧
      ((∀ r', Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (c114 r' 0) =
        Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (c114 r' 0) +
          (k23G0All N).countP (fun z => decide (z.1 = r'))) ∧
      ∀ q, ¬ QB q → c.mem.cell q = c₀.mem.cell q) ∧
      (∀ z ∈ k23G0All N, K23JAt N E C A z.1 z.2
        (fun p => (b104 N E C T z.1 z.2 (r99 (k23JX N E C T z.1 z.2 p))).barrierNext sync 4) (c.pc (genAgent z.1 0 z.2))) ∧
      ∀ b, (∀ z ∈ k23G0All N, b ≠ genAgent z.1 0 z.2) → c.pc b = c₀.pc b := by
  refine genK23J_phase plan env σ₀ (fun r tx o => K23JAt N E C A r tx (fun p => r99 (k23JX N E C T r tx p)) o)
    (fun r tx o => K23JAt N E C A r tx (fun p => (b104 N E C T r tx (r99 (k23JX N E C T r tx p))).barrierNext sync 4) o)
    (fun zs c => (∀ r', Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (c114 r' 0) =
        Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (c114 r' 0) +
          zs.countP (fun z => decide (z.1 = r'))) ∧
      ∀ q, ¬ QB q → c.mem.cell q = c₀.mem.cell q) ?_ run₀ ⟨fun _ => by simp, fun _ _ => rfl⟩
    h (k23G0All N) (k23G0All_nodup N) (fun x hx => hx)
  intro zs sched c r tx run hq _ hzA ⟨p, hp, hpc⟩
  obtain ⟨hr, htx⟩ := mem_k23G0All.1 hzA
  have hG := fun sched c (run : Run (genK23Launch plan env σ₀ N E C A T)
    ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c) => genK23H_ntAt plan env σ₀ hN run
  by_cases hl : tx < N
  · obtain ⟨n, hn, hn32⟩ := hw r tx hr hl
    obtain ⟨sched₁, c₁, run₁, ht₁, hp₁, ho₁, hm₁⟩ := genK23J_load105 plan env σ₀ hN hsym hr htx hl run
      (k23J_n99 (T := T) hp) hpc ((hq.2 _ (k23HW_QB r tx)).trans hn) hn32
    obtain ⟨h0, h1⟩ := bv32_range (BitVec.ofNat 32 n)
    obtain ⟨sched₂, c₂, run₂, ht₂, ⟨pc₂, hp₂, rfl⟩, ho₂, hm₂⟩ := genK23J_sarr plan env σ₀ hN hG hr htx (k := 4)
      (by decide) (genK23J_walk107A_lt plan env σ₀ hr htx hp c.mem h0 h1) run₁ hp₁
    have hld : ∀ c', Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount
        (c.trace ++ [(genAgent r 0 tx, ld72Ev r tx)]) c' =
        Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace c' :=
      fun c' => k23_val_snoc_none _ _ _ _ (by simp [ld72Ev, Event.bump?])
    refine ⟨sched₂, c₂, run₂, ⟨fun r' => ?_, fun q hq' => (hm₂ q hq').trans ((hm₁ q hq').trans (hq.2 q hq'))⟩,
      ⟨p, hp, hp₂⟩, fun b hb => (ho₂ b hb).trans (ho₁ b hb)⟩
    rw [ht₂, k23H_val_A74, ht₁, hld, hq.1 r', k23J_countP_cons]; dsimp only; omega
  · obtain ⟨sched₂, c₂, run₂, ht₂, ⟨pc₂, hp₂, rfl⟩, ho₂, hm₂⟩ := genK23J_sarr plan env σ₀ hN hG hr htx (k := 4)
      (by decide) (genK23J_walk107A_ge plan env σ₀ hr htx (by omega) hp) run hpc
    refine ⟨sched₂, c₂, run₂, ⟨fun r' => ?_, fun q hq' => (hm₂ q hq').trans (hq.2 q hq')⟩, ⟨p, hp, hp₂⟩, ho₂⟩
    rw [ht₂, k23H_val_A74, hq.1 r', k23J_countP_cons]; dsimp only; omega

/-- CANDIDATE (round 92 F). **C5, the patched `107` return and the finish, at every size**, where
each `c114 r 0` counts at least `3 · 128`: every CTA 0 thread returns and finishes (`pc = none`). -/
theorem genK23J_c5D (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σ : DistState}
    {sched₀ : Schedule} {c₀ : Config (Except String Cursor)}
    (run₀ : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched₀ c₀)
    (h : ∀ x ∈ k23G0All N, K23JAt N E C A x.1 x.2
      (fun p => (b104 N E C T x.1 x.2 (r99 (k23JX N E C T x.1 x.2 p))).barrierNext sync 4) (c₀.pc (genAgent x.1 0 x.2)))
    (hcnt : ∀ r, r < N → 384 ≤ Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (c114 r 0)) :
    ∃ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c ∧
      (∀ r', Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (c114 r' 0) =
        Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (c114 r' 0)) ∧
      (∀ z ∈ k23G0All N, c.pc (genAgent z.1 0 z.2) = none) ∧
      ∀ b, (∀ z ∈ k23G0All N, b ≠ genAgent z.1 0 z.2) → c.pc b = c₀.pc b := by
  refine genK23J_phase plan env σ₀
    (fun r tx o => K23JAt N E C A r tx (fun p => (b104 N E C T r tx (r99 (k23JX N E C T r tx p))).barrierNext sync 4) o)
    (fun _ _ o => o = none)
    (fun _ c => ∀ r', Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (c114 r' 0) =
        Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₀.trace (c114 r' 0)) ?_ run₀ (fun _ => rfl)
    h (k23G0All N) (k23G0All_nodup N) (fun x hx => hx)
  intro zs sched c r tx run hq _ hzA ⟨p, hp, hpc⟩
  obtain ⟨hr, htx⟩ := mem_k23G0All.1 hzA
  obtain ⟨sched', c', run', ht', ⟨pc', hp', rfl⟩, ho', -⟩ := genK23J_sret plan env σ₀ hN
    (fun _ _ run => genK23H_ntAt plan env σ₀ hN run) hr htx (k := 5) (by decide)
    (genK23J_walk107R plan env σ₀ hr htx hp) run hpc (by rw [hq r]; exact le_trans (by norm_num) (hcnt r hr))
  obtain ⟨c'', run'', hnone, ht'', -, ho''⟩ := genK23J_finish plan env σ₀ hN run' hr htx hp'
  exact ⟨_, c'', run'', fun r' => by
    rw [ht'', ht', k23_val_snoc_none _ _ _ _ (by simp [SyncCut.half, Event.bump?]), hq r'], hnone,
    fun b hb => (ho'' b hb).trans (ho' b hb)⟩

#axiomsClean genK23J_c5C
#axiomsClean genK23J_c5D

/-! ## The whole launch completes -/

/-- CANDIDATE (round 92 F). **The generated K23 launch has a completing schedule, at every size.**
For every `N`, `E`, `C`, `A`, `T`, `B`, every fill plan, launch environment and every initial memory
`σ` meeting the named premises (those of 91 F's `genK23H_to74`), there is a run from `σ` that ends
`Complete`: every thread of every CTA, CTA 0 included, has finished, and nothing is pending. This is
`Completes` without its `¬ DataRace` clause (race freedom is not stated here). For `N > 128`,
completion comes only from the DL-140 reading of the `T.barrier_blocks` return as an arrival count:
per DL-167, the pinned template's word spin would not exit for ranks `≥ 128` (they receive no word
release, `if d < 128` in `genK23H_to70`), so the source-faithful range is `N ≤ 128`, 91G's
`K23RanksLe128`. -/
theorem genK23J_complete (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hσ : σ₀.numRanks = N)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hTC : T + C + 32 < 2^31) (hsym : K23SymmUsed env)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState} (hR : K23Range N E A B σ)
    (hWI : K23WordInit N σ)
    (hb : ∀ r bx, r < N → 1 ≤ bx → bx < N + 1 → ∀ j < T, ∃ b, (σ.cell (itrAddr N r j (bx - 1))).readAs .bool = some b)
    (hx : ∀ r bx tx, r < N → 1 ≤ bx → bx < N + 1 → tx < 128 → ∀ k, ∃ z, (σ.cell (exA r bx tx k)).readAs .int = some z)
    (hX : ∀ r bx, r < N → 1 ≤ bx → bx < N + 1 → K23ExchCounts C T r bx σ) :
    ∃ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c ∧
      Complete c := by
  obtain ⟨sched₀, c₀, run₀, hfin, h71, hv0, hw₀⟩ :=
    genK23H_to70 plan env σ₀ hN hS hσ hP hNE hTC hsym hro hR hWI.1 hb hx hX
  have hw : ∀ r tx, r < N → tx < N → ∃ n, c₀.mem.cell (k23HW r tx) = .of .nat n ∧ n < 2^32 := by
    intro r tx hr hl
    obtain ⟨n, hn⟩ := hWI.1 r tx hr hl
    have hb2 := hWI.2 r tx n hr hl hn
    refine ⟨if r < 128 then n + 1 else n, hw₀ r tx n hr hl hn, ?_⟩
    split
    · exact lt_of_le_of_lt (Nat.succ_le_of_lt hb2) (by norm_num)
    · exact lt_trans hb2 (by norm_num)
  obtain ⟨sched₁, c₁, run₁, ⟨hv₁, hz₁, hm₁⟩, h74, ho₁⟩ := genK23J_c3A plan env σ₀ hN hsym run₀
    (fun x hx => h71 x.1 x.2 (mem_k23G0All.1 hx).1 (mem_k23G0All.1 hx).2) hw
  have h128 : ∀ r, r < N → 128 ≤ Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₁.trace (c114 r 0) :=
    fun r hr => by rw [hv₁ r]; exact le_add_left (k23H_count0 hr)
  obtain ⟨sched₂, c₂, run₂, ⟨hv₂, hz₂, hm₂⟩, hJ₂, ho₂⟩ := genK23J_c3B plan env σ₀ hN run₁ h74 h128
  obtain ⟨sched₃, c₃, run₃, ⟨hv₃, hz₃, hm₃⟩, hJ₃, ho₃⟩ := genK23J_c4A plan env σ₀ hN hS hP hNE hR run₂ hJ₂
  obtain ⟨sched₄, c₄, run₄, ⟨hv₄, hz₄, hm₄⟩, hJ₄, ho₄⟩ := genK23J_c4B plan env σ₀ hN run₃ hJ₃
    (fun r hr => by rw [hv₃ r, hv₂ r]; have := h128 r hr; have := k23H_count0 hr; omega)
  have hc4 : ∀ d t n, d < N → t < N → σ.cell (k23HW d t) = .of .nat n →
      c₄.mem.cell (k23HW d t) = .of .nat (if d < 128 then n + 1 else n) := fun d t n hd ht hn => by
    rw [hm₄ _ (k23HW_QB d t), hm₃ _ (k23HW_QB d t), hm₂ _ (k23HW_QB d t), hm₁ _ (k23HW_QB d t)]
    exact hw₀ d t n hd ht hn
  obtain ⟨sched₅, c₅, run₅, ⟨hv₅, hz₅, hwd₅⟩, hJ₅, ho₅⟩ := genK23J_c5A plan env σ₀ hN hP hsym run₄ hJ₄
    (fun d t hd ht => let ⟨n, hn⟩ := hWI.1 d t hd ht; ⟨_, hc4 d t n hd ht hn⟩)
    (k23G0All N) (k23G0All_nodup N) (fun x hx => hx)
  have hlen : (k23G0All N).length = 128 * N := by simp [k23G0All, List.length_product, Nat.mul_comm]
  obtain ⟨sched₆, c₆, run₆, ⟨⟨hv₆, -⟩, hm₆⟩, hJ₆, ho₆⟩ := genK23J_c5B plan env σ₀ hN run₅ hJ₅
    (by rw [hz₅, hz₄, hz₃, hz₂, hz₁, hv0, hlen]; omega)
  have hw6 : ∀ r tx, r < N → tx < N → ∃ n, c₆.mem.cell (k23HW r tx) = .of .nat n ∧ n < 2^32 := by
    intro r tx hr hl
    obtain ⟨n, hn⟩ := hWI.1 r tx hr hl
    have hb2 := hWI.2 r tx n hr hl hn
    refine ⟨if (tx, r) ∈ k23G0All N then (if r < 128 then n + 1 else n) + 1 else (if r < 128 then n + 1 else n),
      by rw [hm₆ _ (k23HW_QB r tx)]; exact hwd₅ r tx _ hr hl (hc4 r tx n hr hl hn),
      lt_of_le_of_lt (b := n + 2) ?_ (by omega)⟩
    split_ifs <;> omega
  obtain ⟨sched₇, c₇, run₇, ⟨hv₇, -⟩, hJ₇, ho₇⟩ := genK23J_c5C plan env σ₀ hN hsym run₆ hJ₆ hw6
  obtain ⟨sched₈, c₈, run₈, -, hfin₈, ho₈⟩ := genK23J_c5D plan env σ₀ hN run₇ hJ₇
    (fun r hr => by rw [hv₇ r, hv₆ r, hv₅ r, hv₄ r, hv₃ r, hv₂ r]; have := h128 r hr; have := k23H_count0 hr; omega)
  refine ⟨sched₈, c₈, run₈, fun a => ?_, fun o ho => ?_⟩
  · cases hpa : c₈.pc a with
    | none => rfl
    | some cur =>
      exfalso
      obtain ⟨pc0, hs⟩ := pcReach_started ((run_reach run₈).1 _ _ hpa)
      obtain ⟨r, bx, tx, hr, hbx, htx, rfl⟩ := genK23_start_some hs
      by_cases h0 : bx = 0
      · subst h0
        rw [hfin₈ (r, tx) (mem_k23G0All.2 ⟨hr, htx⟩)] at hpa
        cases hpa
      · have hne : ∀ z ∈ k23G0All N, genAgent r bx tx ≠ genAgent z.1 0 z.2 := fun z _ he => h0 (genAgent_inj he).2.1
        rw [ho₈ _ hne, ho₇ _ hne, ho₆ _ hne, ho₅ _ hne, ho₄ _ hne, ho₃ _ hne, ho₂ _ hne, ho₁ _ hne,
          hfin r bx tx hr (by omega) hbx htx] at hpa
        cases hpa
  · rw [genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) run₈] at ho
    exact absurd ho List.not_mem_nil

#axiomsClean genK23J_complete
#print axioms genK23J_complete

end VeriTile.Bench.DeepEP.GeneratedK23
