import bench.tilelang.deepep_v1.GeneratedK23Join

/-! # #2597 K23, round 90 F: completion of every CTA `bx ≥ 1`, at every `N`, `C` and memory

UNSIGNED, CANDIDATE, NO CLAIM. It states no ledger result, changes no signed statement and no
frozen definition, and changes no earlier statement: every declaration here is new.

Round 89 F ran the `512` threads of the CTAs `bx ≥ 1` at `N = 2`, `C = 1`, from one memory. This
round generalizes that schedule to the launch `genK23Launch plan env σ₀ N E C A T` at every size and
every initial memory `σ` that meets the named premises, with the `DD:116` tail at every `C`.

- **Per thread** (`genK23G_arrive`, `genK23G_return`, `genK23G_finish`): the 89 F steps with the
  launch left general. The start is `.ok` by 89A's `genK23_start_ok`; the start segment and the
  `DD:114` arrival by `genK23_startB_next`; the return by `genK23_syncB114_return`; the tail of a
  thread `tx ≠ 0` by 89A's `genK23_seg115_ok_ne`, the tail of thread `0` by 89B's
  `genK23_tailB_seg0_x` (under `K23ExchCounts`, with `K23LinkB` from 90M's `genK23J_linkB`).
- **The schedule** (`genK23G_phaseA`/`B`/`C`): first every thread of every CTA `bx ≥ 1` runs its
  start segment and its `DD:114` arrival, then each fires its return (each CTA's phase object counts
  its `128` arrivals, from `K23Roster`), then each runs its tail and finishes. CTA 0 is not
  scheduled.
- **The result** (`genK23G_rest_complete`): at the end every thread of every CTA `bx ≥ 1` has
  `pc = none`, every CTA 0 thread is still at its start, and every cell that is not a
  `channel_prefix_matrix` cell and not a local cell of a CTA `bx ≥ 1` thread still holds its value
  in `σ`. That last clause is what a CTA 0 schedule run after it needs: every input premise on
  CTA 0's cells still holds at the end.

Not covered: CTA 0. The run does not end `Complete`. See the hand-back for what CTA 0 still needs.
-/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap

/-! ## One CTA `bx ≥ 1` thread, at every size -/

/-- Round 90 F. A segment step keeps every cell its segment does not write (89 F's
`k23F_seg_frame`, at every size). -/
theorem k23G_seg_frame (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) {N E C A T : Nat}
    {σ : DistState} {sched : Schedule} {s t : Config (Except String Cursor)} {a : Agent}
    (r0 : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched s)
    (st : step (genK23Launch plan env σ₀ N E C A T) s (.agent a) t)
    {pc : Except String Cursor} (hpc : s.pc a = some (.ready pc)) {q : Addr}
    (hq : q ∉ (((genK23Launch plan env σ₀ N E C A T).program a).segment pc).writes s.mem) :
    t.mem.cell q = s.mem.cell q := by
  have hR := run_reach r0
  cases st with
  | segment atPC code owner access success =>
    subst code
    rw [hpc] at atPC
    cases atPC
    exact (genK23_footReach_all plan env σ₀ N E C A T _ _ (hR.1 _ _ hpc)).frame _ _ success q hq
  | fire atPC _ _ => rw [hpc] at atPC; cases atPC

/-- CANDIDATE (round 90 F). **The `DD:114` arrival of a CTA `bx ≥ 1` thread, at every size.** In
every run from every memory, a thread `(r, bx, tx)`, `bx ≥ 1`, ready at its `.ok` start, whose
`is_token_in_rank` column `bx - 1` holds bools and whose exchange cells hold ints at the current
memory, runs its start segment and fires its `DD:114` arrival: it is then ready at `qB114`, the
trace has gained the arrival, no other thread's state changed and every cell outside its write
bound `StartW C r bx tx` is kept. -/
theorem genK23G_arrive (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hTC : T + C + 32 < 2^31)
    {σ : DistState} {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c)
    {r bx tx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1) (htx : tx < 128) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p))
    (hpc : c.pc (genAgent r bx tx) = some (.ready (.ok p)))
    (hb : ∀ j < T, ∃ b, (c.mem.cell (itrAddr N r j (bx - 1))).readAs .bool = some b)
    (hx : ∀ k, ∃ z, (c.mem.cell (exA r bx tx k)).readAs .int = some z) :
    ∃ sched' c', Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched' c' ∧
      c'.trace = c.trace ++ [(genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 0)] ∧
      c'.pc (genAgent r bx tx) = some (.ready (.ok (qB114 N E C A T r bx tx))) ∧
      (∀ b, b ≠ genAgent r bx tx → c'.pc b = c.pc b) ∧
      ∀ q, ¬ StartW C r bx tx q → c'.mem.cell q = c.mem.cell q := by
  have hn := genK23_startB_next plan env σ₀ hN hS hTC hr h1 hbx htx hs hb hx
  obtain ⟨c₁, st1, hp1, ht1, -, ho1⟩ := genK23_segment_step plan env σ₀ hN run hr hbx htx hpc hn
  have hm1 : ∀ q, ¬ StartW C r bx tx q → c₁.mem.cell q = c.mem.cell q := fun q hq =>
    k23G_seg_frame plan env σ₀ run st1 hpc (fun hw => hq (genK23_startB_writes plan env σ₀ hN
      hS hr h1 hbx htx hs c.mem q hw))
  have run1 := Run.k23_snoc run st1
  have hf : Fire (genK23Launch plan env σ₀ N E C A T) c₁.toMachine
      ⟨genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 0, .noValue⟩ _ _ _ :=
    Fire.bump (l := genK23Launch plan env σ₀ N E C A T) (s := c₁.toMachine) (genAgent r bx tx) _
      (Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₁.trace (c114 r bx)) (fun _ => rfl)
  obtain ⟨c₂, st2, ht2, hm2, -, hp2, ho2⟩ := genK23_fire1_step plan env σ₀ hN run1 hp1
    (by simp [genAgent, Agent.within])
    (by rw [half0_eq]; simp [Event.AccessibleBy, Event.accesses, Bump.accesses, SyncCut.phaseObject]) hf
  refine ⟨_, c₂, Run.k23_snoc run1 st2, by rw [ht2, ht1], hp2, fun b hb => (ho2 b hb).trans (ho1 b hb),
    fun q hq => ?_⟩
  rw [hm2]
  exact (Fire.cell_frame hf (k23F_half0_noWrite r bx q)).trans (hm1 q hq)

/-- CANDIDATE (round 90 F). **The `DD:114` return of a CTA `bx ≥ 1` thread, at every size (the wait
fires).** In every run from every memory, a thread ready at `qB114`, with at least `128` counted on
the phase object `c114 r bx`, runs its (empty) segment and fires its `DD:114` return. It is then
ready at `qB115`, the trace has gained the return, and no other thread's state and no cell
changed. -/
theorem genK23G_return (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit)
    {σ : DistState} {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c)
    {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128)
    (hpc : c.pc (genAgent r bx tx) = some (.ready (.ok (qB114 N E C A T r bx tx))))
    (hcnt : 128 ≤ Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (c114 r bx)) :
    ∃ sched' c', Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched' c' ∧
      c'.trace = c.trace ++ [(genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 1)] ∧
      c'.pc (genAgent r bx tx) = some (.ready (.ok (qB115 N E C A T r bx tx))) ∧
      (∀ b, b ≠ genAgent r bx tx → c'.pc b = c.pc b) ∧ ∀ q, c'.mem.cell q = c.mem.cell q := by
  have hn := genK23_syncB114_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr hbx htx c.mem
  obtain ⟨c₁, st1, hp1, ht1, -, ho1⟩ := genK23_segment_step plan env σ₀ hN run hr hbx htx hpc hn
  have hm1 : ∀ q, c₁.mem.cell q = c.mem.cell q := by
    have hw := (genK23_seg114_writes plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr hbx htx c.mem).1
    exact fun q => k23G_seg_frame plan env σ₀ run st1 hpc (by rw [hw]; exact fun h => h)
  have run1 := Run.k23_snoc run st1
  have hf : Fire (genK23Launch plan env σ₀ N E C A T) c₁.toMachine
      ⟨genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 1, .noValue⟩ _ _ _ :=
    Fire.wait (l := genK23Launch plan env σ₀ N E C A T) (s := c₁.toMachine) (genAgent r bx tx) (c114 r bx) .ge 128
      (.atomic .cta .acquire) _ rfl
      (show 128 ≤ Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c₁.trace (c114 r bx) by
        rw [ht1]; exact hcnt)
  obtain ⟨c₂, st2, ht2, hm2, -, hp2, ho2⟩ := genK23_fire1_step plan env σ₀ hN run1 hp1
    (by simp [genAgent, Agent.within])
    (by rw [half1_eq]; simp [Event.AccessibleBy, Event.accesses, SyncCut.phaseObject]) hf
  exact ⟨_, c₂, Run.k23_snoc run1 st2, by rw [ht2, ht1], hp2, fun b hb => (ho2 b hb).trans (ho1 b hb),
    fun q => by rw [hm2]; exact hm1 q⟩

/-- CANDIDATE (round 90 F). **A CTA `bx ≥ 1` thread finishes, at every size.** In every run from
every memory, a thread ready at `qB115` whose tail segment succeeds at the current memory with
result `m` takes that segment step and finishes (`pc = none`): the trace and every other thread's
state are unchanged, and the memory is `m`. -/
theorem genK23G_finish (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit)
    {σ : DistState} {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c)
    {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128)
    (hpc : c.pc (genAgent r bx tx) = some (.ready (.ok (qB115 N E C A T r bx tx)))) {m : DistState}
    (hseg : (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment
      (.ok (qB115 N E C A T r bx tx))).run c.mem = some m) :
    ∃ c', Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ)
        (sched ++ [.agent (genAgent r bx tx)]) c' ∧
      c'.pc (genAgent r bx tx) = none ∧ c'.trace = c.trace ∧ c'.mem = m ∧
      ∀ b, b ≠ genAgent r bx tx → c'.pc b = c.pc b := by
  have hreach := (run_reach run).1 _ _ hpc
  have hfl := k23_not_inFlight (genK23_noInit_trace plan env σ₀ hN run)
  have st : step (genK23Launch plan env σ₀ N E C A T) c (.agent (genAgent r bx tx)) _ :=
    .segment hpc rfl (by rw [genK23_program plan env σ₀ hr hbx htx]; rfl)
      (fun q hq => ⟨genK23_seg_home _ plan env σ₀ hN hr hbx htx hreach c.mem q hq, hfl q⟩) hseg
  refine ⟨_, Run.k23_snoc run st, ?_, ?_, rfl, fun b hb => by simp [Function.update_of_ne hb]⟩
  · simp [genK23_finishB plan env σ₀ hr hbx htx, Next.cursor]
  · simp [Machine.trace, List.filterMap_append, Occurrence.event?]

/-! ## The threads of the CTAs `bx ≥ 1` -/

/-- Round 90 F. The threads of the CTAs `bx ≥ 1` at `N` ranks: `r < N`, `1 ≤ bx ≤ N`, `tx < 128`. -/
def k23GAll (N : Nat) : List (Nat × Nat × Nat) := (List.range N) ×ˢ ((List.range' 1 N) ×ˢ List.range 128)

theorem k23GAll_nodup (N : Nat) : (k23GAll N).Nodup :=
  (List.nodup_range).product ((List.nodup_range' (s := 1) (n := N)).product List.nodup_range)

theorem mem_k23GAll {N : Nat} {x : Nat × Nat × Nat} :
    x ∈ k23GAll N ↔ x.1 < N ∧ 1 ≤ x.2.1 ∧ x.2.1 < N + 1 ∧ x.2.2 < 128 := by
  obtain ⟨a, b, c⟩ := x
  simp only [k23GAll, List.mem_product, List.mem_range, List.mem_range'_1]
  omega

/-- Round 90 F. Every CTA `(r, bx)`, `bx ≥ 1`, has its `128` threads in `k23GAll N`. -/
theorem k23GAll_count {N r bx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1) :
    128 ≤ (k23GAll N).countP (fun x => decide (x.1 = r ∧ x.2.1 = bx)) := by
  rw [List.countP_eq_length_filter]
  have hsub : ((List.range 128).map (fun t => (r, bx, t))) ⊆
      (k23GAll N).filter (fun x => decide (x.1 = r ∧ x.2.1 = bx)) := by
    intro x hx
    obtain ⟨t, ht, rfl⟩ := List.mem_map.1 hx
    rw [List.mem_filter, mem_k23GAll]
    simp only [List.mem_range] at ht
    simp only [decide_eq_true_eq, and_self, and_true]
    omega
  have hnd : ((List.range 128).map (fun t => (r, bx, t))).Nodup :=
    List.Nodup.map (fun a b h => by simpa using h) List.nodup_range
  simpa using (hnd.subperm hsub).length_le

/-- Round 90 F. After all arrivals of the CTAs `bx ≥ 1`, and any returns, the phase object of every
CTA `bx ≥ 1` counts at least `128` (its initial count is `0` by `K23Roster`). -/
theorem k23G_count128 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) {N E C A T : Nat}
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {r bx : Nat} (hr : r < N) (h1 : 1 ≤ bx)
    (hbx : bx < N + 1) (ys : List (Nat × Nat × Nat)) :
    128 ≤ Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount
      (((k23GAll N).map k23FArr).reverse ++ (ys.map k23FRet).reverse) (c114 r bx) := by
  obtain ⟨L, -, -, -, h0, -⟩ := hro.2 r bx hr hbx
  rw [k23F_val_rets, k23F_val_arrs, h0, Nat.zero_add]
  exact k23GAll_count hr h1 hbx

/-! ## Phase A: every `DD:114` arrival -/

/-- CANDIDATE (round 90 F). **Phase A at every size.** For every list `xs` of distinct CTA `bx ≥ 1`
threads, a run from `σ` takes each thread of `xs` through its start segment and its `DD:114`
arrival. Its trace is exactly those arrivals; each thread of `xs` is ready at `qB114`; every other
thread is at its start; every cell outside the write bounds of `xs` keeps its value in `σ`. -/
theorem genK23G_phaseA (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hσ : σ₀.numRanks = N)
    (hTC : T + C + 32 < 2^31) {σ : DistState}
    (hb : ∀ r bx, r < N → 1 ≤ bx → bx < N + 1 → ∀ j < T, ∃ b, (σ.cell (itrAddr N r j (bx - 1))).readAs .bool = some b)
    (hx : ∀ r bx tx, r < N → 1 ≤ bx → bx < N + 1 → tx < 128 → ∀ k, ∃ z, (σ.cell (exA r bx tx k)).readAs .int = some z) :
    ∀ xs : List (Nat × Nat × Nat), xs.Nodup → (∀ x ∈ xs, x ∈ k23GAll N) →
    ∃ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c ∧
      c.trace = (xs.map k23FArr).reverse ∧
      (∀ x ∈ xs, c.pc (k23FAg x) = some (.ready (.ok (qB114 N E C A T x.1 x.2.1 x.2.2)))) ∧
      (∀ b, (∀ x ∈ xs, b ≠ k23FAg x) → c.pc b = ((genK23Launch plan env σ₀ N E C A T).initial σ).pc b) ∧
      ∀ q, (∀ x ∈ xs, ¬ StartW C x.1 x.2.1 x.2.2 q) → c.mem.cell q = σ.cell q
  | [], _, _ => ⟨[], _, .nil _, rfl, fun _ h => absurd h List.not_mem_nil, fun _ _ => rfl, fun _ _ => rfl⟩
  | x :: xs, hd, hall => by
    obtain ⟨hxn, hd'⟩ := List.nodup_cons.1 hd
    obtain ⟨sched, c, run, htr, hq, ho, hm⟩ :=
      genK23G_phaseA plan env σ₀ hN hS hσ hTC hb hx xs hd' (fun y hy => hall y (List.mem_cons_of_mem _ hy))
    obtain ⟨hr, h1, hbx, htx⟩ := mem_k23GAll.1 (hall x List.mem_cons_self)
    obtain ⟨p, hs⟩ := genK23_start_ok plan env σ₀ hS hσ hr hbx htx
    have hne : ∀ y ∈ xs, k23FAg x ≠ k23FAg y := fun y hy => k23FAg_ne (fun h => hxn (h ▸ hy))
    have hpc : c.pc (k23FAg x) = some (.ready (.ok p)) := by
      rw [ho _ hne]
      show Option.map Cursor.ready ((genK23Launch plan env σ₀ N E C A T).start _) = _
      rw [show k23FAg x = genAgent x.1 x.2.1 x.2.2 from rfl, hs]; rfl
    have hb' : ∀ j < T, ∃ b, (c.mem.cell (itrAddr N x.1 j (x.2.1 - 1))).readAs .bool = some b := by
      intro j hj
      rw [hm _ (fun y _ hw => by
        rcases hw with hw | ⟨-, cc, -, -, hw⟩
        · simp [LocT, itrAddr] at hw
        · simp [itrAddr, cpmA] at hw)]
      exact hb x.1 x.2.1 hr h1 hbx j hj
    have hx' : ∀ k, ∃ z, (c.mem.cell (exA x.1 x.2.1 x.2.2 k)).readAs .int = some z := by
      intro k
      rw [hm _ (fun y hy hw => by
        rcases hw with hw | ⟨-, cc, -, -, hw⟩
        · have hw' : Space.«local» ⟨x.1, [x.2.1]⟩ x.2.2 = Space.«local» ⟨y.1, [y.2.1]⟩ y.2.2 := hw
          simp only [Space.local.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at hw'
          exact hne y hy (by simp only [k23FAg, hw'.1.1, hw'.1.2, hw'.2])
        · simp [exA, cpmA] at hw)]
      exact hx x.1 x.2.1 x.2.2 hr h1 hbx htx k
    obtain ⟨sched', c', run', ht, hp, ho', hm'⟩ := genK23G_arrive plan env σ₀ hN hS hTC run hr h1 hbx htx hs hpc hb' hx'
    refine ⟨sched', c', run', ?_, ?_, ?_, ?_⟩
    · rw [ht, htr, List.map_cons, List.reverse_cons]; rfl
    · intro y hy
      rcases List.mem_cons.1 hy with rfl | hy
      · exact hp
      · rw [ho' _ (hne y hy).symm]; exact hq y hy
    · intro b hb''
      rw [ho' b (hb'' x List.mem_cons_self)]
      exact ho b (fun y hy => hb'' y (List.mem_cons_of_mem _ hy))
    · intro q hq'
      rw [hm' q (hq' x List.mem_cons_self)]
      exact hm q (fun y hy => hq' y (List.mem_cons_of_mem _ hy))

/-! ## Phase B: every `DD:114` return -/

/-- CANDIDATE (round 90 F). **Phase B at every size.** After phase A for all of `k23GAll N`, a run
takes each thread of `ys` through its `DD:114` return: each wait fires, because the CTA's phase
object counts its `128` arrivals (`k23G_count128`). The trace is the arrivals followed by those
returns; each thread of `ys` is ready at `qB115`, every other CTA `bx ≥ 1` thread at `qB114`, every
thread outside these CTAs at its start; every cell outside the write bounds keeps its value. -/
theorem genK23G_phaseB (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hσ : σ₀.numRanks = N)
    (hTC : T + C + 32 < 2^31) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hb : ∀ r bx, r < N → 1 ≤ bx → bx < N + 1 → ∀ j < T, ∃ b, (σ.cell (itrAddr N r j (bx - 1))).readAs .bool = some b)
    (hx : ∀ r bx tx, r < N → 1 ≤ bx → bx < N + 1 → tx < 128 → ∀ k, ∃ z, (σ.cell (exA r bx tx k)).readAs .int = some z) :
    ∀ ys : List (Nat × Nat × Nat), ys.Nodup → (∀ y ∈ ys, y ∈ k23GAll N) →
    ∃ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c ∧
      c.trace = ((k23GAll N).map k23FArr).reverse ++ (ys.map k23FRet).reverse ∧
      (∀ y ∈ ys, c.pc (k23FAg y) = some (.ready (.ok (qB115 N E C A T y.1 y.2.1 y.2.2)))) ∧
      (∀ x ∈ k23GAll N, x ∉ ys → c.pc (k23FAg x) = some (.ready (.ok (qB114 N E C A T x.1 x.2.1 x.2.2)))) ∧
      (∀ b, (∀ x ∈ k23GAll N, b ≠ k23FAg x) → c.pc b = ((genK23Launch plan env σ₀ N E C A T).initial σ).pc b) ∧
      ∀ q, (∀ x ∈ k23GAll N, ¬ StartW C x.1 x.2.1 x.2.2 q) → c.mem.cell q = σ.cell q
  | [], _, _ => by
    obtain ⟨sched, c, run, htr, hq, ho, hm⟩ :=
      genK23G_phaseA plan env σ₀ hN hS hσ hTC hb hx (k23GAll N) (k23GAll_nodup N) (fun x hx => hx)
    exact ⟨sched, c, run, by rw [htr, List.map_nil, List.reverse_nil, List.append_nil],
      fun _ h => absurd h List.not_mem_nil, fun x hx _ => hq x hx, ho, hm⟩
  | y :: ys, hd, hall => by
    obtain ⟨hyn, hd'⟩ := List.nodup_cons.1 hd
    obtain ⟨sched, c, run, htr, hq, hw, ho, hm⟩ :=
      genK23G_phaseB plan env σ₀ hN hS hσ hTC hro hb hx ys hd' (fun z hz => hall z (List.mem_cons_of_mem _ hz))
    have hyA := hall y List.mem_cons_self
    obtain ⟨hr, h1, hbx, htx⟩ := mem_k23GAll.1 hyA
    have hcnt : 128 ≤ Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount c.trace (c114 y.1 y.2.1) := by
      rw [htr]; exact k23G_count128 plan env σ₀ hro hr h1 hbx ys
    obtain ⟨sched', c', run', ht, hp, ho', hm'⟩ := genK23G_return plan env σ₀ hN run hr hbx htx (hw y hyA hyn) hcnt
    have hne : ∀ z : Nat × Nat × Nat, z ≠ y → k23FAg z ≠ k23FAg y := fun z hz => k23FAg_ne hz
    refine ⟨sched', c', run', ?_, ?_, ?_, ?_, ?_⟩
    · rw [ht, htr, List.map_cons, List.reverse_cons, List.append_assoc]; rfl
    · intro z hz
      rcases List.mem_cons.1 hz with rfl | hz
      · exact hp
      · rw [ho' _ (hne z (fun h => hyn (h ▸ hz)))]; exact hq z hz
    · intro x hx hxn
      rw [ho' _ (hne x (fun h => hxn (h ▸ List.mem_cons_self)))]
      exact hw x hx (fun h => hxn (List.mem_cons_of_mem _ h))
    · intro b hb'
      rw [ho' b (hb' y hyA)]
      exact ho b hb'
    · intro q hq'; rw [hm' q]; exact hm q hq'

/-! ## Phase C: every CTA `bx ≥ 1` thread finishes -/

/-- Round 90 F. The cells a CTA `bx ≥ 1` schedule may change: `channel_prefix_matrix` cells and the
local cells of CTA `bx ≥ 1` threads. -/
def K23GRestW (N : Nat) (q : Addr) : Prop :=
  q.region = ⟨"channel_prefix_matrix"⟩ ∨ ∃ x ∈ k23GAll N, LocT x.1 x.2.1 x.2.2 q

theorem k23G_startW_restW {N C : Nat} {x : Nat × Nat × Nat} (hx : x ∈ k23GAll N) {q : Addr}
    (h : StartW C x.1 x.2.1 x.2.2 q) : K23GRestW N q := by
  rcases h with h | ⟨-, cc, -, -, rfl⟩
  · exact .inr ⟨x, hx, h⟩
  · exact .inl rfl

/-- CANDIDATE (round 90 F). **Phase C at every size.** After phases A and B, a run takes each thread
of `zs` through its tail segment to `.finish`: a thread `tx ≠ 0` by `genK23_seg115_ok_ne`, thread
`0` by `genK23_tailB_seg0_x` (under `K23ExchCounts` for its CTA, `K23Range` and the
`is_token_in_rank` boolean premise at `σ`, with `K23LinkB` from `genK23J_linkB`). Each thread of
`zs` has finished, every other CTA `bx ≥ 1` thread is ready at `qB115`, every thread outside these
CTAs is at its start, and every cell outside `K23GRestW N` keeps its value in `σ`. -/
theorem genK23G_phaseC (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hσ : σ₀.numRanks = N)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hTC : T + C + 32 < 2^31)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState} (hR : K23Range N E A B σ)
    (hb : ∀ r bx, r < N → 1 ≤ bx → bx < N + 1 → ∀ j < T, ∃ b, (σ.cell (itrAddr N r j (bx - 1))).readAs .bool = some b)
    (hx : ∀ r bx tx, r < N → 1 ≤ bx → bx < N + 1 → tx < 128 → ∀ k, ∃ z, (σ.cell (exA r bx tx k)).readAs .int = some z)
    (hX : ∀ r bx, r < N → 1 ≤ bx → bx < N + 1 → K23ExchCounts C T r bx σ) :
    ∀ zs : List (Nat × Nat × Nat), zs.Nodup → (∀ z ∈ zs, z ∈ k23GAll N) →
    ∃ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c ∧
      (∀ z ∈ zs, c.pc (k23FAg z) = none) ∧
      (∀ x ∈ k23GAll N, x ∉ zs → c.pc (k23FAg x) = some (.ready (.ok (qB115 N E C A T x.1 x.2.1 x.2.2)))) ∧
      (∀ b, (∀ x ∈ k23GAll N, b ≠ k23FAg x) → c.pc b = ((genK23Launch plan env σ₀ N E C A T).initial σ).pc b) ∧
      ∀ q, ¬ K23GRestW N q → c.mem.cell q = σ.cell q
  | [], _, _ => by
    obtain ⟨sched, c, run, -, hq, -, ho, hm⟩ :=
      genK23G_phaseB plan env σ₀ hN hS hσ hTC hro hb hx (k23GAll N) (k23GAll_nodup N) (fun x hx => hx)
    exact ⟨sched, c, run, fun _ h => absurd h List.not_mem_nil, fun x hx _ => hq x hx, ho,
      fun q hq => hm q (fun x hx hw => hq (k23G_startW_restW hx hw))⟩
  | z :: zs, hd, hall => by
    obtain ⟨hzn, hd'⟩ := List.nodup_cons.1 hd
    obtain ⟨sched, c, run, hq, hw, ho, hm⟩ :=
      genK23G_phaseC plan env σ₀ hN hS hσ hP hNE hTC hro hR hb hx hX zs hd'
        (fun y hy => hall y (List.mem_cons_of_mem _ hy))
    have hzA := hall z List.mem_cons_self
    obtain ⟨hr, h1, hbx, htx⟩ := mem_k23GAll.1 hzA
    have hpz := hw z hzA hzn
    -- the tail segment runs, and changes only `channel_prefix_matrix` cells
    obtain ⟨m, hseg, hkeep⟩ : ∃ m, (((genK23Launch plan env σ₀ N E C A T).program (k23FAg z)).segment
        (.ok (qB115 N E C A T z.1 z.2.1 z.2.2))).run c.mem = some m ∧
        ∀ q : Addr, q.region ≠ ⟨"channel_prefix_matrix"⟩ → m.cell q = c.mem.cell q := by
      by_cases h0 : z.2.2 = 0
      · obtain ⟨a, b, t⟩ := z
        change t = 0 at h0
        subst h0
        obtain ⟨m, hseg, -, hk⟩ := genK23_tailB_seg0_x plan env σ₀ hN hS hP hNE hro hTC hR run
          (genK23J_linkB plan env σ₀ hS run) hr h1 hbx (hb a b hr h1 hbx) (hX a b hr h1 hbx) hpz
        exact ⟨m, hseg, hk⟩
      · exact ⟨c.mem, genK23_seg115_ok_ne plan env σ₀ hr hbx htx h0 c.mem, fun _ _ => rfl⟩
    obtain ⟨c', run', hp, -, hmem, ho'⟩ := genK23G_finish plan env σ₀ hN run hr hbx htx hpz hseg
    have hne : ∀ y : Nat × Nat × Nat, y ≠ z → k23FAg y ≠ k23FAg z := fun y hy => k23FAg_ne hy
    refine ⟨_, c', run', ?_, ?_, ?_, ?_⟩
    · intro y hy
      rcases List.mem_cons.1 hy with rfl | hy
      · exact hp
      · rw [ho' _ (hne y (fun h => hzn (h ▸ hy)))]; exact hq y hy
    · intro x hx hxn
      rw [ho' _ (hne x (fun h => hxn (h ▸ List.mem_cons_self)))]
      exact hw x hx (fun h => hxn (List.mem_cons_of_mem _ h))
    · intro b hb'
      rw [ho' b (hb' z hzA)]
      exact ho b hb'
    · intro q hq'
      rw [hmem, hkeep q (fun h => hq' (.inl h))]
      exact hm q hq'

/-! ## The CTAs `bx ≥ 1` complete, at every size -/

/-- CANDIDATE (round 90 F). **Completion of every CTA `bx ≥ 1`, at every `N`, `C` and initial
memory.** Under the launch premises (`hN`, `K23Sizes`, `σ₀.numRanks = N`, `K23Plan`, `N ≤ E`,
`T + C + 32 < 2^31`, `K23Roster`) and the input premises at `σ` (`K23Range`, the
`is_token_in_rank` booleans `hb`, the exchange integers `hx`, `K23ExchCounts` for every CTA
`bx ≥ 1`), there is a run from `σ` in which every thread of every CTA `bx ≥ 1` has finished, every
CTA 0 thread is still at its start, and every cell that is not a `channel_prefix_matrix` cell and not
a local cell of a CTA `bx ≥ 1` thread keeps its value in `σ`. Each `DD:114` wait fired in it. -/
theorem genK23G_rest_complete (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hσ : σ₀.numRanks = N)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hTC : T + C + 32 < 2^31)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState} (hR : K23Range N E A B σ)
    (hb : ∀ r bx, r < N → 1 ≤ bx → bx < N + 1 → ∀ j < T, ∃ b, (σ.cell (itrAddr N r j (bx - 1))).readAs .bool = some b)
    (hx : ∀ r bx tx, r < N → 1 ≤ bx → bx < N + 1 → tx < 128 → ∀ k, ∃ z, (σ.cell (exA r bx tx k)).readAs .int = some z)
    (hX : ∀ r bx, r < N → 1 ≤ bx → bx < N + 1 → K23ExchCounts C T r bx σ) :
    ∃ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c ∧
      (∀ r bx tx, r < N → 1 ≤ bx → bx < N + 1 → tx < 128 → c.pc (genAgent r bx tx) = none) ∧
      (∀ r tx, c.pc (genAgent r 0 tx) = ((genK23Launch plan env σ₀ N E C A T).initial σ).pc (genAgent r 0 tx)) ∧
      ∀ q, ¬ K23GRestW N q → c.mem.cell q = σ.cell q := by
  obtain ⟨sched, c, run, hfin, -, ho, hm⟩ :=
    genK23G_phaseC plan env σ₀ hN hS hσ hP hNE hTC hro hR hb hx hX (k23GAll N) (k23GAll_nodup N) (fun x hx => hx)
  refine ⟨sched, c, run, fun r bx tx hr h1 hbx htx => hfin (r, bx, tx) (mem_k23GAll.2 ⟨hr, h1, hbx, htx⟩),
    fun r tx => ho _ (fun x hx he => ?_), hm⟩
  have := (genAgent_inj he).2.1
  have := (mem_k23GAll.1 hx).2.1
  omega

#axiomsClean k23G_seg_frame
#axiomsClean genK23G_arrive
#axiomsClean genK23G_return
#axiomsClean genK23G_finish
#axiomsClean k23GAll_nodup
#axiomsClean mem_k23GAll
#axiomsClean k23GAll_count
#axiomsClean k23G_count128
#axiomsClean genK23G_phaseA
#axiomsClean genK23G_phaseB
#axiomsClean k23G_startW_restW
#axiomsClean genK23G_phaseC
#axiomsClean genK23G_rest_complete
#print axioms genK23G_rest_complete

end VeriTile.Bench.DeepEP.GeneratedK23
