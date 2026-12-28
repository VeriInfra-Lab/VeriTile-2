import bench.tilelang.deepep_v1.GeneratedK23Wit

/-! # #2597 K23, round 89 C: the `DD:70` trace premise `tr` at the `N = 2` witness memories

UNSIGNED, CANDIDATE, NO CLAIM. It states no ledger result, changes no signed statement and no
frozen definition, and changes no earlier statement: every theorem here is new.

**Item 7 of "K23 remaining".** The post-store theorems at `N = 2` (`genK23_order70_postStore_N2_itr`
on `itrBool oneMem`, and the order theorem `genK23_order70F` at `itrBool zeroMem`) assume a trace
premise `tr`: some CTA 0 thread's `DD:70` return `BlocksCut.half true 0 (128 * 2) 3` is in the
trace. The item asked for a committed run in which it is.

**Finding: on these memories the premise needs a write that the kernel does not make.** The
`DD:70` call of a thread `tx < N` first releases the word `barrier_signal[r]` of peer `tx` (DL-140):
the event `BlocksCut.wordRelease`, an adding bump on the word counter `.word w`. `Fire.bump` fires it
only when `count? (.word w)`, that is `(cell w).readAs .nat`, is `some`. In `zeroMem`, `oneMem` and
their `itrBool` twins every cell is an `int` cell (or a `bool` one), so `readAs .nat` is `none`
(`itrBool_oneMem_notNat`, `itrBool_zeroMem_notNat`). By `genK23_order70F`, `tr` puts the release
of thread `(0, 0, 0)` into the trace (`k23Rel00_mid`). So, in every run that satisfies `tr`, some
earlier step changed the word `k23W00` before that release fired (`genK23_N2_tr_wordWritten`, no
premise beyond `K23Range` and the word not being a `nat` cell). Under the frame premise
`K23SigFrame` (no step but that release changes the word before it fires), `tr` is unsatisfiable
there (`genK23_N2_itrOne_tr_false`, `genK23_N2_itrZero_tr_false`). `K23SigFrame` is not proved
here: it needs segment and group write frames for `barrier_signal`, as `genK23_nt_frameS` gives
for `num_tokens_*`.

So no committed run of these memories fires the `DD:70` wait unless some step writes a `nat` into
`k23W00`; the kernel's code has no such step (informal, `K23SigFrame`). The witness memories model
the barrier words as `int` cells, while the release reads them as `nat` counters. A witness for `tr`
needs a memory whose `barrier_signal` words are `nat` cells: `sigNat σ` below, with the post-store
twin `genK23_order70_postStore_N2_sig` on `sigNat (itrBool oneMem)`. The run that satisfies `tr`
there is not constructed: it needs the same `barrier_signal` frame (the word must still be a `nat`
cell when the release fires), the `.ok` start of all 256 CTA 0 threads, and the segment and group
steps of each thread through `DD:70`. -/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap

/-- Round 89 C. The `DD:70` release word of thread `0` of CTA 0 on rank `0`: `barrier_signal[0]`
on rank `0` (`BlocksCut.wordOn`, stride `1`). -/
def k23W00 : Addr := BlocksCut.wordOn (view 0 "barrier_signal" [2]).base 1 0 0

/-- Round 89 C. The trace entry of that release. -/
def k23Rel00 : Agent × Event :=
  (genAgent 0 0 0, BlocksCut.wordRelease (view 0 "barrier_signal" [2]).base 1 0 0)

/-- Round 89 C. The release is an entry of `k23Mid 2 2 0 0`, the entries `genK23_order70F` puts
before every `DD:70` return. -/
theorem k23Rel00_mid : k23Rel00 ∈ k23Mid 2 2 0 0 := by
  rw [k23Mid, if_pos (by norm_num)]
  exact List.mem_cons_of_mem _ (List.mem_append_right _ (List.mem_singleton_self _))

/-- Round 89 C. The release is an adding bump on the word counter of `k23W00`. -/
theorem k23Rel00_event : k23Rel00.2 = .bump ⟨.word k23W00, .add, 1, .atomic .sys .release⟩ := rfl

/-- Round 89 C. **The first step that adds an entry.** If an entry is in the trace at the end of a
run and not at its start, some step of the run adds it. -/
theorem Run.k23_first {P : Type} {l : Launch P} {s f : Config P} {sched : Schedule}
    (run : Run l s sched f) {y : Agent × Event} :
    y ∈ f.trace → y ∉ s.trace →
      ∃ sch c ch c', Run l s sch c ∧ step l c ch c' ∧ y ∉ c.trace ∧ y ∈ c'.trace := by
  induction run with
  | nil => intro hy hn; exact absurd hy hn
  | @cons s t u ch cs st _ ih =>
    intro hy hn
    by_cases ht : y ∈ t.trace
    · exact ⟨[], s, ch, t, .nil _, st, hn, ht⟩
    · obtain ⟨sch, c, ch', c', r1, st', h1, h2⟩ := ih hy ht
      exact ⟨ch :: sch, c, ch', c', .cons st r1, st', h1, h2⟩

/-- Round 89 C. **A step that adds an adding bump on a word reads that word as a `nat`.** At a
configuration whose waiting groups are `CASGroup`s, a step that adds the entry `y`, an adding bump
on the word counter of `p`, fires it through `Fire.bump` or `Fire.discardAdd`, so `p` is a `nat`
cell there. Segments and deliveries add no such entry. -/
theorem k23_step_word_read {P : Type} {l : Launch P} {c c' : Config P} {ch : Choice}
    (st : step l c ch c') (hcas : ∀ a h t k, c.pc a = some (.waiting h t k) → CASGroup h t)
    {y : Agent × Event} (hn : y ∉ c.trace) (hy : y ∈ c'.trace)
    {p : Addr} {n : Nat} {m : Dist.Mode} (he : y.2 = .bump ⟨.word p, .add, n, m⟩) :
    ∃ old, (c.mem.cell p).readAs .nat = some old := by
  cases st with
  | segment atPC code owner access success =>
    exfalso; apply hn
    simpa [Machine.trace, List.filterMap_append, Occurrence.event?] using hy
  | @deliver pre post o b old outstanding bound counter ordered disj access free =>
    exfalso
    have htr : Machine.trace { c.toMachine with
        history := c.history ++ [.delivered o.owner o.transfer o.start] } =
        c.trace ++ [(o.owner, .complete o.transfer)] := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    have hy' : y ∈ c.trace ++ [(o.owner, .complete o.transfer)] := by
      rw [← htr]; exact hy
    rcases List.mem_append.1 hy' with h1 | h1
    · exact hn h1
    · rw [List.mem_singleton] at h1; subst h1; cases he
  | @fire a h t k final values atPC owned events =>
    obtain ⟨hh, -⟩ := FireGroup.k23Shape events
    have htr : final.trace = c.trace ++ (h :: t).map (fun x => (x.actor, x.event)) := by
      simp [Machine.trace, hh, List.filterMap_append, Occurrence.event?, List.filterMap_map]
    have hy' : y ∈ c.trace ++ (h :: t).map (fun x => (x.actor, x.event)) := by
      rw [← htr]; exact hy
    rcases List.mem_append.1 hy' with h1 | h1
    · exact absurd h1 hn
    obtain ⟨x, hx, rfl⟩ := List.mem_map.1 h1
    simp only at he
    rcases hcas a h t k atPC with rfl | ⟨a', p', ex, nx, sc, ro, wo, rfl, rfl, -, -⟩
    · rw [List.mem_singleton] at hx
      subst hx
      cases events with
      | cons acc avail ord fire rest =>
        cases fire with
        | bump a b old read =>
          cases he
          exact ⟨old, read rfl⟩
        | discardAdd a q n' m' old read =>
          simp only [Event.bump.injEq, Bump.mk.injEq, Counter.word.injEq] at he
          obtain ⟨rfl, -⟩ := he
          exact ⟨old, read⟩
        | load => cases he
        | store => cases he
        | update => cases he
        | fence => cases he
        | wait => cases he
        | initiate => cases he
    · simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
      rcases hx with rfl | rfl
      · cases he
      · simp only [Event.bump.injEq, Bump.mk.injEq] at he
        exact absurd he.2.1 (by decide)

/-- Round 89 C. **The frame premise on the release word** (named, not proved): in every run from
`σ`, until the `DD:70` release of thread `(0, 0, 0)` is in the trace, the word `k23W00` holds its
initial content. In the kernel no segment writes `barrier_signal` (its code stores into it only at
the `DD:70` sites) and no other group member writes that word; proving it needs the segment and
group write frames for `barrier_signal`, as `genK23_nt_frameS` gives for `num_tokens_*`. -/
def K23SigFrame (l : Dist.Launch (Except String Cursor)) (σ : DistState) : Prop :=
  ∀ sched c, Run l (l.initial σ) sched c → k23Rel00 ∉ c.trace → c.mem.cell k23W00 = σ.cell k23W00

/-- CANDIDATE (round 89 C). **`tr` needs a write of the release word.** At `N = 2`, from every
memory `σ` in the int32 range whose word `k23W00` is not a `nat` cell, every run whose trace holds a
CTA 0 `DD:70` return has a prefix, before the `DD:70` release of thread `(0, 0, 0)`, at which
`k23W00` no longer holds its initial content. No premise on the run. -/
theorem genK23_N2_tr_wordWritten (e : Dist.Launch Unit) (σ₀ : DistState) {σ : DistState} {B : Nat}
    (hR : K23Range 2 2 1 B σ) (hw : (σ.cell k23W00).readAs .nat = none)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
      ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial σ) sched f)
    {r tx : Nat} (hr : r < 2) {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * 2) 3) :: post) :
    ∃ sch c, Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial σ) sch c ∧
      k23Rel00 ∉ c.trace ∧ c.mem.cell k23W00 ≠ σ.cell k23W00 := by
  have hmid := genK23_order70F k23N2Plan (k23N2Env e) σ₀ k23N2_hN k23N2_sizes (k23Plan_sat 2 1 1)
    (by norm_num) (k23N2_roster_sat e σ₀) hR run hr tr
  have hin : k23Rel00 ∈ f.trace := by
    rw [tr]; exact List.mem_append_left _ (hmid 0 0 (by norm_num) (by norm_num) _ k23Rel00_mid)
  obtain ⟨sch, c, ch, c', r1, st, h1, h2⟩ := Run.k23_first run hin (by simp [Launch.initial, Machine.trace])
  have hcas : ∀ a h t k, c.pc a = some (.waiting h t k) → CASGroup h t := fun a h t k hpc =>
    genK23_casReach_all k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1 a h t k ((run_reach r1).1 a _ hpc)
  obtain ⟨old, hold⟩ := k23_step_word_read st hcas h1 h2 k23Rel00_event
  refine ⟨sch, c, r1, h1, fun heq => ?_⟩
  rw [heq, hw] at hold
  cases hold

/-- CANDIDATE (round 89 C). **Under `K23SigFrame`, `tr` is unsatisfiable** at `N = 2` from every
memory in the int32 range whose word `k23W00` is not a `nat` cell. -/
theorem genK23_N2_tr_false (e : Dist.Launch Unit) (σ₀ : DistState) {σ : DistState} {B : Nat}
    (hR : K23Range 2 2 1 B σ) (hw : (σ.cell k23W00).readAs .nat = none)
    (hF : K23SigFrame (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) σ)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
      ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial σ) sched f)
    {r tx : Nat} (hr : r < 2) {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * 2) 3) :: post) : False := by
  obtain ⟨sch, c, r1, h1, h2⟩ := genK23_N2_tr_wordWritten e σ₀ hR hw run hr tr
  exact h2 (hF sch c r1 h1)

/-- Round 89 C. No cell of `itrBool σ` is a `nat` cell when none of `σ` is. -/
theorem itrBool_notNat {σ : DistState} (h : ∀ p, (σ.cell p).readAs .nat = none) (p : Addr) :
    ((itrBool σ).cell p).readAs .nat = none := by
  show (if p.region = ⟨"is_token_in_rank"⟩ then VeriTile.Triton.MemCell.of .bool Bool.true
    else σ.cell p).readAs .nat = none
  split
  · rfl
  · exact h p

/-- Round 89 C. `itrBool oneMem` has no `nat` cell. -/
theorem itrBool_oneMem_notNat (p : Addr) : ((itrBool oneMem).cell p).readAs .nat = none :=
  itrBool_notNat (fun _ => rfl) p

/-- Round 89 C. `itrBool zeroMem` has no `nat` cell. -/
theorem itrBool_zeroMem_notNat (p : Addr) : ((itrBool zeroMem).cell p).readAs .nat = none :=
  itrBool_notNat (fun _ => rfl) p

/-- CANDIDATE (round 89 C). **`genK23_N2_tr_wordWritten` on `itrBool oneMem`**, the memory of
`genK23_order70_postStore_N2_itr`, with no premise. -/
theorem genK23_N2_itrOne_tr_wordWritten (e : Dist.Launch Unit) (σ₀ : DistState)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
      ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial (itrBool oneMem)) sched f)
    {r tx : Nat} (hr : r < 2) {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * 2) 3) :: post) :
    ∃ sch c, Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial (itrBool oneMem)) sch c ∧
      k23Rel00 ∉ c.trace ∧ c.mem.cell k23W00 ≠ (itrBool oneMem).cell k23W00 :=
  genK23_N2_tr_wordWritten e σ₀ k23N2_itrOneRange (itrBool_oneMem_notNat _) run hr tr

/-- CANDIDATE (round 89 C). **`genK23_N2_tr_wordWritten` on `itrBool zeroMem`**, with no premise. -/
theorem genK23_N2_itrZero_tr_wordWritten (e : Dist.Launch Unit) (σ₀ : DistState)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
      ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial (itrBool zeroMem)) sched f)
    {r tx : Nat} (hr : r < 2) {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * 2) 3) :: post) :
    ∃ sch c, Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial (itrBool zeroMem)) sch c ∧
      k23Rel00 ∉ c.trace ∧ c.mem.cell k23W00 ≠ (itrBool zeroMem).cell k23W00 :=
  genK23_N2_tr_wordWritten e σ₀ k23N2_itrZeroRange (itrBool_zeroMem_notNat _) run hr tr

/-- CANDIDATE (round 89 C). **Under `K23SigFrame`, no run from `itrBool oneMem` satisfies `tr`**, so
`genK23_order70_postStore_N2_itr` is vacuous under that premise. -/
theorem genK23_N2_itrOne_tr_false (e : Dist.Launch Unit) (σ₀ : DistState)
    (hF : K23SigFrame (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) (itrBool oneMem))
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
      ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial (itrBool oneMem)) sched f)
    {r tx : Nat} (hr : r < 2) {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * 2) 3) :: post) : False :=
  genK23_N2_tr_false e σ₀ k23N2_itrOneRange (itrBool_oneMem_notNat _) hF run hr tr

/-- CANDIDATE (round 89 C). **Under `K23SigFrame`, no run from `itrBool zeroMem` satisfies `tr`.** -/
theorem genK23_N2_itrZero_tr_false (e : Dist.Launch Unit) (σ₀ : DistState)
    (hF : K23SigFrame (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) (itrBool zeroMem))
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
      ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial (itrBool zeroMem)) sched f)
    {r tx : Nat} (hr : r < 2) {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * 2) 3) :: post) : False :=
  genK23_N2_tr_false e σ₀ k23N2_itrZeroRange (itrBool_zeroMem_notNat _) hF run hr tr

/-! ## A memory whose release words are `nat` cells

`sigNat σ` is `σ` with every `barrier_signal` cell the `nat` `0`, the DL-140 word counters as the
release reads them. The refutation above does not apply there (`sigNat_word`), and the post-store
theorem has a twin on `sigNat (itrBool oneMem)`. Whether `tr` is satisfiable there is not shown:
it needs a run that takes all 256 CTA 0 threads through `DD:70`, which is not constructed here. -/

/-- Round 89 C. The memory `σ` with every `barrier_signal` cell the `nat` `0`. -/
def sigNat (σ : DistState) : DistState :=
  {σ with cell := fun a => if a.region = ⟨"barrier_signal"⟩ then VeriTile.Triton.MemCell.of .nat 0
    else σ.cell a}

theorem sigNat_ne (σ : DistState) {a : Addr} (h : a.region ≠ ⟨"barrier_signal"⟩) :
    (sigNat σ).cell a = σ.cell a := by simp [sigNat, h]

/-- Round 89 C. At `sigNat σ` the release word `k23W00` is the `nat` `0`. -/
theorem sigNat_word (σ : DistState) : ((sigNat σ).cell k23W00).readAs .nat = some 0 := by
  simp [sigNat, k23W00, BlocksCut.wordOn, view]

theorem sig_ne_col {a : Addr} (h : a.region ∈ k23ColRegions) : a.region ≠ ⟨"barrier_signal"⟩ := by
  intro he; rw [he] at h; simp [k23ColRegions] at h

theorem sig_ne_nt {a : Addr} (h : ¬ NotNT a) : a.region ≠ ⟨"barrier_signal"⟩ := by
  intro he; exact h (.inr (by rw [he]; simp [k23NT]))

/-- Round 89 C. The stored value of a global cell is the same at `sigNat σ` and at `σ`. -/
theorem k23SV_sigNat (N E : Nat) (σ : DistState) {q : Addr} {t : Nat} (hq : q.space = .global t) :
    k23SV N E (sigNat σ) q = k23SV N E σ q := by
  simp only [k23SV, k23SrcAddr, hq]
  split <;> rw [sigNat_ne _ (by simp)]

/-- CANDIDATE (round 89 C). **The int32 range holds of `sigNat (itrBool oneMem)` at `N = 2`** with
`B = 1`: it reads no `barrier_signal` cell. -/
theorem k23N2_sigOneRange : K23Range 2 2 1 1 (sigNat (itrBool oneMem)) := by
  obtain ⟨h1, h2, h3, h4⟩ := k23N2_itrOneRange
  exact ⟨fun r tx q hr htx hq => by rw [sigNat_ne _ (sig_ne_col (k23Col_region hq))]; exact h1 r tx q hr htx hq,
    fun q hq => by rw [sigNat_ne _ (sig_ne_nt hq)]; exact h2 q hq, h3, h4⟩

/-- CANDIDATE (round 89 C). **`genK23_order70_postStore_N2_itr` on `sigNat (itrBool oneMem)`**:
the same conclusion (stored value the int32 `1`) from the memory whose release words are `nat`
cells. Its premise `tr` is not shown satisfiable. -/
theorem genK23_order70_postStore_N2_sig (e : Dist.Launch Unit) (σ₀ : DistState)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
      ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial (sigNat (itrBool oneMem))) sched f)
    {r tx : Nat} (hr : r < 2) {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * 2) 3) :: post)
    {r' tx' : Nat} (hr' : r' < 2) (htx' : tx' < 128)
    (hpre : K23Pre87 2 2 r' tx' f.trace (f.pc (genAgent r' 0 tx'))) :
    (tx' < 2 / 2 → ∀ j < 2, f.mem.cell (pebAddr 2 2 r' tx' j) = .of .int (1 : Int)) ∧
    (tx' = r' → ∀ j < 2, f.mem.cell (prbAddr 2 r' tx' j) = .of .int (1 : Int)) := by
  obtain ⟨h1, h2⟩ := genK23_order70_postStore_closedF _ _ σ₀ k23N2_hN k23N2_sizes
    (k23Plan_sat 2 1 1) (by norm_num) (k23N2_roster_sat e σ₀) k23N2_sigOneRange run hr tr hr' htx' hpre
  have hv : ∀ q, q.space = .global r' → k23SV 2 2 (sigNat (itrBool oneMem)) q = .of .int (1 : Int) :=
    fun q hq => (k23SV_sigNat 2 2 _ hq).trans ((k23SV_itrBool 2 2 oneMem hq).trans (k23N2_oneRange.2 _))
  exact ⟨fun hlt j hj => (h1 hlt (by omega) j hj).trans (hv _ rfl),
    fun ht j hj => (h2 ht j hj).trans (hv _ rfl)⟩

#axiomsClean k23Rel00_mid
#axiomsClean Run.k23_first
#axiomsClean k23_step_word_read
#axiomsClean genK23_N2_tr_wordWritten
#axiomsClean genK23_N2_tr_false
#axiomsClean itrBool_notNat
#axiomsClean genK23_N2_itrOne_tr_wordWritten
#axiomsClean genK23_N2_itrZero_tr_wordWritten
#axiomsClean genK23_N2_itrOne_tr_false
#axiomsClean genK23_N2_itrZero_tr_false
#axiomsClean sigNat_word
#axiomsClean k23SV_sigNat
#axiomsClean k23N2_sigOneRange
#axiomsClean genK23_order70_postStore_N2_sig
#print axioms genK23_N2_tr_wordWritten
#print axioms genK23_order70_postStore_N2_sig
#print axioms genK23_N2_itrOne_tr_false

/-! ## Round 90 C: the word-initial premise, the frame reduced, the release enabled

Tier-A decision on #2597 (8167926264): K23 theorems about runs in which the `DD:70`/`DD:99`
waits fire take the named input premise `K23WordInit`, the K23 mirror of DL-167
`K24WordInitCounting`/`K24WordInitBound`: every `barrier_signal` word of every rank starts as a
counting-view (`nat`) cell below `2^32 - 2`, because K23 releases each word twice (`DD:70` and
patched `103`).

- `K23WordInit` holds at every `sigNat σ` (`sigNat_wordInit`), so at `sigNat (itrBool oneMem)` and
  `sigNat (itrBool zeroMem)`; it fails at `itrBool oneMem` and `itrBool zeroMem`
  (`itrBool_oneMem_not_wordInit`, `itrBool_zeroMem_not_wordInit`).
- `K23SigFrame` does not depend on the initial content of the word. It is reduced to two
  obligations on the reachable program states of the launch (`genK23_sigFrame_of`): no reachable
  segment writes `k23W00` (`K23SegBS`), and a member of a reachable group that writes `k23W00` is
  the release `k23Rel00` (`K23GrpBS`). Deliveries are excluded (`genK23_pending_nil`).
- Under `K23WordInit` and `K23SigFrame`, at every configuration of every run where thread
  `(0, 0, 0)` waits on its `DD:70` word release and the release is not yet in the trace, the
  release step is enabled and leaves the word `nat (n + 1)` (`genK23_N2_release_step`). On the
  int-celled memories this step is never enabled (round 89 C).
- The group obligation is discharged from the int32 range `K23Range` (`genK23_step_bsR`): CTA
  `bx ≥ 1` groups write no cell (`genK23_restNoWrite`), a CTA 0 entry in `k23Own3` that writes the
  word is `k23Rel00` (`k23Own3_w00`), and a CTA 0 thread past `k23Own3` is past its `DD:70` return,
  before which `genK23_order70F` puts `k23Rel00`. So at `N = 2` from `sigNat (itrBool oneMem)`,
  `K23SigFrame` needs only `K23SegBS` (`genK23_N2_sigOne_frame`), and so does the release step
  (`genK23_N2_sigOne_release_step`).
- Not proved: `K23SegBS`. The name-level segment footprint (`program_segment_writes_thread`) counts
  every operand of the remaining code, and `barrier_signal` is an operand of the `DD:61`/`DD:70`
  calls and of the patched `72` `T.ld`, which are cut sites a segment never runs. A bound by the
  statements a segment runs before its cut would discharge it.
- Not proved: that `tr` is satisfiable at `sigNat (itrBool oneMem)`; see the hand-back. -/

/-- Round 90 C. **`K23WordInit`, piece 1** (named input premise, tier A; mirrors DL-167
`K24WordInitCounting`): every `barrier_signal` word of every rank starts as a counting-view
(`nat`) cell. -/
def K23WordInitCounting (N : Nat) (σ : DistState) : Prop :=
  ∀ r t, r < N → t < N → ∃ n : Nat, σ.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat n

/-- Round 90 C. **`K23WordInit`, piece 2** (mirrors DL-167 `K24WordInitBound`): every
`barrier_signal` word starts below `2^32 - 2`, that is `2^32` minus the two releases this launch
makes into it, so neither release reaches `2^32`. -/
def K23WordInitBound (N : Nat) (σ : DistState) : Prop :=
  ∀ r t (n : Nat), r < N → t < N → σ.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat n →
    n < 2 ^ 32 - 2

/-- Round 90 C. **`K23WordInit`**: both pieces. -/
def K23WordInit (N : Nat) (σ : DistState) : Prop := K23WordInitCounting N σ ∧ K23WordInitBound N σ

theorem k23W00_eq : k23W00 = ⟨.global 0, ⟨"barrier_signal"⟩, 0⟩ := by
  simp [k23W00, BlocksCut.wordOn, view]

/-- CANDIDATE (round 90 C). **`K23WordInit` holds at every `sigNat σ`**, for every `N`. -/
theorem sigNat_wordInit (N : Nat) (σ : DistState) : K23WordInit N (sigNat σ) := by
  refine ⟨fun r t _ _ => ⟨0, by simp [sigNat]⟩, fun r t n _ _ h => ?_⟩
  have h' := congrArg (fun c => VeriTile.Triton.MemCell.readAs c .nat) h
  obtain rfl : 0 = n := by simpa [sigNat] using h'
  norm_num

/-- CANDIDATE (round 90 C). `K23WordInit` at `sigNat (itrBool oneMem)`, `N = 2`. -/
theorem k23N2_sigOne_wordInit : K23WordInit 2 (sigNat (itrBool oneMem)) := sigNat_wordInit 2 _

/-- CANDIDATE (round 90 C). `K23WordInit` at `sigNat (itrBool zeroMem)`, `N = 2`. -/
theorem k23N2_sigZero_wordInit : K23WordInit 2 (sigNat (itrBool zeroMem)) := sigNat_wordInit 2 _

/-- Round 90 C. A memory with no `nat` cell fails piece 1. -/
theorem not_wordInit_of_notNat {N : Nat} {σ : DistState} (hN : 0 < N)
    (h : ∀ p, (σ.cell p).readAs .nat = none) : ¬ K23WordInitCounting N σ := by
  intro hI
  obtain ⟨n, hn⟩ := hI 0 0 hN hN
  have h0 := h ⟨.global 0, ⟨"barrier_signal"⟩, 0⟩
  rw [hn] at h0
  simp at h0

/-- CANDIDATE (round 90 C). **The int-celled witness `itrBool oneMem` fails `K23WordInit`.** -/
theorem itrBool_oneMem_not_wordInit : ¬ K23WordInitCounting 2 (itrBool oneMem) :=
  not_wordInit_of_notNat (by norm_num) itrBool_oneMem_notNat

/-- CANDIDATE (round 90 C). **The int-celled witness `itrBool zeroMem` fails `K23WordInit`.** -/
theorem itrBool_zeroMem_not_wordInit : ¬ K23WordInitCounting 2 (itrBool zeroMem) :=
  not_wordInit_of_notNat (by norm_num) itrBool_zeroMem_notNat

/-- Round 90 C. Under `K23WordInit` the release word `k23W00` starts as `nat n`, `n < 2^32 - 2`. -/
theorem k23WordInit_w00 {N : Nat} {σ : DistState} (hN : 0 < N) (h : K23WordInit N σ) :
    ∃ n, σ.cell k23W00 = .of .nat n ∧ n < 2 ^ 32 - 2 := by
  obtain ⟨n, hn⟩ := h.1 0 0 hN hN
  exact ⟨n, by rw [k23W00_eq]; exact hn, h.2 0 0 n hN hN hn⟩

/-! ### `K23SigFrame` reduced to a segment and a group obligation -/

/-- Round 90 C. **The segment obligation** (named): no reachable segment writes `k23W00`. -/
def K23SegBS (l : Dist.Launch (Except String Cursor)) : Prop :=
  ∀ a pc, PCReach l a (.ready pc) → ∀ m, k23W00 ∉ ((l.program a).segment pc).writes m

/-- Round 90 C. **The group obligation** (named): a member of a reachable group that writes
`k23W00` is the `DD:70` release of thread `(0, 0, 0)`, as a trace entry. -/
def K23GrpBS (l : Dist.Launch (Except String Cursor)) : Prop :=
  ∀ a h t k, PCReach l a (.waiting h t k) → ∀ x ∈ h :: t, k23W00 ∈ x.event.writeCells →
    (x.actor, x.event) = k23Rel00

/-- Round 90 C. A fired group appends its members to the trace. -/
theorem FireGroup.k23Trace {P : Type} {l : Launch P} {b : Agent} {s final : Machine}
    {es : List Emission} {vs : List (Option VeriTile.Triton.MemCell)}
    (g : FireGroup l b s es final vs) : final.trace = s.trace ++ es.map (fun x => (x.actor, x.event)) := by
  obtain ⟨hh, -⟩ := FireGroup.k23Shape g
  simp [Machine.trace, hh, List.filterMap_append, Occurrence.event?, List.filterMap_map]

/-- Round 90 C. A step only appends to the trace. -/
theorem k23_step_trace {P : Type} {l : Launch P} {s t : Config P} {ch : Choice} (st : step l s ch t) :
    ∃ e, t.trace = s.trace ++ e := by
  cases st with
  | segment => exact ⟨[], by simp [Machine.trace, List.filterMap_append, Occurrence.event?]⟩
  | fire _ _ events => exact ⟨_, FireGroup.k23Trace events⟩
  | deliver => exact ⟨_, by simp [Machine.trace, List.filterMap_append, Occurrence.event?]; rfl⟩

/-- Round 90 C. A run only appends to the trace. -/
theorem k23_run_trace {P : Type} {l : Launch P} {s f : Config P} {cs : Schedule} (run : Run l s cs f) :
    ∃ e, f.trace = s.trace ++ e := by
  induction run with
  | nil => exact ⟨[], by simp⟩
  | cons st _ ih =>
    obtain ⟨e1, h1⟩ := k23_step_trace st
    obtain ⟨e2, h2⟩ := ih
    exact ⟨e1 ++ e2, by rw [h2, h1, List.append_assoc]⟩

/-- CANDIDATE (round 90 C). **One step keeps `k23W00`** unless it adds `k23Rel00`, under the two
obligations. -/
theorem genK23_step_bs (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σ : DistState}
    (hseg : K23SegBS (genK23Launch plan env σ₀ N E C A T))
    (hgrp : K23GrpBS (genK23Launch plan env σ₀ N E C A T))
    {xs : Schedule} {s t : Config (Except String Cursor)} {c : Choice}
    (r0 : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s)
    (st : step (genK23Launch plan env σ₀ N E C A T) s c t) (hn : k23Rel00 ∉ t.trace) :
    t.mem.cell k23W00 = s.mem.cell k23W00 := by
  have hR := run_reach r0
  cases st with
  | segment atPC code owner access success =>
    subst code
    exact (genK23_footReach_all plan env σ₀ N E C A T _ _ (hR.1 _ _ atPC)).frame _ _ success k23W00
      (fun hw => hseg _ _ (hR.1 _ _ atPC) _ hw)
  | @fire a h t' k final values atPC _ events =>
    refine events.cell_frame (fun x hx hw => hn ?_)
    have e := hgrp _ _ _ _ (hR.1 _ _ atPC) x hx hw
    have h2 := FireGroup.k23Trace events
    have h3 : k23Rel00 ∈ s.trace ++ (h :: t').map (fun x => (x.actor, x.event)) :=
      List.mem_append_right _ (List.mem_map.2 ⟨x, hx, e⟩)
    rw [← h2] at h3
    exact h3
  | deliver outstanding =>
    rw [genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) r0] at outstanding
    simp at outstanding

/-- CANDIDATE (round 90 C). **`K23SigFrame` from the segment and group obligations**, at every
generated launch with `N < 2^31` and every memory. No premise on the word's initial content: the
frame is about writes only. -/
theorem genK23_sigFrame_of (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σ : DistState}
    (hseg : K23SegBS (genK23Launch plan env σ₀ N E C A T))
    (hgrp : K23GrpBS (genK23Launch plan env σ₀ N E C A T)) :
    K23SigFrame (genK23Launch plan env σ₀ N E C A T) σ := by
  intro sched c run hn
  have H : ∀ {s ys f}, Run (genK23Launch plan env σ₀ N E C A T) s ys f → ∀ xs,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s →
      k23Rel00 ∉ f.trace → s.mem.cell k23W00 = σ.cell k23W00 → f.mem.cell k23W00 = σ.cell k23W00 := by
    intro s ys f run
    induction run with
    | nil => exact fun _ _ _ h => h
    | @cons s t u ch cs st rest ih =>
      intro xs r0 hf h0
      obtain ⟨ext, he⟩ := k23_run_trace rest
      have ht : k23Rel00 ∉ t.trace := fun h => hf (by rw [he]; exact List.mem_append_left _ h)
      exact ih (xs ++ [ch]) (k23Run_snoc r0 st) hf ((genK23_step_bs plan env σ₀ hN hseg hgrp r0 st ht).trans h0)
  exact H run [] (.nil _) hn rfl

/-- CANDIDATE (round 90 C). **Round 89 C's refutation with the frame replaced by the two
obligations**: at `itrBool oneMem`, under `K23SegBS` and `K23GrpBS`, no run satisfies `tr`. -/
theorem genK23_N2_itrOne_tr_false_of (e : Dist.Launch Unit) (σ₀ : DistState)
    (hseg : K23SegBS (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1))
    (hgrp : K23GrpBS (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1))
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
      ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial (itrBool oneMem)) sched f)
    {r tx : Nat} (hr : r < 2) {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * 2) 3) :: post) : False :=
  genK23_N2_itrOne_tr_false e σ₀
    (genK23_sigFrame_of k23N2Plan (k23N2Env e) σ₀ (by unfold int32Limit; omega) hseg hgrp) run hr tr

/-! ### The `bx ≥ 1` half of `K23GrpBS`

The round 87 chain (`resolveCut_noRdv` … `genK23_restNoRdv`) shows that every member of a group a
CTA `bx ≥ 1` thread reaches is a branch's signal-guard load or a `T.sync_threads` half on the CTA
phase object. Neither writes a memory cell (`Event.writeCells` is empty). The chain is copied here
for the predicate `NoWriteE`; only the two leaf cases change. So `K23GrpBS` reduces to its CTA 0
part `K23GrpBS0` (`genK23_grpBS_of0`). -/

/-- Round 90 C. An event that writes no memory cell. -/
def NoWriteE (e : Event) : Prop := ∀ q, q ∉ e.writeCells

/-- Round 90 C. The `T.sync_threads` events write no cell. -/
theorem noWrite_half (c : Cta) (threads k : Nat) : NoWriteE (SyncCut.half c threads k) := by
  intro q hq
  unfold SyncCut.half at hq
  split at hq <;> simp [Event.writeCells, SyncCut.phaseObject] at hq

/-- CANDIDATE (round 90 C, copy of round 87). **A cut at an `NCB5` site writes no cell**: it is a
branch's signal-guard load or the `T.sync_threads` event on the CTA phase object. -/
theorem resolveCut_noWrite {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {x : Emission} {xs : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hs : Macro.anyNested k23CQ5 s = Bool.false) (h : q.resolveCut s a layout = .ok (.emitGroup x xs k)) :
    ∀ y ∈ x :: xs, NoWriteE y.event := by
  obtain ⟨hn, -, -, hrq, hbq⟩ := nc5_head hs
  have guard : ∀ {p reading mode}, q.guardCut s a p reading mode = .ok (.emitGroup x xs k) →
      ∀ y ∈ x :: xs, NoWriteE y.event := by
    intro p reading mode hg
    obtain ⟨-, c, yes, no, -, he⟩ := Cursor.guardCut_eq hg
    obtain ⟨kg, he', -⟩ := Cursor.signalGuard_shape a p mode (q.guardValue p reading c)
      (fun b => .ok {q with todo := (if b then yes else no) ++ q.todo})
    rw [he'] at he
    simp only [Next.emitGroup.injEq] at he
    obtain ⟨rfl, rfl, -⟩ := he
    intro y hy q hq
    simp only [List.mem_singleton] at hy
    subst hy
    simp [Event.writeCells] at hq
  have bb : q.resolveBlockBarrier s a = .ok (.emitGroup x xs k) → ∀ y ∈ x :: xs, NoWriteE y.event := by
    intro hb
    obtain ⟨c, -, -, threads, k', -, -, -, -, he⟩ := Cursor.resolveBlockBarrier_spec hb
    simp only [Next.emitGroup.injEq] at he
    obtain ⟨rfl, rfl, -⟩ := he
    intro y hy
    simp only [List.mem_singleton] at hy
    subst hy
    exact noWrite_half c threads k'
  unfold Cursor.resolveCut at h
  split at h
  all_goals first
    | (simp [Statement.namesCut] at hn; done)
    | (simp [k23RQ] at hrq; done)
    | (simp [k23BQ] at hbq; done)
    | with_reducible exact (Cursor.resolveGuard_guardCut h).elim fun _ ⟨_, _, hg⟩ => guard hg
    | exact bb h
    | cases h

theorem cutAfter_noWrite {ctx : Worker} {p : Cursor} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {f : Expr.Frame} {x : Emission} {xs : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hT : p.terminal = none) (hN : NCB5 p.todo) (h : p.cutAfter ctx layout f = .ok (.emitGroup x xs k)) :
    ∀ y ∈ x :: xs, NoWriteE y.event := by
  unfold Cursor.cutAfter at h
  split at h
  · cases h
  · rename_i s ss _ hr
    refine resolveCut_noWrite ?_ h
    rw [Cursor.todo_split] at hN
    have h2 := (nc5_append.1 hN).2
    rw [hr] at h2
    exact (nc5_cons.1 h2).1
  · cases h
  · rename_i R hR _
    rw [hT] at hR
    cases hR

open private mapNext from VeriTile.TileLang.Scale.CursorLoop in
/-- CANDIDATE (round 90 C, copy of round 87). **`cutIn` at `NCB5` code writes no cell**, at a cursor with
no terminal (`cutIn_membersCol`'s induction). -/
theorem cutIn_noWrite {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f : Expr.Frame} {x : Emission} {xs : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hT : p.terminal = none) (hN : NCB5 p.todo) (h : Unroll.cutIn ctx layout p f = .ok (.emitGroup x xs k)) :
    ∀ y ∈ x :: xs, NoWriteE y.event := by
  induction hsz : sizeOf p.todo using Nat.strong_induction_on generalizing p f x xs k with
  | _ kk ih =>
  unfold Unroll.cutIn at h
  split at h
  · rename_i s ss _ hp
    split at h
    · rename_i i v Rb t S hu
      obtain ⟨rfl, hR, -⟩ := Unroll.unitHead_spec hu
      have hN' := hN
      rw [hp] at hN'
      obtain ⟨h1, -⟩ := nc5_cons.1 hN'
      rw [nc5_unit] at h1
      have hs : NCB5 (t :: S) := (nc5_append.1 h1).2
      split at h
      · cases h
      · split at h
        · rename_i g _
          obtain ⟨n0, h0, e⟩ := Walk.map_ok h
          cases n0 with
          | finish => cases e
          | emitGroup e0 es k0 =>
            cases e
            split at h0
            · exact ih _ (by show sizeOf (t :: S) < kk; rw [← hsz, hp]; exact cutIn_nested_lt) rfl hs h0 rfl
            · exact resolveCut_noWrite (q := Cursor.start g S p.signals) (nc5_cons.1 hs).1 h0
        · cases h
    · exact cutAfter_noWrite hT hN h
  · exact cutAfter_noWrite hT hN h

/-- CANDIDATE (round 90 C, copy of round 87). **One program step's group writes no cell**, at a cursor
with no terminal whose walk leaves `NCB5` code. -/
theorem genK23_next_noWrite (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {p : Cursor}
    (σ : DistState) (hT : p.terminal = none)
    (hw : ∀ fr, (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) = .ok fr → NCB5 fr.2)
    {x : Emission} {xs : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (h : (Unroll.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
      (genLib plan N E C T r bx tx)).next (.ok p) σ = .emitGroup x xs k) :
    ∀ y ∈ x :: xs, NoWriteE y.event := by
  change (((Unroll.walk _ _ p _).run (p.frame σ) >>= fun fr =>
      Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish) = _ at h
  cases hr : (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) with
  | error e => rw [hr] at h; cases h
  | ok fr =>
    rw [hr] at h
    change (Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish = _ at h
    cases hcut : Unroll.cutIn (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (Nested.resume p fr.2) fr.1 with
    | error e => rw [hcut] at h; cases h
    | ok n =>
      rw [hcut] at h
      cases h
      exact cutIn_noWrite (p := Nested.resume p fr.2) hT (hw fr hr) hcut

/-- Round 87. **No group of a CTA `bx ≥ 1` thread writes a cell** (named). -/
def K23RestNoWrite (l : Dist.Launch (Except String Cursor)) : Prop :=
  ∀ r bx tx h t k, 1 ≤ bx → PCReach l (genAgent r bx tx) (.waiting h t k) → ∀ x ∈ h :: t, NoWriteE x.event

/-- CANDIDATE (round 90 C, copy of round 87). **`K23RestNoWrite` holds for the generated launch**: at the start the walk
takes the `bx ≠ 0` arm and leaves `NCB5` code (`startB_rest5`); later cursors have `NCB5` code
(`genK23_reach_colc5`, `genK23_restStart5`); no reachable cursor has a terminal
(`genK23_reach_tn`). -/
theorem genK23_restNoWrite (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) : K23RestNoWrite (genK23Launch plan env σ₀ N E C A T) := by
  intro r' bx tx h t k h1 hw x hx
  obtain ⟨pc0, hs0⟩ := pcReach_started hw
  obtain ⟨r, bx', tx', hr, hbx, htx, he⟩ := genK23_start_some hs0
  obtain ⟨e1, e2, e3⟩ := genAgent_inj he
  subst e1 e2 e3
  cases hw with
  | @next pc σ _ hpc hc =>
    rw [genK23_program plan env σ₀ hr hbx htx] at hc
    cases pc with
    | error e =>
      change Next.cursor (Next.finish : Next (Except String Cursor)) = some _ at hc
      cases hc
    | ok p =>
      generalize hn : (Unroll.program (genArgs N E C T r' bx tx).worker (genArgs N E C T r' bx tx).signalRegion
        (genLib plan N E C T r' bx tx)).next (.ok p) σ = n at hc
      cases n with
      | finish => cases hc
      | emitGroup h' t' k' =>
        cases hc
        refine genK23_next_noWrite plan N E C T r' bx tx σ
          (genK23_reach_tn plan env σ₀ hN hr hbx htx hpc p rfl) (fun fr hwr => ?_) hn x hx
        rcases genK23_reach_colc5 plan env σ₀ (genK23_restStart5 plan env σ₀ hN) hr hbx htx h1 hpc with
          ⟨p', hp', hs⟩ | h5
        · cases hp'
          obtain ⟨fr0, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx hs
          have hfr := toExecFrame_eq hf
          subst hfr
          exact startB_rest5 _ _ N E C A T r' bx tx (by omega) rfl hwr
        · exact walk_colc5 _ p (h5 p rfl) _ _ _ hwr

/-- Round 90 C. **The CTA 0 part of the group obligation** (named): a member of a reachable
group of a CTA 0 thread that writes `k23W00` is the release `k23Rel00`. -/
def K23GrpBS0 (l : Dist.Launch (Except String Cursor)) : Prop :=
  ∀ r tx h t k, PCReach l (genAgent r 0 tx) (.waiting h t k) → ∀ x ∈ h :: t,
    k23W00 ∈ x.event.writeCells → (x.actor, x.event) = k23Rel00

/-- CANDIDATE (round 90 C). **`K23GrpBS` from its CTA 0 part**: no group of a CTA `bx ≥ 1` thread
writes a cell (`genK23_restNoWrite`). -/
theorem genK23_grpBS_of0 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (h0 : K23GrpBS0 (genK23Launch plan env σ₀ N E C A T)) :
    K23GrpBS (genK23Launch plan env σ₀ N E C A T) := by
  intro a h t k hw x hx hq
  obtain ⟨pc0, hs0⟩ := pcReach_started hw
  obtain ⟨r, bx, tx, hr, hbx, htx, rfl⟩ := genK23_start_some hs0
  rcases Nat.eq_zero_or_pos bx with rfl | h1
  · exact h0 r tx h t k hw x hx hq
  · exact absurd hq (genK23_restNoWrite plan env σ₀ hN r bx tx h t k h1 hw x hx k23W00)

/-- CANDIDATE (round 90 C). **`K23SigFrame` from `K23SegBS` and the CTA 0 group part `K23GrpBS0`.** -/
theorem genK23_sigFrame_of0 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σ : DistState}
    (hseg : K23SegBS (genK23Launch plan env σ₀ N E C A T))
    (h0 : K23GrpBS0 (genK23Launch plan env σ₀ N E C A T)) :
    K23SigFrame (genK23Launch plan env σ₀ N E C A T) σ :=
  genK23_sigFrame_of plan env σ₀ hN hseg (genK23_grpBS_of0 plan env σ₀ hN h0)

/-! ### The CTA 0 half at the trace level, under the int32 range

The CTA 0 half needs no obligation once the run starts in the int32 range `K23Range`. A CTA 0
member that writes `k23W00` is in the trace after its step. If the thread's entries are a prefix
of `k23Own3`, the only entry there that writes `k23W00` is `k23Rel00` (`k23Own3_w00`). Otherwise
the thread is past its `DD:70` return, and `genK23_order70F` puts `k23Rel00` before that return.
So `K23SigFrame` needs only the segment obligation `K23SegBS` (`genK23_sigFrame_ofR`). -/

/-- Round 90 C. `k23Rel00` is a `k23Mid` entry of thread `(0, 0)` at every `N > 0`. -/
theorem k23Rel00_midN {N : Nat} (E : Nat) (h0 : 0 < N) : k23Rel00 ∈ k23Mid N E 0 0 := by
  rw [k23Mid, if_pos h0]
  exact List.mem_cons_of_mem _ (List.mem_append_right _ (List.mem_singleton_self _))

/-- CANDIDATE (round 90 C). **The only entry of `k23Own3` that writes `k23W00` is `k23Rel00`.** -/
theorem k23Own3_w00 (N E r tx : Nat) :
    ∀ y ∈ k23Own3 N E r tx, k23W00 ∈ y.2.writeCells → y = k23Rel00 := by
  have hh : ∀ (rel : Bool) (k : Nat), k23W00 ∉ (BlocksCut.half rel 0 (128 * N) k).writeCells := by
    intro rel k h
    unfold BlocksCut.half at h
    split at h <;> simp [Event.writeCells, BlocksCut.counter] at h
  intro y hy hw
  by_cases hlt : tx < N <;>
    simp only [k23Own3, k23Own, k23Mid, k23Sync3, hlt, if_true, if_false, List.mem_append, List.mem_cons,
      List.mem_map, List.not_mem_nil, or_false, or_assoc, List.nil_append, List.append_nil] at hy
  all_goals
    rcases hy with h | h | h | h | h | h | h | h | h | h | h
  all_goals first
    | (subst h; simp [BlocksCut.half, Event.writeCells, BlocksCut.counter] at hw; done)
    | (subst h; simp [SyncCut.half, Event.writeCells, SyncCut.phaseObject] at hw; done)
    | (obtain ⟨v, -, h⟩ := h; subst h; simp [st68Tr, Event.writeCells, k23W00_eq] at hw)
    | (subst h; simp [ld72Ev, Event.writeCells] at hw; done)
    | (subst h; simp [Event.writeCells, k23W00_eq] at hw; done)
    | (subst h; simp only [BlocksCut.wordRelease, Event.writeCells, Set.mem_setOf_eq, Counter.word.injEq,
         k23W00_eq, BlocksCut.wordOn, view] at hw; simp at hw; obtain ⟨h1, h2⟩ := hw; subst h1; subst h2; rfl)
    | (simp [SyncCut.half, Event.writeCells, SyncCut.phaseObject] at hw)

/-- CANDIDATE (round 90 C). **One step keeps `k23W00` unless it adds `k23Rel00`**, from the int32
range, under the segment obligation only. -/
theorem genK23_step_bsR (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hR : K23Range N E A B σ) (hseg : K23SegBS (genK23Launch plan env σ₀ N E C A T))
    {xs : Schedule} {s t : Config (Except String Cursor)} {c : Choice}
    (r0 : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s)
    (st : step (genK23Launch plan env σ₀ N E C A T) s c t) (hn : k23Rel00 ∉ t.trace) :
    t.mem.cell k23W00 = s.mem.cell k23W00 := by
  have hRR := run_reach r0
  have r1 := k23Run_snoc r0 st
  have h0 : 0 < N := hS.1
  cases st with
  | segment atPC code owner access success =>
    subst code
    exact (genK23_footReach_all plan env σ₀ N E C A T _ _ (hRR.1 _ _ atPC)).frame _ _ success k23W00
      (fun hw => hseg _ _ (hRR.1 _ _ atPC) _ hw)
  | @fire a h t' k final values atPC _ events =>
    refine events.cell_frame (fun x hx hw => hn ?_)
    have hpc := hRR.1 _ _ atPC
    have hact := genK23_ownActor_all plan env σ₀ N E C A T a h t' k hpc x hx
    obtain ⟨pc0, hs0⟩ := pcReach_started hpc
    obtain ⟨r, bx, tx, hr, hbx, htx, rfl⟩ := genK23_start_some hs0
    rcases Nat.eq_zero_or_pos bx with rfl | hb1
    swap
    · exact absurd hw (genK23_restNoWrite plan env σ₀ hN r bx tx h t' k hb1 hpc x hx k23W00)
    have h2 := FireGroup.k23Trace events
    have hin : (x.actor, x.event) ∈ final.trace := by
      rw [h2]; exact List.mem_append_right _ (List.mem_map.2 ⟨x, hx, rfl⟩)
    have hown : (x.actor, x.event) ∈ ownOf (genAgent r 0 tx) final.trace :=
      List.mem_filter.2 ⟨hin, by simp [hact]⟩
    rcases genK23_cta0_link3H plan env σ₀ hS hr htx hNE
        (fun _ _ hc _ _ y _ _ => genK23_segPre12_run plan env σ₀
          (by have := hS.2.1; unfold int32Limit; omega) (fun _ _ hr'' _ => k23NTIn_of_range hR hr'') hr htx hc y)
        r1 with hp | hp
    · have e := k23Own3_w00 N E r tx _ (hp.subset hown) hw
      rw [← e]; exact hin
    · have hret : (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) ∈ final.trace :=
        (List.mem_filter.1 (hp.subset (by simp [k23Own3, k23Own]))).1
      obtain ⟨pre, post, he⟩ := List.append_of_mem hret
      have hm := genK23_order70F plan env σ₀ hN hS hP hNE hro hR r1 hr he 0 0 h0 (by norm_num) _
        (k23Rel00_midN E h0)
      have hf : k23Rel00 ∈ final.trace := by rw [he]; exact List.mem_append_left _ hm
      exact hf
  | deliver outstanding =>
    rw [genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) r0] at outstanding
    simp at outstanding

/-- CANDIDATE (round 90 C). **`K23SigFrame` from the segment obligation alone**, from every memory
in the int32 range `K23Range`. -/
theorem genK23_sigFrame_ofR (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hR : K23Range N E A B σ) (hseg : K23SegBS (genK23Launch plan env σ₀ N E C A T)) :
    K23SigFrame (genK23Launch plan env σ₀ N E C A T) σ := by
  intro sched c run hn
  have H : ∀ {s ys f}, Run (genK23Launch plan env σ₀ N E C A T) s ys f → ∀ xs,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s →
      k23Rel00 ∉ f.trace → s.mem.cell k23W00 = σ.cell k23W00 → f.mem.cell k23W00 = σ.cell k23W00 := by
    intro s ys f run
    induction run with
    | nil => exact fun _ _ _ h => h
    | @cons s t u ch cs st rest ih =>
      intro xs r0 hf h0
      obtain ⟨ext, he⟩ := k23_run_trace rest
      have ht : k23Rel00 ∉ t.trace := fun h => hf (by rw [he]; exact List.mem_append_left _ h)
      exact ih (xs ++ [ch]) (k23Run_snoc r0 st) hf
        ((genK23_step_bsR plan env σ₀ hN hS hP hNE hro hR hseg r0 st ht).trans h0)
  exact H run [] (.nil _) hn rfl

/-- CANDIDATE (round 90 C). **`K23SigFrame` at `N = 2` from `sigNat (itrBool oneMem)`**, under the
segment obligation `K23SegBS` alone. -/
theorem genK23_N2_sigOne_frame (e : Dist.Launch Unit) (σ₀ : DistState)
    (hseg : K23SegBS (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)) :
    K23SigFrame (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) (sigNat (itrBool oneMem)) :=
  genK23_sigFrame_ofR k23N2Plan (k23N2Env e) σ₀ k23N2_hN k23N2_sizes (k23Plan_sat 2 1 1) (by norm_num)
    (k23N2_roster_sat e σ₀) k23N2_sigOneRange hseg

/-- CANDIDATE (round 90 C). **Round 89 C's refutation at `itrBool oneMem` under `K23SegBS` alone.** -/
theorem genK23_N2_itrOne_tr_falseS (e : Dist.Launch Unit) (σ₀ : DistState)
    (hseg : K23SegBS (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1))
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
      ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial (itrBool oneMem)) sched f)
    {r tx : Nat} (hr : r < 2) {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * 2) 3) :: post) : False :=
  genK23_N2_itrOne_tr_false e σ₀
    (genK23_sigFrame_ofR k23N2Plan (k23N2Env e) σ₀ k23N2_hN k23N2_sizes (k23Plan_sat 2 1 1) (by norm_num)
      (k23N2_roster_sat e σ₀) k23N2_itrOneRange hseg) run hr tr

/-! ### The `DD:70` release is enabled on a counting-view word -/

/-- Round 90 C. No trace entry of a run initiates a transfer (`genK23_grpNT`, `genK23_noDelivered`). -/
theorem genK23_noInit_trace (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σ : DistState} {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    ∀ y ∈ f.trace, ∀ t, y.2 ≠ .initiate t := by
  intro y hy t
  have hy' : y ∈ f.history.filterMap Occurrence.event? := hy
  obtain ⟨o, ho, hoy⟩ := List.mem_filterMap.1 hy'
  cases o with
  | segment => simp [Occurrence.event?] at hoy
  | delivered a tr i => exact absurd rfl (genK23_noDelivered plan env σ₀ hN run _ ho a tr i)
  | issued a x =>
    simp only [Occurrence.event?, Option.some.injEq] at hoy
    subst hoy
    obtain ⟨h, t', k, hw, hx⟩ := (run_reach run).2 _ ho
    exact (genK23_grpNT plan env σ₀ hN _ _ _ _ hw x hx).2 t

/-- Round 90 C. With no initiation in the trace, no cell is in flight. -/
theorem k23_not_inFlight {tr : Trace} (h : ∀ y ∈ tr, ∀ t, y.2 ≠ .initiate t) (p : Addr) :
    ¬ InFlight tr p := by
  rintro ⟨t, ht, -⟩
  have h0 : tr.countP (fun x => x.2 = .initiate t) = 0 :=
    List.countP_eq_zero.2 (fun y hy => by simpa using h y hy t)
  simp [Transfer.pending, h0] at ht

open private bumpMem from VeriTile.Dist.Exec in
/-- Round 90 C. An adding bump on a word fires only on a `nat` cell, and leaves `old + n` there. -/
theorem k23_fire_word_cell {P : Type} {l : Launch P} {s : Machine} {a : Agent} {p : Addr} {n : Nat}
    {m : Dist.Mode} {mem : DistState} {pend : List Outstanding} {v : Option VeriTile.Triton.MemCell}
    (hf : Fire l s ⟨a, .bump ⟨.word p, .add, n, m⟩, .noValue⟩ mem pend v) :
    ∃ old, s.count? l.initialCount (.word p) = some old ∧ mem.cell p = .of .nat (old + n) := by
  cases hf with
  | bump _ _ old read =>
    refine ⟨old, read rfl, ?_⟩
    unfold_private VeriTile.Dist.Exec VeriTile.Dist.bumpMem
    exact l.cells.read_same _ _ _

/-- CANDIDATE (round 90 C). **The `DD:70` release of thread `(0, 0, 0)` is enabled** at `N = 2`,
from every memory satisfying `K23WordInit`, under `K23SigFrame`: at every configuration of a run
where the thread waits on its release (a singleton group, #2804 F21) and the release is not yet in
the trace, the release step fires, puts `k23Rel00` into the trace and leaves the word `nat (n + 1)`,
where `nat n` is its initial content and `n < 2^32 - 2`. On `itrBool oneMem` and `itrBool zeroMem`
the same step never fires (round 89 C, `k23_step_word_read`). -/
theorem genK23_N2_release_step (e : Dist.Launch Unit) (σ₀ : DistState) {σ : DistState}
    (hI : K23WordInit 2 σ) (hF : K23SigFrame (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) σ)
    {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
      ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial σ) sched c)
    (hn : k23Rel00 ∉ c.trace)
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hpc : c.pc (genAgent 0 0 0) = some (.waiting ⟨k23Rel00.1, k23Rel00.2, .noValue⟩ [] k)) :
    ∃ n c', n < 2 ^ 32 - 2 ∧ c.mem.cell k23W00 = .of .nat n ∧
      step (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) c (.agent (genAgent 0 0 0)) c' ∧
      k23Rel00 ∈ c'.trace ∧ c'.mem.cell k23W00 = .of .nat (n + 1) := by
  have hN : (2 : Nat) < int32Limit := by unfold int32Limit; omega
  obtain ⟨n, hn0, hb⟩ := k23WordInit_w00 (by norm_num) hI
  have hw : c.mem.cell k23W00 = .of .nat n := (hF sched c run hn).trans hn0
  have hread : c.toMachine.count? (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initialCount
      (.word k23W00) = some n := by
    simp [Machine.count?, hw]
  have hpend := genK23_pending_nil k23N2Plan (k23N2Env e) σ₀ (genK23_grpNT k23N2Plan (k23N2Env e) σ₀ hN) run
  have hfl := k23_not_inFlight (genK23_noInit_trace k23N2Plan (k23N2Env e) σ₀ hN run)
  have hacc : ∀ kind p mode, (kind, p, mode) ∈ k23Rel00.2.accesses → p = k23W00 := by
    intro kind p mode hm
    rw [k23Rel00_event] at hm
    simp only [Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hm
    exact hm.2.1
  have hf := Fire.bump (l := genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) (s := c.toMachine)
    (genAgent 0 0 0) ⟨.word k23W00, .add, 1, .atomic .sys .release⟩ n (fun _ => hread)
  obtain ⟨old, hold, hcell⟩ := k23_fire_word_cell hf
  rw [hread] at hold
  cases hold
  have g : FireGroup (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) (genAgent 0 0 0) c.toMachine
      [⟨k23Rel00.1, k23Rel00.2, .noValue⟩] _ _ :=
    .cons (fun kind p mode hm => by
        rw [hacc kind p mode hm, k23W00_eq]
        simp [AccessibleAt, Accessible, k23Rel00, genAgent, Agent.rankOf])
      (fun kind p mode hm => by rw [hacc kind p mode hm]; exact hfl _)
      (by
        rintro (⟨old, hold, -⟩ | ⟨-, old, hold, -⟩) <;> simp [hpend] at hold)
      hf (.nil _)
  refine ⟨n, _, hb, hw, .fire hpc (fun x hx => ?_) g, ?_, hcell⟩
  · simp only [List.mem_singleton] at hx
    subst hx
    simp [k23Rel00, genAgent, Agent.within]
  · have h2 := FireGroup.k23Trace g
    have h3 : k23Rel00 ∈ c.trace ++ [(k23Rel00.1, k23Rel00.2)] := List.mem_append_right _ (List.mem_singleton_self _)
    rw [List.map_singleton] at h2
    rw [← h2] at h3
    exact h3

/-- CANDIDATE (round 90 C). **The release step at `sigNat (itrBool oneMem)`**, under the segment
obligation `K23SegBS` alone (`genK23_N2_sigOne_frame`): the word goes from `nat 0` to `nat 1`. -/
theorem genK23_N2_sigOne_release_step (e : Dist.Launch Unit) (σ₀ : DistState)
    (hseg : K23SegBS (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1))
    {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
      ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial (sigNat (itrBool oneMem))) sched c)
    (hn : k23Rel00 ∉ c.trace)
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hpc : c.pc (genAgent 0 0 0) = some (.waiting ⟨k23Rel00.1, k23Rel00.2, .noValue⟩ [] k)) :
    ∃ c', step (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) c (.agent (genAgent 0 0 0)) c' ∧
      k23Rel00 ∈ c'.trace ∧ c'.mem.cell k23W00 = .of .nat 1 := by
  have hF := genK23_N2_sigOne_frame e σ₀ hseg
  obtain ⟨n, c', -, hw, st, hin, hc⟩ :=
    genK23_N2_release_step e σ₀ k23N2_sigOne_wordInit hF run hn hpc
  have h0 := congrArg (fun x => VeriTile.Triton.MemCell.readAs x .nat) (hw.symm.trans (hF sched c run hn))
  obtain rfl : n = 0 := by simpa [sigNat, k23W00_eq] using h0
  exact ⟨c', st, hin, hc⟩

/-- Round 90 C. The `DD:72` load continuation's value rule (`MemCut.loadValue`, DL-155 F1c) on the
word before (`nat 0`) and after (`nat 1`) the release, and its bound at `2^32`. -/
theorem k23_loadValue_word :
    MemCut.loadValue (.of .nat 0) = .ok (MemCut.literal 0) ∧
      MemCut.loadValue (.of .nat 1) = .ok (MemCut.literal 1) ∧
      (MemCut.loadValue (.of .nat (2 ^ 32))).toOption = none := by
  exact ⟨rfl, rfl, rfl⟩

#axiomsClean sigNat_wordInit
#axiomsClean k23N2_sigOne_wordInit
#axiomsClean k23N2_sigZero_wordInit
#axiomsClean itrBool_oneMem_not_wordInit
#axiomsClean itrBool_zeroMem_not_wordInit
#axiomsClean k23WordInit_w00
#axiomsClean FireGroup.k23Trace
#axiomsClean k23_run_trace
#axiomsClean genK23_step_bs
#axiomsClean genK23_sigFrame_of
#axiomsClean genK23_N2_itrOne_tr_false_of
#axiomsClean noWrite_half
#axiomsClean resolveCut_noWrite
#axiomsClean cutIn_noWrite
#axiomsClean genK23_restNoWrite
#axiomsClean genK23_grpBS_of0
#axiomsClean genK23_sigFrame_of0
#axiomsClean k23Own3_w00
#axiomsClean genK23_step_bsR
#axiomsClean genK23_sigFrame_ofR
#axiomsClean genK23_N2_sigOne_frame
#axiomsClean genK23_N2_itrOne_tr_falseS
#axiomsClean genK23_noInit_trace
#axiomsClean k23_not_inFlight
#axiomsClean k23_fire_word_cell
#axiomsClean genK23_N2_release_step
#axiomsClean genK23_N2_sigOne_release_step
#axiomsClean k23_loadValue_word
#print axioms genK23_sigFrame_of
#print axioms genK23_N2_release_step

end VeriTile.Bench.DeepEP.GeneratedK23
