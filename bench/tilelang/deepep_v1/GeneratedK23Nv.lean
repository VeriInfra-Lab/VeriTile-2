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

end VeriTile.Bench.DeepEP.GeneratedK23
