import bench.tilelang.deepep_v1.GeneratedK27Start
import VeriTile.Dist.Judgment
import VeriTile.TileLang.Scale.MemCutMeta
import VeriTile.Dist.Roster
import bench.tilelang.deepep_v1.GeneratedK27Wrap

/-! # #2597 K27: CTA 0 past the `DC:36` arrival, and the initial `Fault` of the scan arm

UNSIGNED, CANDIDATE, NO CLAIM. No ledger row, signed statement or frozen definition changes.

- `genK27_scan_segment_none`, **`genK27_initial_fault`**: the start segment of a scan thread
  (CTA `b > 0`) never runs, so for every `N ≥ 1` and `C ≥ 1` the initial configuration of
  `genK27Launch` is a `Fault` (scan thread `(0, 1, 0)` is ready and has no step). This is a model
  gap, not a kernel finding: it holds only because the front end does not yet admit the scan arm
  (`DC:47`, fixed by #2928, and `DC:45`).
- **`genK27_cta0_dc36`**: from its start cursor, every CTA-0 thread issues the `DC:36`
  arrival (a plain `add 1` on the rendezvous counter of key `0`), then, from the arrival's
  continuation, the plain return at `T N * N` arrivals, and reaches a cursor at `DC:37` (the
  two clears, `DC:39`, patched 40–43) with the rendezvous bindings at phase `2`.
- **`genK27_cta0_dc39`**: from that cursor, once the two clears have run (the DL-130 fill
  premise `p2.after … = .ok f`, as in K24), the thread issues the DL-140 word release into
  `barrier_signal[r]` of rank `tx` as its own group if `tx < N`, then the system-scope release
  arrival, then the plain return at `2 (T N * N)` arrivals, and reaches the patched-40 cursor
  (`barrier_acq`, `if tx < num_ranks: T.ld(…)`, `T.sync_threads()`).
- `genK27_cta0_to_p40` chains both on `genK27Launch` itself.

The generic lemmas `rendezvous_round_names`, `nested_next_eq_lib`, `after_lib_of_code_nil`,
`invokeFx_names` and `wordsPre` are copies of the K24 lane's (`GeneratedK24Patched`,
`GeneratedK24Launch`), which has not landed.

- Round 5: the patched 40–43 tail ported from K24 (`genK27_cta0_tail_ld`, `genK27_cta0_tail_skip`,
  `genK27_cta0_wb_sync`, `genK27_cta0_ld_finish`, `sync_rest` on the `T N`-thread barrier of CTA
  `0`), `genK27_cta0_dc39_tail` and **`genK27_cta0_finish`**: every CTA-0 thread runs from its start
  to its finish on `genK27Launch`, once its two clears have run.

- Round 6: K24's round-10/11 run invariant ported onto CTA 0. `StageE` (the stages of a CTA-0
  thread with their depth, from `genK27_cta0_finish`'s chain via `genK27_cta0_k1`; at `DC:37` the
  clears either fail and the thread finishes, or `Dc39Tail` follows), `stageE_next`,
  `stageE_fire`, `EInv` (nothing pending, only generated threads hold a cursor, every scan thread
  keeps its start cursor), `OInv` (each CTA-0 thread's trace entries are its own trace up to its
  depth; every entry is a CTA-0 thread's), `oinv_step`, `genK27_run_oinv` and **`genK27_rosters`**:
  the `rosters` field for every fill plan, under the candidate premises `K27Roster` and
  `K27CounterInit`. For the scan threads this rests on their taking no step (the front-end model
  gap of `genK27_initial_fault`), so it says nothing about the scan arm.

- Round 8 (#2946 loop walk, #2956 generated start): `prog` is now the loop-walk program
  `Unroll.program`, and every CTA-0 theorem starts from `frameW`/`genBodyW` (exchange cells bound,
  counter start `#warp_occurrence[0] = 0`). `genK27_cta0_walk` is re-proved on `Unroll.walk`; past
  the start, `prog_next_nested` and `unroll_next_eq_lib` carry each step to the nested-site
  program through `Unroll.program_eq_nested` (the clear arm has no loop). The launch theorems
  (`genK27_cta0_to_p40`, `genK27_cta0_finish`) take the named premise `K27Check` of
  `genK27_start`. **Withdrawn from the build, not refuted:** `genK27_scan_segment_none`,
  `genK27_initial_fault`, `EInv`, `OInv`, `oinv_initial`, `oinv_step`, `genK27_run_oinv` and
  `genK27_rosters`. They rest on scan threads never stepping, which the loop walk no longer gives;
  neither a proof nor a Lean counterexample exists this round. Their text is kept in comments.

- Round 9 (a), at the concrete launch `N = 1`, `C = 1`, `M = 0` from `σ1` (kernel decisions,
  `decide +kernel`): `genK27_scan_segment_runs`, the start segment of scan thread `(0, 1, 0)`
  runs, which refutes there the restatement of `genK27_scan_segment_none` on the generated start;
  `genK27_initial_fault_110`, the initial configuration is still a `Fault`, with witness thread
  `(0, 1, 32)` (`DC:45`, a front-end model gap). Round 9 (b): `RInv`, `rinv_step`,
  `genK27_run_rinv` (a run invariant on CTA-0 threads only) and **`genK27_rosters_quiet`**, under
  the new named candidate premise `K27ScanQuiet` (no thread outside CTA 0 writes or waits on a
  barrier counter), which stands for the scan-arm stage invariant (not built).

Not proved here: the clears' run itself for a general fill plan (the DL-130 fill premise; a
failing clear finishes the thread), the scan-arm stage invariant (`K27ScanQuiet`), and any scan
step at `M > 0`. -/

namespace VeriTile.Bench.DeepEP.GeneratedK27Clear
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.GeneratedK27 VeriTile.Bench.DeepEP.GeneratedK27Start
open private walk_flat_lib walk_nested_lib resume_cut from VeriTile.TileLang.Scale.CursorNested

/-! ## The initial `Fault` of the scan arm -/

/- WITHDRAWN FROM THE BUILD (round 8), NOT REFUTED. These two theorems rest on the start walk of a
scan thread failing (`GeneratedK27Start.genK27_scan_start_fails`, on the pre-#2956 Nested cursor).
Since #2946/#2956 the launch runs `Unroll.program` from `WarpShuffle.generatedStart`, and `DC:52`
has an evaluated header, so the loop walk takes it iteration by iteration. Whether a scan thread's
start segment now runs (and so whether the initial configuration is still a `Fault`) was not
decided in round 8. Round 9 (a): at the `N = 1`, `C = 1`, `M = 0` launch the start segment of
scan thread `(0, 1, 0)` on the generated start runs (`genK27_scan_segment_runs`, below), so the
restatement of `genK27_scan_segment_none` on the generated start is refuted there. The literal
text (on the pre-P12 cursor `frame0`/`genBodyL`, where the launch no longer starts) is not decided.
`genK27_initial_fault` loses its witness; whether another thread faults (for `N ≤ 3` the threads
with `tx / 32 ≥ N` reach `DC:45`, `T.thread_return`) is not decided. The text is kept verbatim.

/-- UNSIGNED, CANDIDATE. **The start segment of a scan thread never runs**: its walk fails
(`genK27_scan_start_fails`), so the segment's `run` is `none` in every state. -/
theorem genK27_scan_segment_none (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N C M r b tx : Nat} (hr : r < N) (hb0 : 0 < b) (hb : b ≤ C) (htx : tx < threadsOf N)
    (hcount : threadsOf N * N < 2 ^ 31) (hN : 32 * N < 2 ^ 31) (hC : C < 2 ^ 31)
    (hM : M < 2 ^ 31) (σ : DistState) :
    (((genK27Launch plan env σ₀ N C M).program (genAgent r b tx)).segment
      (.ok (Cursor.start (frame0 N C M r b σ₀) (genBodyL N C M tx) []))).run σ = none := by
  rw [genK27_program plan env σ₀ hr hb htx]
  have ht : tx < 2 ^ 31 := by unfold threadsOf at htx; omega
  obtain ⟨e, he⟩ := genK27_scan_start_fails (genArgs N C M r b tx).worker
    (genArgs N C M r b tx).signalRegion (genLib plan N C M r b tx) hb0 hcount hN hC hM ht σ σ₀
  change ((Prod.fst <$> (Nested.walk (genArgs N C M r b tx).worker
      (genArgs N C M r b tx).signalRegion
      (Cursor.start (frame0 N C M r b σ₀) (genBodyL N C M tx) []) (genLib plan N C M r b tx)).run
      ((Cursor.start (frame0 N C M r b σ₀) (genBodyL N C M tx) []).frame σ)).toOption.map
        (·.memory)) = none
  rw [he]; rfl

/-- UNSIGNED, CANDIDATE. **The initial configuration is a `Fault`** for every `N ≥ 1` and
`C ≥ 1`, in every start state: scan thread `0` of CTA `1` on rank `0` is ready at its start
cursor and has no step. So no `¬ Fault`, `Safe` or `ImplementsAll` claim holds on this launch
until the front end admits the scan arm.

**This is a model gap, not a kernel finding.** The theorem holds only because the current front end
does not yet admit the scan arm: `DC:47` (`T.ceildiv`, fixed by #2928) and `DC:45`
(`T.thread_return` inside a branch), and behind them the `DC:52` loop. It says nothing about the
DeepEP kernel itself. -/
theorem genK27_initial_fault (plan : Ops.FillPlan) (env : Dist.Launch Unit) {σ₀ : DistState}
    {N C M : Nat} (hN1 : 0 < N) (hC1 : 0 < C) (hN : 32 * N < int32Limit) (hC : C + 1 < int32Limit)
    (hσ : σ₀.numRanks = N) (hcount : threadsOf N * N < 2 ^ 31) (hM : M < 2 ^ 31) (σ : DistState) :
    Fault (genK27Launch plan env σ₀ N C M) ((genK27Launch plan env σ₀ N C M).initial σ) := by
  have htx : 0 < threadsOf N := by unfold threadsOf; omega
  have hs := genK27_start plan env (σ₀ := σ₀) (M := M) hN1 hN hC hC1 htx hσ
  unfold int32Limit at hN hC
  have hseg := genK27_scan_segment_none plan env σ₀ (M := M) hN1 Nat.one_pos hC1 htx hcount hN
    (by omega) hM
  left
  refine ⟨genAgent 0 1 0, .ready (.ok (Cursor.start (frame0 N C M 0 1 σ₀) (genBodyL N C M 0) [])),
    by simp [Launch.initial, hs], ?_, trivial⟩
  rintro ⟨next, st⟩
  cases st with
  | segment atPC code owner access success =>
    simp only [Launch.initial, hs, Option.map_some, Option.some.injEq,
      VeriTile.Dist.Cursor.ready.injEq] at atPC
    subst atPC
    subst code
    rw [hseg] at success
    cases success
  | fire atPC => simp [Launch.initial, hs] at atPC
-/

/-! ## Generic lemmas (copies of the K24 lane's) -/

/-- UNSIGNED. `Nested.next_eq` for every library: where the local prefix hides no site, the next
event of the nested program is the one of `Cursor.program`. -/
theorem nested_next_eq_lib (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library) {p : Cursor}
    (h : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false) (σ : DistState) :
    (Nested.program ctx layout lib).next (.ok p) σ = (Cursor.program ctx layout lib).next (.ok p) σ := by
  have hw : (Nested.walk ctx layout p lib).run (p.frame σ) = (·, p.rest) <$>
      (do let f ← p.after ctx σ lib; let _ ← p.cutAfter ctx layout f; pure f) := by
    rw [walk_flat_lib lib h]; rfl
  show ((Nested.walk ctx layout p lib).run (p.frame σ) >>= fun fr =>
      (Nested.resume p fr.2).cutAfter ctx layout fr.1).toOption.getD .finish =
    (p.after ctx σ lib >>= p.cutAfter ctx layout).toOption.getD .finish
  rw [hw]
  cases hf : p.after ctx σ lib with
  | error => rfl
  | ok f =>
    show ((·, p.rest) <$> (p.cutAfter ctx layout f >>= fun _ => pure f) >>= fun fr =>
        (Nested.resume p fr.2).cutAfter ctx layout fr.1).toOption.getD .finish =
      (p.cutAfter ctx layout f).toOption.getD .finish
    cases hc : p.cutAfter ctx layout f with
    | error => rfl
    | ok e =>
      show ((Nested.resume p p.rest).cutAfter ctx layout f).toOption.getD .finish = _
      rw [resume_cut, hc]

/-- UNSIGNED (round 8). `nested_next_eq_lib` on the loop-walk program `Unroll.program`
(#2804 P5b), through the bridge `Unroll.program_eq_nested`. -/
theorem unroll_next_eq_lib (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library) {p : Cursor}
    (h : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false) (σ : DistState) :
    (Unroll.program ctx layout lib).next (.ok p) σ = (Cursor.program ctx layout lib).next (.ok p) σ := by
  rw [(Unroll.program_eq_nested ctx layout lib (.inr h)).2 σ]
  exact nested_next_eq_lib ctx layout lib h σ

/-! ## `rendezvous_round` with the return cursor's names -/

private theorem after_empty' {ctx : Worker} {p : Cursor} (hc : p.code = []) (hp : p.pending = none)
    (σ : DistState) : p.after ctx σ = .ok (p.frame σ) := by
  have hl : p.localPrefix = .ok [] := by simp [Cursor.localPrefix, hc, Macro.anyNestedList]
  simp [Cursor.after, Cursor.effect, hl, hp, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx, bind,
    Except.bind]

/-- UNSIGNED. The words bindings `j, …, 1` of a round's first `j` word releases (#2804 F21),
newest first. -/
def wordsPre (n : Name) : Nat → List (Name × Expr.Scalar)
  | 0 => []
  | j + 1 => (BlocksCut.wordsName n, .integer ((j + 1 : Nat) : Int)) :: wordsPre n j

/-- UNSIGNED. A words binding hides no other name. -/
theorem lookup_wordsPre {n x : Name} (hx : (x == BlocksCut.wordsName n) = Bool.false) (j : Nat)
    (l : List (Name × Expr.Scalar)) : (wordsPre n j ++ l).lookup x = l.lookup x := by
  induction j with
  | zero => rfl
  | succ j ih => simp only [wordsPre, List.cons_append, List.lookup, hx, ih]

/-- UNSIGNED (restated for #2804 F21). `Cursor.rendezvous_round`, with the bindings of the
return cursor: the round pushes the words binding `j + 1` of each word release `j`, then the
arrival's phase `2 m + 1` and words `0`, then the return's phase `2 m + 2` and words `0`, onto
the frame's names, and changes no other. -/
theorem rendezvous_round_names {ctx : Worker} {p : Cursor}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {f : Expr.Frame} {ss : List Statement}
    {release : Bool} {n : Name} {view : Expr.Region} {extent stride key count m : Nat}
    {ds : List Nat} (hterm : p.terminal = none)
    (hrest : p.rest = Cursor.rendezvousCall release n :: ss)
    (hv : f.names.lookup n = some (.region view)) (hax : view.axes = [⟨extent, stride⟩])
    (hty : view.dtype = .int) (h64 : view.int64 = Bool.false)
    (hsp : view.base.space = .global ctx.agent.rankOf) (hr : ctx.agent.rankOf < extent)
    (hkey : BlocksCut.natOf f.names (BlocksCut.keyName n) "key" = .ok key)
    (hc : BlocksCut.countOf f.names n = .ok count) (hk : BlocksCut.phaseOf f.names n = .ok (2 * m))
    (hw : BlocksCut.wordsOf f.names n = 0) (hp : BlocksCut.peers ctx.agent extent = .ok ds) :
    Cursor.Chain ctx layout (if release then
        (BlocksCut.Site.mk view extent stride key count (2 * m) ds).releases ctx.agent else [])
      (p.cutAfter ctx layout f) fun res => ∃ k1, res = .ok (.emitGroup
        ⟨ctx.agent, .bump ⟨BlocksCut.counter key, .add, 1, BlocksCut.arrivalMode release⟩, .noValue⟩
        [] k1) ∧
      ∀ vs, ∃ p1, k1 vs = .ok p1 ∧ p1.code = [] ∧ (∀ σ, p1.after ctx σ = .ok (p1.frame σ)) ∧
        ∀ σ, ∃ k2, p1.cutAfter ctx layout (p1.frame σ) = .ok (.emitGroup
            ⟨ctx.agent, .wait (BlocksCut.counter key) .ge ((m + 1) * count) .plain, .noValue⟩ [] k2) ∧
          ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.todo = ss ∧ p2.signals = p.signals ∧
            p2.pending = none ∧ p2.terminal = none ∧
            p2.names = (BlocksCut.wordsName n, .integer ((0 : Nat) : Int)) ::
              (BlocksCut.phaseName n, .integer ((2 * m + 2 : Nat) : Int)) ::
              (BlocksCut.wordsName n, .integer ((0 : Nat) : Int)) ::
              (BlocksCut.phaseName n, .integer ((2 * m + 1 : Nat) : Int)) ::
              (wordsPre n (if release then ds.length else 0) ++ f.names) := by
  let s := Cursor.rendezvousCall release n
  let L := if release then
    (BlocksCut.Site.mk view extent stride key count (2 * m) ds).releases ctx.agent else []
  have hLl : L.length = if release then ds.length else 0 := by
    cases release <;> simp [L, BlocksCut.Site.releases]
  have hc0 := BlocksCut.countOf_pos hc
  have h2m : (2 * m) % 2 = 0 := by omega
  have hnext : ∀ j, (BlocksCut.Site.mk view extent stride key count (2 * m) ds).nextRelease
      ctx.agent release j = L[j]? := by
    intro j
    cases release
    · simp [BlocksCut.Site.nextRelease, L]
    · simp [BlocksCut.Site.nextRelease, h2m, L]
  have hmid : ∀ d j (g : Expr.Frame), L.length - j = d → j ≤ L.length →
      g.names = wordsPre n j ++ f.names →
      g.names.lookup n = some (.region view) →
      BlocksCut.natOf g.names (BlocksCut.keyName n) "key" = .ok key →
      BlocksCut.countOf g.names n = .ok count → BlocksCut.phaseOf g.names n = .ok (2 * m) →
      BlocksCut.wordsOf g.names n = j →
      Cursor.Chain ctx layout (L.drop j)
        ((Cursor.start g ss p.signals).resolveRendezvous s ctx.agent release n)
        fun res => ∃ k1, res = .ok (.emitGroup ⟨ctx.agent, .bump ⟨BlocksCut.counter key, .add, 1,
            BlocksCut.arrivalMode release⟩, .noValue⟩ [] k1) ∧
          ∀ vs, ∃ p1, k1 vs = .ok p1 ∧ p1.code = [] ∧ (∀ σ, p1.after ctx σ = .ok (p1.frame σ)) ∧
            ∀ σ, ∃ k2, p1.cutAfter ctx layout (p1.frame σ) = .ok (.emitGroup
                ⟨ctx.agent, .wait (BlocksCut.counter key) .ge ((m + 1) * count) .plain, .noValue⟩
                [] k2) ∧
              ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.todo = ss ∧ p2.signals = p.signals ∧
                p2.pending = none ∧ p2.terminal = none ∧
                p2.names = (BlocksCut.wordsName n, .integer ((0 : Nat) : Int)) ::
                  (BlocksCut.phaseName n, .integer ((2 * m + 2 : Nat) : Int)) ::
                  (BlocksCut.wordsName n, .integer ((0 : Nat) : Int)) ::
                  (BlocksCut.phaseName n, .integer ((2 * m + 1 : Nat) : Int)) ::
                  (wordsPre n L.length ++ f.names) := by
    intro d
    induction d with
    | zero =>
      intro j g hd hj hg hv1 hkey1 hc1 hk1 hw1
      have hjl : j = L.length := by omega
      subst hjl
      rw [List.drop_length]
      let q := Cursor.start g ss p.signals
      have hx := Cursor.rendezvousSite_eq (q := q) (a := ctx.agent) hv1 hax hty h64 hsp hr hkey1
        hc1 hk1 hp
      have hw0 : (BlocksCut.Site.mk view extent stride key count (2 * m) ds).nextRelease ctx.agent
          release (BlocksCut.wordsOf q.names n) = none := by
        show _ = none
        rw [show BlocksCut.wordsOf q.names n = L.length from hw1, hnext,
          List.getElem?_eq_none (Nat.le_refl _)]
      show ∃ k1, q.resolveRendezvous s ctx.agent release n = _ ∧ _
      rw [Cursor.resolveRendezvous_eq hx hc0 hw0, Cursor.rendezvous_half_even]
      refine ⟨_, rfl, fun _ => ⟨(q.rendezvousNext s n (2 * m)).withWords n 0, rfl, ?_, ?_,
        fun σ => ?_⟩⟩
      · simp [Cursor.code, Cursor.withWords, Cursor.rendezvousNext, q, Cursor.start, s,
          Cursor.site_rendezvousCall]
      · exact after_empty' (by simp [Cursor.code, Cursor.withWords, Cursor.rendezvousNext, q,
          Cursor.start, s, Cursor.site_rendezvousCall]) rfl
      · let p1 := (q.rendezvousNext s n (2 * m)).withWords n 0
        have hr1 : p1.rest = s :: ss := by
          simp [p1, Cursor.rest, Cursor.withWords, Cursor.rendezvousNext, q, Cursor.start, s,
            Cursor.site_rendezvousCall]
        have h2 : p1.cutAfter ctx layout (p1.frame σ) =
            (Cursor.start (p1.frame σ) ss p1.signals).resolveCut s ctx.agent layout := by
          simp only [Cursor.cutAfter, hr1]
          rfl
        let q1 := Cursor.start (p1.frame σ) ss p1.signals
        obtain ⟨hv2, hkey2, hc2, hk2, -⟩ :=
          Cursor.lookup_withWords (q.rendezvousNext s n (2 * m)) n 0
        obtain ⟨hv3, hkey3, hc3, hk3⟩ := Cursor.lookup_rendezvousNext q s n (2 * m)
        have hx1 := Cursor.rendezvousSite_eq (q := q1) (a := ctx.agent) (hv2.trans (hv3.trans hv1))
          hax hty h64 hsp hr (hkey2.trans (hkey3.trans hkey1)) (hc2.trans (hc3.trans hc1))
          (hk2.trans hk3) hp
        have h2m1 : ¬ (2 * m + 1) % 2 = 0 := by omega
        have hw1' : (BlocksCut.Site.mk view extent stride key count (2 * m + 1) ds).nextRelease
            ctx.agent release (BlocksCut.wordsOf q1.names n) = none := by
          simp [BlocksCut.Site.nextRelease]
        rw [h2, Cursor.resolveCut_call, Cursor.resolveRendezvous_eq hx1 hc0 hw1',
          Cursor.rendezvous_half_odd]
        refine ⟨_, rfl, fun _ => ⟨(q1.rendezvousNext s n (2 * m + 1)).withWords n 0, rfl, ?_, rfl,
          rfl, rfl, ?_⟩⟩
        · simp only [Cursor.withWords, Cursor.rendezvousNext, if_neg h2m1]; rfl
        · simp only [Cursor.withWords, Cursor.rendezvousNext, q1, q, p1, Cursor.start,
            Cursor.frame, hg, List.cons.injEq, Prod.mk.injEq, Expr.Scalar.integer.injEq, true_and,
            and_true] <;> first | omega | (refine ⟨?_, ?_⟩ <;> omega)
    | succ d ih =>
      intro j g hd hj hg hv1 hkey1 hc1 hk1 hw1
      have hjl : j < L.length := by omega
      rw [List.drop_eq_getElem_cons hjl]
      let q := Cursor.start g ss p.signals
      have hx := Cursor.rendezvousSite_eq (q := q) (a := ctx.agent) hv1 hax hty h64 hsp hr hkey1
        hc1 hk1 hp
      have hws : (BlocksCut.Site.mk view extent stride key count (2 * m) ds).nextRelease ctx.agent
          release (BlocksCut.wordsOf q.names n) = some L[j] := by
        show _ = _
        rw [show BlocksCut.wordsOf q.names n = j from hw1, hnext, List.getElem?_eq_getElem hjl]
      refine ⟨_, Cursor.resolveRendezvous_word hx hws, fun _ =>
        ⟨q.wordNext s n (BlocksCut.wordsOf q.names n), rfl, ?_, ?_, fun σ => ?_⟩⟩
      · simp [Cursor.code, Cursor.wordNext, Cursor.withWords, q, Cursor.start, s,
          Cursor.site_rendezvousCall]
      · exact after_empty' (by simp [Cursor.code, Cursor.wordNext, Cursor.withWords, q,
          Cursor.start, s, Cursor.site_rendezvousCall]) rfl
      · let p' := q.wordNext s n (BlocksCut.wordsOf q.names n)
        have hr1 : p'.rest = s :: ss := by
          simp [p', Cursor.rest, Cursor.wordNext, Cursor.withWords, q, Cursor.start, s,
            Cursor.site_rendezvousCall]
        have h2 : p'.cutAfter ctx layout (p'.frame σ) =
            (Cursor.start (p'.frame σ) ss p.signals).resolveRendezvous s ctx.agent release n := by
          simp only [Cursor.cutAfter, hr1]
          exact Cursor.resolveCut_call _ _ _ _ _
        rw [h2]
        obtain ⟨hv2, hkey2, hc2, hk2, hw2⟩ :=
          Cursor.lookup_withWords q n (BlocksCut.wordsOf q.names n + 1)
        have hwj : BlocksCut.wordsOf q.names n = j := hw1
        have hg' : (p'.frame σ).names = wordsPre n (j + 1) ++ f.names := by
          show (BlocksCut.wordsName n, Expr.Scalar.integer ((BlocksCut.wordsOf q.names n + 1 : Nat) : Int))
            :: g.names = _
          rw [hwj, hg]; rfl
        exact ih (j + 1) (p'.frame σ) (by omega) (by omega) hg' (hv2.trans hv1)
          (hkey2.trans hkey1) (hc2.trans hc1) (hk2.trans hk1) (hw2.trans (by rw [hwj]))
  have h1 : p.cutAfter ctx layout f =
      (Cursor.start f ss p.signals).resolveRendezvous s ctx.agent release n := by
    simp only [Cursor.cutAfter, hterm, hrest]
    exact Cursor.resolveCut_call _ _ _ _ _
  rw [h1]
  have h := hmid L.length 0 f (Nat.sub_zero _) (Nat.zero_le _) rfl hv hkey hc hk hw
  rw [List.drop_zero, hLl] at h
  exact h


/-- A cursor with no local prefix has the same post-segment frame under every library. -/
theorem after_lib_of_code_nil {ctx : Worker} {p : Cursor} (h : p.code = []) (σ : DistState)
    (lib : Ops.Library) : p.after ctx σ lib = p.after ctx σ := by
  simp [Cursor.after, Cursor.effect, Cursor.localPrefix, h, Exec.stmtsFx, Macro.anyNestedList]

/-- A tile-operation call changes only memory. -/
theorem invokeFx_names {ctx : Worker} {lib : Ops.Library} {n : Name} {args : List Argument}
    {f f' : Expr.Frame} (h : (Exec.invokeFx ctx (.invoke n args) lib).run f = .ok f') :
    f'.names = f.names := by
  simp only [Exec.invokeFx, Exec.applyContract] at h
  obtain ⟨k, -, h⟩ := Expr.bind_ok h
  cases hk : k.run f.memory with
  | none => simp [hk] at h
  | some m => simp [hk, pure, Except.pure] at h; cases h; rfl

/-! ## CTA 0: the `DC:36` round -/

/-- `DC:37`–`DC:39` and patched 40–43: the clear arm after `DC:36`. -/
def k27ClearTail : List Statement :=
  [clearCall `channel_head_idx, clearCall `channel_tail_idx,
   Cursor.rendezvousCall Bool.true `barrier_signal, acq, if41, sync43]

/-- Patched 40–43. -/
def k27P40 : List Statement := [acq, if41, sync43]

theorem k27Clear_eq : k27Clear = Cursor.rendezvousCall Bool.false `barrier_signal :: k27ClearTail :=
  rfl

/-- The names of CTA 0 after the counter start, the launch facts and `DC:31` (round 8: on the
start frame `frameW`, with the exchange cells bound first). -/
def frame1 (N C M r tx : Nat) (σ : DistState) : Expr.Frame :=
  {frameW N C M r 0 tx σ with
    names := (`tx, .integer (tx : Int)) ::
      (BlocksCut.countName `barrier_signal, .integer ((threadsOf N * N : Nat) : Int)) ::
      (BlocksCut.keyName `barrier_signal, .integer ((0 : Nat) : Int)) ::
      (SyncCut.threadsName, .integer ((threadsOf N : Nat) : Int)) ::
      (`num_recv_tokens, .integer (M : Int)) :: (`num_channels, .integer (C : Int)) ::
      (`num_ranks, .integer (N : Int)) :: (frameW N C M r 0 tx σ).names}

/-- The program of thread `tx` of CTA `0` on rank `r`. -/
noncomputable def prog (plan : Ops.FillPlan) (N C M r tx : Nat) : AgentProgram (Except String Cursor) :=
  Unroll.program (genArgs N C M r 0 tx).worker (genArgs N C M r 0 tx).signalRegion
    (genLib plan N C M r 0 tx)

/-- Round 8. Where no loop hides a site, `prog` (the loop-walk program, #2804 P5b) has the next
event of the nested-site program (`Unroll.program_eq_nested`). -/
theorem prog_next_nested (plan : Ops.FillPlan) (N C M r tx : Nat) {p : Cursor}
    (h : Macro.anyNestedList (Unroll.loopHides p.signals) p.todo = Bool.false) (σ : DistState) :
    (prog plan N C M r tx).next (.ok p) σ = (Nested.program (genArgs N C M r 0 tx).worker
      (genArgs N C M r 0 tx).signalRegion (genLib plan N C M r 0 tx)).next (.ok p) σ :=
  (Unroll.program_eq_nested _ _ _ (.inl h)).2 σ

theorem worker0_agent (N C M r tx : Nat) : (genArgs N C M r 0 tx).worker.agent = genAgent r 0 tx := by
  rw [ScaleArgs.worker_agent, genArgs_agent]

open private assign binary intOf lookupView integer narrow from VeriTile.TileLang.DSL.Expr in
/-- The walk of a CTA-0 start cursor (round 8: the generated start `frameW`/`genBodyW` under the
loop-walk program): the counter start, the launch facts and `DC:31` run, `DC:35` selects the
clear arm, and the walk stops before `DC:36` with the clear arm left, on the names of `frame1`. -/
theorem genK27_cta0_walk (plan : Ops.FillPlan) {N C M r tx : Nat} (hr : r < N)
    (hcount : threadsOf N * N < 2 ^ 31) (hN : 32 * N < 2 ^ 31) (hC : C < 2 ^ 31)
    (hM : M < 2 ^ 31) (htx : tx < 2 ^ 31) (σ σ' : DistState) :
    ∃ f, (Unroll.walk (genArgs N C M r 0 tx).worker (genArgs N C M r 0 tx).signalRegion
      (Cursor.start (frameW N C M r 0 tx σ') (genBodyW N C M tx) []) (genLib plan N C M r 0 tx)).run
      ((Cursor.start (frameW N C M r 0 tx σ') (genBodyW N C M tx) []).frame σ) =
      .ok (f, k27Clear) ∧ f.names = (frame1 N C M r tx σ).names := by
  have hT : threadsOf N < 2 ^ 31 := by unfold threadsOf; omega
  have hN' : N < 2147483648 := by omega
  have hC' : C < 2147483648 := by omega
  have hM' : M < 2147483648 := by omega
  have ht' : tx < 2147483648 := by omega
  have hT' : threadsOf N < 2147483648 := by omega
  have hc' : threadsOf N * N < 2147483648 := by omega
  have hpos : 0 < threadsOf N * N := Nat.mul_pos (by unfold threadsOf; omega) (by omega)
  have h1 : (0 : Int) ≤ (threadsOf N : Int) * (N : Int) := by positivity
  have h2 : ((threadsOf N : Int) * (N : Int)).toNat = threadsOf N * N := by
    rw [← Int.natCast_mul, Int.toNat_natCast]
  have hag := worker0_agent N C M r tx
  unfold Unroll.walk
  rw [if_pos (by rfl)]
  simp only [Cursor.start, genBodyW, occ0, fact, SyncCut.declareThreads, BlocksCut.declare, tidL,
    List.cons_append, List.nil_append, Unroll.walkL, Unroll.walkS, Unroll.plain, k27Clear,
    Cursor.rendezvousCall]
  simp +decide only [Unroll.stop, Unroll.unitHead?, Unroll.dynamic?, Cursor.site, Macro.anyNested,
    Macro.anyNestedList, if_false, if_true, Bool.false_eq_true, Bool.or_false, Bool.or_true, Bool.true_or]
  simp +decide [Walk.seq, Walk.cond, Walk.leaf, LocalWord.writeback, Exec.stmtFx, Exec.stepFx, Fx.seq, Fx.ok,
    Expr.step, Expr.eval, assign, lookupView, integer, narrow, Expr.subscripts, Expr.Region.select,
    Expr.denseAxes, WarpShuffle.occurrenceName, WarpShuffle.exchangeName, Cursor.frame, frameW, bindW,
    WarpShuffle.bindings, frame0, frame1, tensors, bind, Except.bind, pure,
    Except.pure, List.lookup, bx0, hN', hC', hM', ht', hT', hc', name_beq,
    BlocksCut.countName, BlocksCut.keyName, SyncCut.threadsName, binary, intOf, Unroll.check,
    Unroll.cutIn, Unroll.unitHead?, Nested.resume, Cursor.cutAfter, Cursor.rest, Cursor.resolveCut,
    Cursor.resolveRendezvous, Cursor.rendezvousSite, hag, genAgent, barrierView, BlocksCut.natOf,
    BlocksCut.countOf, BlocksCut.phaseOf, BlocksCut.peers, BlocksCut.Site.nextRelease, BlocksCut.wordsOf,
    Agent.rankOf, hr, hpos, Cursor.start, h1, h2, BlocksCut.roundEvent_eq _ _ _ _ _ hpos]
  all_goals exact ⟨_, rfl, rfl⟩

/-- UNSIGNED, CANDIDATE. **`DC:36` on CTA 0, arrival and return.** From its start cursor a CTA-0
thread issues the plain arrival on the rendezvous counter of key `0`; from the arrival's
continuation, in every state, the plain return at `T N * N` arrivals; and from the return's
continuation it is at `DC:37` (`k27ClearTail`) with no pending write-back, rendezvous phase `2`
and no word releases since the return. -/
theorem genK27_cta0_dc36 (plan : Ops.FillPlan) {N C M r tx : Nat} (hr : r < N)
    (hcount : threadsOf N * N < 2 ^ 31) (hN : 32 * N < 2 ^ 31) (hC : C < 2 ^ 31)
    (hM : M < 2 ^ 31) (htx : tx < 2 ^ 31) (σ σ' : DistState) :
    ∃ k1, (prog plan N C M r tx).next
        (.ok (Cursor.start (frameW N C M r 0 tx σ') (genBodyW N C M tx) [])) σ =
      .emitGroup ⟨genAgent r 0 tx, .bump ⟨BlocksCut.counter 0, .add, 1, .plain⟩, .noValue⟩ [] k1 ∧
    ∀ vs, ∃ p1, k1 vs = .ok p1 ∧ p1.code = [] ∧
      (∀ σ, p1.after (genArgs N C M r 0 tx).worker σ = .ok (p1.frame σ)) ∧
      ∀ σ1, ∃ k2, (prog plan N C M r tx).next (.ok p1) σ1 =
        .emitGroup ⟨genAgent r 0 tx, .wait (BlocksCut.counter 0) .ge (threadsOf N * N) .plain,
          .noValue⟩ [] k2 ∧
      ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.todo = k27ClearTail ∧ p2.signals = [] ∧
        p2.pending = none ∧ p2.terminal = none ∧
        p2.names = (BlocksCut.wordsName `barrier_signal, .integer ((0 : Nat) : Int)) ::
          (BlocksCut.phaseName `barrier_signal, .integer ((2 : Nat) : Int)) ::
          (BlocksCut.wordsName `barrier_signal, .integer ((0 : Nat) : Int)) ::
          (BlocksCut.phaseName `barrier_signal, .integer ((1 : Nat) : Int)) ::
          (frame1 N C M r tx σ).names := by
  have hag := worker0_agent N C M r tx
  have hN0 : 0 < N := by omega
  have hpos : 0 < threadsOf N * N := Nat.mul_pos (by unfold threadsOf; omega) hN0
  have hTN : ((threadsOf N * N : Nat) : Int).toNat = threadsOf N * N := Int.toNat_natCast _
  have hI1 : (0 : Int) ≤ (threadsOf N : Int) * (N : Int) := by positivity
  have hI2 : ((threadsOf N : Int) * (N : Int)).toNat = threadsOf N * N := by
    rw [← Int.natCast_mul, Int.toNat_natCast]
  obtain ⟨f, hw, hfn⟩ := genK27_cta0_walk plan hr hcount hN hC hM htx σ σ'
  obtain ⟨k1, h1, hk⟩ := rendezvous_round_names (m := 0) (release := Bool.false)
    (ds := if tx < N then [tx] else []) (ctx := (genArgs N C M r 0 tx).worker)
    (layout := (genArgs N C M r 0 tx).signalRegion)
    (p := Nested.resume (Cursor.start (frameW N C M r 0 tx σ') (genBodyW N C M tx) []) k27Clear)
    (f := f) (ss := k27ClearTail) (view := barrierView N r) (extent := N)
    (stride := 1) (key := 0) (count := threadsOf N * N) rfl rfl
    (by rw [hfn]; simp +decide [frame1, frameW, bindW, WarpShuffle.bindings, frame0, tensors, List.lookup, name_beq]) rfl rfl rfl
    (by rw [hag]; rfl) (by rw [hag]; exact hr)
    (by rw [hfn]; simp +decide [BlocksCut.natOf, frame1, List.lookup, name_beq])
    (by rw [hfn]; simp +decide [BlocksCut.countOf, BlocksCut.natOf, frame1, hpos, hTN, hI1, hI2, List.lookup, name_beq,
      bind, Except.bind, pure, Except.pure])
    (by rw [hfn]; simp +decide [BlocksCut.phaseOf, frame1, frameW, bindW, WarpShuffle.bindings, frame0, tensors, List.lookup, name_beq])
    (by rw [hfn]; simp +decide [BlocksCut.wordsOf, frame1, frameW, bindW, WarpShuffle.bindings, frame0, tensors, List.lookup, name_beq])
    (by rw [hag]; rfl)
  refine ⟨k1, ?_, fun vs => ?_⟩
  · unfold prog
    show (((Unroll.walk _ _ _ _).run _ >>= fun fr =>
      Unroll.cutIn _ _ (Nested.resume _ fr.2) fr.1).toOption.getD .finish) = _
    rw [hw]
    have hci : Unroll.cutIn (genArgs N C M r 0 tx).worker (genArgs N C M r 0 tx).signalRegion
        (Nested.resume (Cursor.start (frameW N C M r 0 tx σ') (genBodyW N C M tx) []) k27Clear) f =
        (Nested.resume (Cursor.start (frameW N C M r 0 tx σ') (genBodyW N C M tx) []) k27Clear).cutAfter
          (genArgs N C M r 0 tx).worker (genArgs N C M r 0 tx).signalRegion f := by
      first | rfl | simp [Unroll.cutIn, Nested.resume, Cursor.start, k27Clear, Cursor.rendezvousCall,
        Unroll.unitHead?]
    simp only [bind, Except.bind, hci, h1, hag]
    simp [Except.toOption, BlocksCut.arrivalMode]
  obtain ⟨p1, hp1, hc1, ha1, h2⟩ := hk vs
  refine ⟨p1, hp1, hc1, ha1, fun σ1 => ?_⟩
  obtain ⟨k2, hk2, hw2⟩ := h2 σ1
  have hn1 : Macro.anyNestedList (Cursor.site p1.signals) p1.code = Bool.false := by rw [hc1]; rfl
  refine ⟨k2, ?_, fun ws => ?_⟩
  · unfold prog
    rw [unroll_next_eq_lib _ _ _ hn1]
    simp only [Cursor.program, after_lib_of_code_nil hc1, ha1, bind, Except.bind, hk2, hag]
    simp [Except.toOption]
  obtain ⟨p2, hp2, ht, hsig, hpend, hterm, hn⟩ := hw2 ws
  refine ⟨p2, hp2, ht, hsig, hpend, hterm, ?_⟩
  rw [hn, hfn]
  all_goals rfl

/-! ## CTA 0: the `DC:39` round -/

/-- A run of the two clears keeps the bindings. -/
theorem clears_names {ctx : Worker} {lib : Ops.Library} {f f' : Expr.Frame}
    (h : (Exec.stmtsFx ctx [clearCall `channel_head_idx, clearCall `channel_tail_idx] lib).run f =
      .ok f') : f'.names = f.names := by
  simp only [clearCall, Exec.stmtsFx, Fx.seq, Fx.ok] at h
  obtain ⟨g1, h1, h⟩ := Expr.bind_ok h
  obtain ⟨g2, h2, h⟩ := Expr.bind_ok h
  cases h
  rw [invokeFx_names h2, invokeFx_names h1]

/-- The segment before `DC:39` is the two clears, and a run of it keeps the bindings. -/
theorem dc39_after_names (ctx : Worker) (lib : Ops.Library) {p2 : Cursor}
    (ht : p2.todo = k27ClearTail) (hsig : p2.signals = []) (hpend : p2.pending = none)
    (σ : DistState) {f : Expr.Frame} (hf : p2.after ctx σ lib = .ok f) : f.names = p2.names := by
  have hl : p2.localPrefix = .ok [clearCall `channel_head_idx, clearCall `channel_tail_idx] := by
    simp only [Cursor.localPrefix, Cursor.code, ht, hsig]; rfl
  simp only [Cursor.after, Cursor.effect, hl, hpend, LocalWord.writeback, Fx.seq, Fx.ok] at hf
  exact (clears_names hf).trans rfl

/-- The `DC:39` word release into `barrier_signal[r]` of rank `tx` as a group of its own, if
`tx < N`, followed by an empty segment, and then `F` at the cursor after it; if `N ≤ tx`, `F`
at `p2`. -/
def RelThen (plan : Ops.FillPlan) (N C M r tx : Nat) (F : Cursor → DistState → Prop) (p2 : Cursor)
    (σ : DistState) : Prop :=
  (tx < N → ∃ k0, (prog plan N C M r tx).next (.ok p2) σ =
      .emitGroup ⟨genAgent r 0 tx, BlocksCut.wordRelease (barrierView N r).base 1 r tx, .noValue⟩
        [] k0 ∧
    ∀ vs, ∃ p', k0 vs = .ok p' ∧ p'.code = [] ∧
      (∀ σ, p'.after (genArgs N C M r 0 tx).worker σ = .ok (p'.frame σ)) ∧ ∀ σ', F p' σ') ∧
  (N ≤ tx → F p2 σ)

/-- The `DC:39` arrival alone, an empty segment, the plain return at `2 (T N * N)` arrivals,
and `P` at the return cursor. -/
def ArrRound (plan : Ops.FillPlan) (N C M r tx : Nat) (P : Cursor → Prop) (q : Cursor)
    (σ : DistState) : Prop :=
  ∃ k1, (prog plan N C M r tx).next (.ok q) σ =
      .emitGroup ⟨genAgent r 0 tx, .bump ⟨BlocksCut.counter 0, .add, 1, .atomic .sys .release⟩,
        .noValue⟩ [] k1 ∧
    ∀ vs, ∃ p3, k1 vs = .ok p3 ∧ p3.code = [] ∧
      (∀ σ, p3.after (genArgs N C M r 0 tx).worker σ = .ok (p3.frame σ)) ∧ ∀ σ1, ∃ k2,
      (prog plan N C M r tx).next (.ok p3) σ1 =
        .emitGroup ⟨genAgent r 0 tx, .wait (BlocksCut.counter 0) .ge (2 * (threadsOf N * N)) .plain,
          .noValue⟩ [] k2 ∧
      ∀ ws, ∃ p4, k2 ws = .ok p4 ∧ P p4

/-- UNSIGNED, CANDIDATE. **`DC:39` on CTA 0.** Once the thread's two clears have run (to some
frame `f`, the DL-130 fill premise), the nested program issues the DL-140 word release into
`barrier_signal[r]` of rank `tx` as a group of its own if `tx < N`, then the system-scope release
arrival alone, then the plain return at `2 (T N * N)` arrivals, and continues at patched 40 with
no pending write-back; the return cursor adds the words and phase bindings of the round. -/
theorem genK27_cta0_dc39 (plan : Ops.FillPlan) (N C M r tx : Nat) (hr : r < N)
    (p2 : Cursor) (ht : p2.todo = k27ClearTail) (hsig : p2.signals = []) (hpend : p2.pending = none)
    (hterm : p2.terminal = none)
    (hv : p2.names.lookup `barrier_signal = some (.region (barrierView N r)))
    (hkey : BlocksCut.natOf p2.names (BlocksCut.keyName `barrier_signal) "key" = .ok 0)
    (hc : BlocksCut.countOf p2.names `barrier_signal = .ok (threadsOf N * N))
    (hph : BlocksCut.phaseOf p2.names `barrier_signal = .ok 2)
    (hw : BlocksCut.wordsOf p2.names `barrier_signal = 0)
    (σ : DistState) (f : Expr.Frame)
    (hf : p2.after (genArgs N C M r 0 tx).worker σ (genLib plan N C M r 0 tx) = .ok f) :
    RelThen plan N C M r tx (ArrRound plan N C M r tx fun p4 =>
      p4.todo = k27P40 ∧ p4.signals = [] ∧ p4.pending = none ∧ p4.terminal = none ∧
        p4.names = (BlocksCut.wordsName `barrier_signal, .integer 0) ::
          (BlocksCut.phaseName `barrier_signal, .integer 4) ::
          (BlocksCut.wordsName `barrier_signal, .integer 0) ::
          (BlocksCut.phaseName `barrier_signal, .integer 3) ::
          (wordsPre `barrier_signal (if tx < N then 1 else 0) ++ p2.names)) p2 σ := by
  have hag := worker0_agent N C M r tx
  have hfn := dc39_after_names _ _ ht hsig hpend σ hf
  have hrest : p2.rest = Cursor.rendezvousCall Bool.true `barrier_signal :: k27P40 := by
    simp only [Cursor.rest, ht, hsig]; rfl
  have hcode : Macro.anyNestedList (Cursor.site p2.signals) p2.code = Bool.false := by
    simp only [Cursor.code, ht, hsig]; rfl
  have hk := rendezvous_round_names (m := 1) (release := Bool.true)
    (ds := if tx < N then [tx] else []) (ctx := (genArgs N C M r 0 tx).worker)
    (layout := (genArgs N C M r 0 tx).signalRegion) (p := p2) (f := f) (ss := k27P40)
    (view := barrierView N r) (extent := N) (stride := 1) (key := 0) (count := threadsOf N * N)
    hterm hrest (hfn ▸ hv) rfl rfl rfl (by rw [hag]; rfl) (by rw [hag]; exact hr) (hfn ▸ hkey)
    (hfn ▸ hc) (hfn ▸ hph) (hfn ▸ hw) (by rw [hag]; rfl)
  have hL : ∀ x : List Emission, (if Bool.true = Bool.true then x else []) = x := fun _ => rfl
  have hR : (BlocksCut.Site.mk (barrierView N r) N 1 0 (threadsOf N * N) (2 * 1)
        (if tx < N then [tx] else [])).releases (genArgs N C M r 0 tx).worker.agent =
      (if tx < N then [(⟨genAgent r 0 tx, BlocksCut.wordRelease (barrierView N r).base 1 r tx,
        .noValue⟩ : Emission)] else []) := by
    simp only [BlocksCut.Site.releases, hag]; split <;> rfl
  rw [hL, hR] at hk
  have hk' := Cursor.Chain.mono (G := fun res => ∀ (q : Cursor) σ1,
      (prog plan N C M r tx).next (.ok q) σ1 = res.toOption.getD .finish →
      ArrRound plan N C M r tx (fun p4 =>
        p4.todo = k27P40 ∧ p4.signals = [] ∧ p4.pending = none ∧ p4.terminal = none ∧
          p4.names = (BlocksCut.wordsName `barrier_signal, .integer 0) ::
            (BlocksCut.phaseName `barrier_signal, .integer 4) ::
            (BlocksCut.wordsName `barrier_signal, .integer 0) ::
            (BlocksCut.phaseName `barrier_signal, .integer 3) ::
            (wordsPre `barrier_signal (if tx < N then 1 else 0) ++ p2.names)) q σ1)
    (fun res hres q σ1 hq => by
      obtain ⟨k1, h1, hk1⟩ := hres
      refine ⟨k1, by rw [hq, h1, hag]; rfl, fun vs => ?_⟩
      obtain ⟨p3, hp3, hc3, ha3, h2⟩ := hk1 vs
      refine ⟨p3, hp3, hc3, ha3, fun σ2 => ?_⟩
      obtain ⟨k2, hk2, hw2⟩ := h2 σ2
      have hcode3 : Macro.anyNestedList (Cursor.site p3.signals) p3.code = Bool.false := by
        rw [hc3]; rfl
      refine ⟨k2, ?_, fun ws => ?_⟩
      · unfold prog
        rw [unroll_next_eq_lib _ _ _ hcode3]
        simp only [Cursor.program, after_lib_of_code_nil hc3, ha3, bind, Except.bind, hk2, hag]
        simp [Except.toOption]
      obtain ⟨p4, hp4, ht4, hsig4, hpend4, hterm4, hn4⟩ := hw2 ws
      refine ⟨p4, hp4, ht4, hsig4.trans hsig, hpend4, hterm4, ?_⟩
      rw [hn4, hfn]
      by_cases h : tx < N <;> simp [h]) hk
  have hnx : (prog plan N C M r tx).next (.ok p2) σ =
      (p2.cutAfter (genArgs N C M r 0 tx).worker (genArgs N C M r 0 tx).signalRegion f).toOption.getD
        .finish := by
    unfold prog
    rw [unroll_next_eq_lib _ _ _ hcode]
    simp only [Cursor.program, hf, bind, Except.bind]
  refine ⟨fun hlt => ?_, fun hle => ?_⟩
  · rw [if_pos hlt] at hk'
    obtain ⟨k0, h0, hk0⟩ := hk'
    refine ⟨k0, by rw [hnx, h0]; rfl, fun vs => ?_⟩
    obtain ⟨p', h1, h2, h3, h4⟩ := hk0 vs
    refine ⟨p', h1, h2, h3, fun σ' => h4 σ' p' σ' ?_⟩
    have hc' : Macro.anyNestedList (Cursor.site p'.signals) p'.code = Bool.false := by
      rw [h2]; rfl
    unfold prog
    rw [unroll_next_eq_lib _ _ _ hc']
    simp only [Cursor.program, after_lib_of_code_nil h2, h3, bind, Except.bind]
  · rw [if_neg (by omega)] at hk'
    exact hk' p2 σ hnx

theorem RelThen.mono {plan : Ops.FillPlan} {N C M r tx : Nat} {F G : Cursor → DistState → Prop}
    (hFG : ∀ q σ, F q σ → G q σ) {p2 : Cursor} {σ : DistState}
    (h : RelThen plan N C M r tx F p2 σ) : RelThen plan N C M r tx G p2 σ :=
  ⟨fun hlt => by
    obtain ⟨k0, h0, hk⟩ := h.1 hlt
    exact ⟨k0, h0, fun vs => by
      obtain ⟨p', h1, h2, h3, h4⟩ := hk vs
      exact ⟨p', h1, h2, h3, fun σ' => hFG _ _ (h4 σ')⟩⟩,
   fun hle => hFG _ _ (h.2 hle)⟩

theorem ArrRound.mono {plan : Ops.FillPlan} {N C M r tx : Nat} {P Q : Cursor → Prop}
    (hPQ : ∀ q, P q → Q q) {q : Cursor} {σ : DistState} (h : ArrRound plan N C M r tx P q σ) :
    ArrRound plan N C M r tx Q q σ := by
  obtain ⟨k1, h1, hk⟩ := h
  refine ⟨k1, h1, fun vs => ?_⟩
  obtain ⟨p3, h2, h3, h4, h5⟩ := hk vs
  refine ⟨p3, h2, h3, h4, fun σ1 => ?_⟩
  obtain ⟨k2, h6, h7⟩ := h5 σ1
  exact ⟨k2, h6, fun ws => by obtain ⟨p4, h8, h9⟩ := h7 ws; exact ⟨p4, h8, hPQ _ h9⟩⟩

/-- UNSIGNED, CANDIDATE. **CTA 0 on `genK27Launch`, from the start to patched 40.** Every
thread `tx < T N` of CTA `0` of rank `r < N` starts at its start cursor, runs its nested-site
program, issues the `DC:36` arrival and return, and, once its two clears have run (the DL-130
fill premise), issues `DC:39` (`RelThen`, `ArrRound`) and reaches the patched-40 cursor. -/
theorem genK27_cta0_to_p40 (plan : Ops.FillPlan) (env : Dist.Launch Unit) {σ₀ : DistState}
    {N C M r tx : Nat} (hr : r < N) (hN : 32 * N < int32Limit) (hC : C + 1 < int32Limit)
    (htx : tx < threadsOf N) (hσ : σ₀.numRanks = N) (hcount : threadsOf N * N < 2 ^ 31)
    (hM : M < 2 ^ 31) (hck : K27Check N C M) :
    (genK27Launch plan env σ₀ N C M).start (genAgent r 0 tx) =
        some (.ok (Cursor.start (frameW N C M r 0 tx σ₀) (genBodyW N C M tx) [])) ∧
    (genK27Launch plan env σ₀ N C M).program (genAgent r 0 tx) = prog plan N C M r tx ∧
    ∀ σ, ∃ k1, (prog plan N C M r tx).next
        (.ok (Cursor.start (frameW N C M r 0 tx σ₀) (genBodyW N C M tx) [])) σ =
      .emitGroup ⟨genAgent r 0 tx, .bump ⟨BlocksCut.counter 0, .add, 1, .plain⟩, .noValue⟩ [] k1 ∧
    ∀ vs, ∃ p1, k1 vs = .ok p1 ∧ ∀ σ1, ∃ k2, (prog plan N C M r tx).next (.ok p1) σ1 =
        .emitGroup ⟨genAgent r 0 tx, .wait (BlocksCut.counter 0) .ge (threadsOf N * N) .plain,
          .noValue⟩ [] k2 ∧
      ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ ∀ σ2 f,
        p2.after (genArgs N C M r 0 tx).worker σ2 (genLib plan N C M r 0 tx) = .ok f →
        RelThen plan N C M r tx (ArrRound plan N C M r tx fun p4 =>
          p4.todo = k27P40 ∧ p4.signals = [] ∧ p4.pending = none ∧ p4.terminal = none) p2 σ2 := by
  have hs := genK27_start plan env (M := M) hck hr hN hC (Nat.zero_le C) htx hσ
  have hp := genK27_program plan env σ₀ (M := M) hr (Nat.zero_le C) htx
  unfold int32Limit at hN hC
  have ht : tx < 2 ^ 31 := by unfold threadsOf at htx; omega
  refine ⟨hs, hp, fun σ => ?_⟩
  obtain ⟨k1, e1, h1⟩ := genK27_cta0_dc36 plan (C := C) (M := M) (tx := tx) hr hcount hN (by omega) hM ht σ σ₀
  refine ⟨k1, e1, fun vs => ?_⟩
  obtain ⟨p1, hp1, -, -, h2⟩ := h1 vs
  refine ⟨p1, hp1, fun σ1 => ?_⟩
  obtain ⟨k2, e2, h3⟩ := h2 σ1
  refine ⟨k2, e2, fun ws => ?_⟩
  obtain ⟨p2, hp2, ht2, hsig, hpend, hterm, hn⟩ := h3 ws
  refine ⟨p2, hp2, fun σ2 f hf => ?_⟩
  have hN0 : 0 < N := by omega
  have hpos : 0 < threadsOf N * N := Nat.mul_pos (by unfold threadsOf; omega) hN0
  have hTN : ((threadsOf N * N : Nat) : Int).toNat = threadsOf N * N := Int.toNat_natCast _
  have hI1 : (0 : Int) ≤ (threadsOf N : Int) * (N : Int) := by positivity
  have hI2 : ((threadsOf N : Int) * (N : Int)).toNat = threadsOf N * N := by
    rw [← Int.natCast_mul, Int.toNat_natCast]
  have h4 := genK27_cta0_dc39 plan N C M r tx hr p2 ht2 hsig hpend hterm
    (by rw [hn]; simp +decide [frame1, frameW, bindW, WarpShuffle.bindings, frame0, tensors, List.lookup, name_beq])
    (by rw [hn]; simp +decide [BlocksCut.natOf, frame1, List.lookup, name_beq])
    (by rw [hn]; simp +decide [BlocksCut.countOf, BlocksCut.natOf, frame1, hpos, hTN, hI1, hI2, List.lookup,
      name_beq, bind, Except.bind, pure, Except.pure])
    (by rw [hn]; simp +decide [BlocksCut.phaseOf, List.lookup, name_beq])
    (by rw [hn]; simp +decide [BlocksCut.wordsOf, List.lookup, name_beq])
    σ2 f hf
  exact RelThen.mono (fun q σ h => ArrRound.mono (fun p4 h4 => ⟨h4.1, h4.2.1, h4.2.2.1, h4.2.2.2.1⟩) h) h4

/-! ## Patched 41–43 on the nested program -/

/-- The cell of patched 40, as the executor allocates it for thread `tx` of rank `r`. -/
def acqView (r tx : Nat) : Expr.Region :=
  ⟨⟨.local ⟨r, [0]⟩ tx, ⟨Name.toString `barrier_acq⟩, 0⟩, [⟨1, 1⟩], .int, Bool.false⟩

/-- The walk of patched 40–43: allocate, evaluate `tx < num_ranks`, and stop at the `T.ld`
site or at the `T.sync_threads()` site. -/
theorem tail_walk (ctx : Worker) (chk : List Statement → Expr.Frame → Except String Unit)
    (K : Walk) (lib : Ops.Library) :
    Nested.walkL ctx [] chk [acq, if41, sync43] [] K lib =
      .seq (stmtFx ctx acq lib) (.cond (Expr.eval · (.binary .lt (.ident `tx) (.ident `num_ranks)))
        (Expr.evalReads · (.binary .lt (.ident `tx) (.ident `num_ranks))) fun
          | .boolean Bool.true => .leaf (chk [ld42, sync43]) [ld42, sync43]
          | .boolean Bool.false => .leaf (chk [sync43]) [sync43]
          | _ => .fail "expected a boolean condition") := by
  rfl

theorem tail_code (p : Cursor) (ht : p.todo = [acq, if41, sync43]) (hsig : p.signals = []) :
    Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true := by
  simp only [Cursor.code, ht, hsig]; rfl

/-- A frame with patched 40's binding. -/
def withAcq (f : Expr.Frame) (r tx : Nat) : Expr.Frame :=
  {f with names := (`barrier_acq, .region (acqView r tx)) :: f.names, fixed := `barrier_acq :: f.fixed}

/-- Patched 40 binds `barrier_acq` to the thread's own int32 cell. -/
theorem acq_run (N C M r tx : Nat) (lib : Ops.Library) (f : Expr.Frame) :
    (stmtFx (genArgs N C M r 0 tx).worker acq lib).run f =
      .ok (withAcq f r tx) := by
  simp [acq, stmtFx, k27Allocs, allocFx, allocate, ScaleArgs.worker,
    ScaleArgs.execContext, Worker.tid, Exec.region, Allocation.addr, genArgs,
    ScaleArgs.linearThreadIdx, acqView, withAcq, bind, Except.bind, pure, Except.pure, AllocForm.space,
    Expr.denseAxes]

open private binary intOf from VeriTile.TileLang.DSL.Expr in
/-- Patched 41's condition is `tx < N`. -/
theorem eval_cond (f : Expr.Frame) {tx N : Nat} (h1 : f.names.lookup `tx = some (.integer tx))
    (h2 : f.names.lookup `num_ranks = some (.integer N)) :
    Expr.eval f (.binary .lt (.ident `tx) (.ident `num_ranks)) = .ok (.boolean (decide (tx < N))) := by
  simp [Expr.eval, h1, h2, binary, intOf, bind, Except.bind, pure, Except.pure]

/-- The `T.ld` continuation of patched 42: the returned value `v` is assigned to `barrier_acq[0]`
in the next segment, before the rest. -/
def ldNext (q : Cursor) (v : Value) : Cursor :=
  {q with todo := .assign (.index `barrier_acq [.atIndex (.integer 0)]) v :: q.todo}

open private scaleArg? ncDefaultsOK from VeriTile.TileLang.DSL.Accepted in
open private integer from VeriTile.TileLang.DSL.Expr in
/-- **Patched 42.** The `T.ld` cut of thread `tx < N` is one load of its own rank's
`barrier_signal[tx]`, a system-scope acquire under either memory-order pin. -/
theorem ld_cut (q : Cursor) (a : Agent) (layout : Addr → Option Frontend.SignalRegion.Reading)
    {N r tx : Nat} (htx : tx < N)
    (hv : q.names.lookup `barrier_signal = some (.region (barrierView N r)))
    (h1 : q.names.lookup `tx = some (.integer tx))
    (h3 : q.names.lookup `barrier_acq = some (.region (acqView r tx))) (ha : a = genAgent r 0 tx) :
    ∃ k, q.resolveCut ld42 a layout = .ok (.emitGroup
        ⟨a, .access .load ⟨.global r, ⟨"barrier_signal"⟩, tx⟩ (.atomic .sys .acquire), .noValue⟩ [] k) ∧
      (∀ cell v, MemCut.loadValue cell = .ok v → k [some cell] = .ok (ldNext q v)) ∧
      ∀ cell e, MemCut.loadValue cell = .error e → k [some cell] = .error e := by
  rw [ld42, Cursor.resolveCut_ld]
  subst ha
  simp [Cursor.resolveLd, Cursor.memCell, scaleArg?, ncDefaultsOK, TileSignature.binds,
    Cursor.peArg, Expr.subscripts, Expr.eval, integer, MemCut.peer, Params.indicesNames,
    Params.valueNames, Expr.Region.select, Cursor.frame, Params.attributeBase, Agent.rankOf, htx,
    hv, h1, h3, barrierView, acqView, genAgent, bind, Except.bind, pure, Except.pure]
  generalize MemCut.sourceOf q.names = src
  cases src <;> simp [Mem.lower, MemCut.args] <;>
    exact ⟨_, rfl, fun cell v hv => by simp [hv, ldNext, bind, Except.bind, pure, Except.pure],
      fun cell e he => by simp [he, bind, Except.bind]⟩

theorem resume_cut_ld (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (hterm : p.terminal = none) (hsig : p.signals = []) (f : Expr.Frame) :
    (Nested.resume p [ld42, sync43]).cutAfter ctx layout f =
      (Cursor.start f [sync43] []).resolveCut ld42 ctx.agent layout := by
  simp only [Cursor.cutAfter, Nested.resume, hterm, Cursor.rest, hsig]
  rfl

theorem resume_rest_sync (p : Cursor) (hsig : p.signals = []) :
    (Nested.resume p [sync43]).rest = Cursor.syncThreads :: [] := by
  simp only [Cursor.rest, Nested.resume, hsig]; rfl

theorem wb_none (ctx : Worker) (f : Expr.Frame) : (LocalWord.writeback ctx none).run f = .ok f := by
  simp [LocalWord.writeback, Fx.ok]

/-! ## Patched 43's return and the thread's finish -/

/-- After the patched-43 arrival (continuation `k1`): the return half at the odd phase
`2 j + 1`, and then a cursor with no statement left whose next step is the finish. -/
def SyncRest (plan : Ops.FillPlan) (N C M r tx j : Nat)
    (k1 : List (Option MemCell) → Except String Cursor) : Prop :=
  ∀ vs, ∃ p1, k1 vs = .ok p1 ∧ p1.code = [] ∧
      (∀ σ, p1.after (genArgs N C M r 0 tx).worker σ = .ok (p1.frame σ)) ∧ ∀ σ1, ∃ k2, (prog plan N C M r tx).next (.ok p1) σ1 =
      .emitGroup ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ (threadsOf N) (2 * j + 1), .noValue⟩ [] k2 ∧
    ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.todo = [] ∧ p2.pending = none ∧ p2.terminal = none ∧
      ∀ σ2, (prog plan N C M r tx).next (.ok p2) σ2 = .finish

/-- Patched 43 (arrival at `2 j`, return at `2 j + 1` on the `T N`-thread barrier of the
thread's CTA), then the thread's finish. -/
def SyncFinish (plan : Ops.FillPlan) (N C M r tx j : Nat) (q : Cursor) (σ : DistState) : Prop :=
  ∃ k1, (prog plan N C M r tx).next (.ok q) σ =
      .emitGroup ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ (threadsOf N) (2 * j), .noValue⟩ [] k1 ∧
    SyncRest plan N C M r tx j k1

/-- **Patched 43 and the finish.** A cursor whose remaining sites are exactly patched 43 cuts
at the arrival; its continuation returns at the odd phase and then finishes. -/
theorem sync_rest (plan : Ops.FillPlan) (N C M r tx j : Nat) {q : Cursor} {f : Expr.Frame}
    (hterm : q.terminal = none) (hrest : q.rest = Cursor.syncThreads :: [])
    (hn : SyncCut.threadsOf f.names = .ok (threadsOf N)) (hk : SyncCut.phaseOf f.names = .ok (2 * j)) :
    ∃ k1, q.cutAfter (genArgs N C M r 0 tx).worker (genArgs N C M r 0 tx).signalRegion f =
        .ok (.emitGroup ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ (threadsOf N) (2 * j), .noValue⟩ [] k1) ∧
      SyncRest plan N C M r tx j k1 := by
  have hag := worker0_agent N C M r tx
  obtain ⟨k1, h1c, hk1⟩ := Cursor.syncThreads_round (ss := [])
    (layout := (genArgs N C M r 0 tx).signalRegion) (c := ⟨r, [0]⟩) (g := tx / 32) (t := tx) (m := j)
    hag hterm hrest hn hk
  rw [hag] at h1c
  refine ⟨k1, h1c, fun vs => ?_⟩
  obtain ⟨p1, hp1, hc1, ha1, h2⟩ := hk1 vs
  refine ⟨p1, hp1, hc1, ha1, fun σ1 => ?_⟩
  obtain ⟨k2, hk2, hw⟩ := h2 σ1
  have hn1 : Macro.anyNestedList (Cursor.site p1.signals) p1.code = Bool.false := by rw [hc1]; rfl
  refine ⟨k2, ?_, fun ws => ?_⟩
  · unfold prog
    rw [unroll_next_eq_lib _ _ _ hn1]
    simp only [Cursor.program, after_lib_of_code_nil hc1, ha1, bind, Except.bind, hk2, hag]
    simp [Except.toOption]
  obtain ⟨p2, hp2, ht2, -, -, -, hpend2, hterm2, -, -⟩ := hw ws
  have hc2 : p2.code = [] := by simp [Cursor.code, ht2]
  have hr2 : p2.rest = [] := by simp [Cursor.rest, ht2]
  refine ⟨p2, hp2, ht2, hpend2, hterm2, fun σ2 => ?_⟩
  have hn2 : Macro.anyNestedList (Cursor.site p2.signals) p2.code = Bool.false := by rw [hc2]; rfl
  unfold prog
  rw [unroll_next_eq_lib _ _ _ hn2]
  simp [Cursor.program, after_lib_of_code_nil hc2, after_empty' hc2 hpend2, Cursor.cutAfter,
    hterm2, hr2, bind, Except.bind, Except.toOption]

private theorem ne1 : (`tx == `barrier_acq) = Bool.false := by decide
private theorem ne2 : (`num_ranks == `barrier_acq) = Bool.false := by decide
private theorem ne3 : (`barrier_signal == `barrier_acq) = Bool.false := by decide
private theorem ne4 : (SyncCut.threadsName == `barrier_acq) = Bool.false := by decide
private theorem ne5 : (SyncCut.phaseName == `barrier_acq) = Bool.false := by decide

/-- **Patched 41–42.** At a cursor of the post-`DC:39` continuation (patched 40–43) that
binds `tx`, `num_ranks = N` and `barrier_signal`, a thread with `tx < N` issues, as its next
event, the patched-42 load of its own rank's `barrier_signal[tx]` (DL-140 wrote that word from
rank `tx` at `DC:39`). -/
theorem genK27_cta0_tail_ld (plan : Ops.FillPlan) (N C M r tx : Nat) (htx : tx < N) (p : Cursor)
    (ht : p.todo = [acq, if41, sync43]) (hsig : p.signals = []) (hpend : p.pending = none)
    (hterm : p.terminal = none)
    (h1 : p.names.lookup `tx = some (.integer tx))
    (h2 : p.names.lookup `num_ranks = some (.integer N))
    (hv : p.names.lookup `barrier_signal = some (.region (barrierView N r))) (σ : DistState) :
    ∃ k, (prog plan N C M r tx).next (.ok p) σ =
      .emitGroup ⟨genAgent r 0 tx, .access .load ⟨.global r, ⟨"barrier_signal"⟩, tx⟩
        (.atomic .sys .acquire), .noValue⟩ [] k ∧
      (∀ cell v, MemCut.loadValue cell = .ok v →
        k [some cell] = .ok (ldNext (Cursor.start (withAcq (p.frame σ) r tx) [sync43] []) v)) ∧
      ∀ cell e, MemCut.loadValue cell = .error e → k [some cell] = .error e := by
  have hag := worker0_agent N C M r tx
  obtain ⟨k, hcut, hkont⟩ := ld_cut (Cursor.start (withAcq (p.frame σ) r tx) [sync43] []) (genArgs N C M r 0 tx).threadAgent
    (genArgs N C M r 0 tx).signalRegion htx
    (by simp [withAcq, Cursor.start, Cursor.frame, List.lookup, ne3, hv])
    (by simp [withAcq, Cursor.start, Cursor.frame, List.lookup, ne1, h1])
    (by simp [withAcq, Cursor.start, Cursor.frame, List.lookup]) (genArgs_agent N C M r 0 tx)
  have hc := eval_cond (withAcq (p.frame σ) r tx) (tx := tx) (N := N)
    (by simp [withAcq, Cursor.frame, List.lookup, ne1, h1])
    (by simp [withAcq, Cursor.frame, List.lookup, ne2, h2])
  have hrun : (Nested.walk (genArgs N C M r 0 tx).worker (genArgs N C M r 0 tx).signalRegion p
      (genLib plan N C M r 0 tx)).run (p.frame σ) = .ok (withAcq (p.frame σ) r tx, [ld42, sync43]) := by
    rw [walk_nested_lib _ (tail_code p ht hsig)]
    rw [ht, hsig, hpend, tail_walk]
    simp only [Walk.seq, Walk.cond, Walk.leaf, wb_none, acq_run, bind, Except.bind]
    rw [hc]
    simp [htx, Nested.check, resume_cut_ld _ _ p hterm hsig, hcut]
  refine ⟨k, ?_, hkont⟩
  rw [prog_next_nested plan N C M r tx (by rw [ht, hsig]; rfl)]
  show ((Nested.walk _ _ p _).run (p.frame σ) >>= fun fr =>
      (Nested.resume p fr.2).cutAfter _ _ fr.1).toOption.getD .finish = _
  rw [hrun]
  rw [genArgs_agent] at hcut
  simp [bind, Except.bind, resume_cut_ld _ _ p hterm hsig, genArgs_agent, hcut, Except.toOption]

/-- **Patched 41, 43.** A thread with `N ≤ tx` skips the load: its next event is the
patched-43 block-barrier arrival (`SyncCut.half` at the even phase `2 * j`, the CTA-scope
release of the signed D8 row) on the `T N`-thread block barrier of its CTA; then the return and the
finish (`SyncFinish`). -/
theorem genK27_cta0_tail_skip (plan : Ops.FillPlan) (N C M r tx j : Nat) (htx : N ≤ tx) (p : Cursor)
    (ht : p.todo = [acq, if41, sync43]) (hsig : p.signals = []) (hpend : p.pending = none)
    (hterm : p.terminal = none)
    (h1 : p.names.lookup `tx = some (.integer tx))
    (h2 : p.names.lookup `num_ranks = some (.integer N))
    (hn : SyncCut.threadsOf p.names = .ok (threadsOf N)) (hk : SyncCut.phaseOf p.names = .ok (2 * j))
    (σ : DistState) : SyncFinish plan N C M r tx j p σ := by
  have hag := worker0_agent N C M r tx
  have hc := eval_cond (withAcq (p.frame σ) r tx) (tx := tx) (N := N)
    (by simp [withAcq, Cursor.frame, List.lookup, ne1, h1])
    (by simp [withAcq, Cursor.frame, List.lookup, ne2, h2])
  have hn1 : SyncCut.threadsOf (withAcq (p.frame σ) r tx).names = .ok (threadsOf N) := by
    simpa [withAcq, Cursor.frame, SyncCut.threadsOf, List.lookup, ne4] using hn
  have hk1 : SyncCut.phaseOf (withAcq (p.frame σ) r tx).names = .ok (2 * j) := by
    simpa [withAcq, Cursor.frame, SyncCut.phaseOf, List.lookup, ne5] using hk
  obtain ⟨k1, h1c, hs⟩ := sync_rest plan N C M r tx j (q := Nested.resume p [sync43])
    (f := withAcq (p.frame σ) r tx) hterm (resume_rest_sync p hsig) hn1 hk1
  have hnot : ¬ tx < N := by omega
  have hrun : (Nested.walk (genArgs N C M r 0 tx).worker (genArgs N C M r 0 tx).signalRegion p
      (genLib plan N C M r 0 tx)).run (p.frame σ) = .ok (withAcq (p.frame σ) r tx, [sync43]) := by
    rw [walk_nested_lib _ (tail_code p ht hsig)]
    rw [ht, hsig, hpend, tail_walk]
    simp only [Walk.seq, Walk.cond, Walk.leaf, wb_none, acq_run, bind, Except.bind]
    rw [hc]
    simp [hnot, Nested.check, h1c]
  refine ⟨k1, ?_, hs⟩
  rw [prog_next_nested plan N C M r tx (by rw [ht, hsig]; rfl)]
  show ((Nested.walk _ _ p _).run (p.frame σ) >>= fun fr =>
      (Nested.resume p fr.2).cutAfter _ _ fr.1).toOption.getD .finish = _
  rw [hrun]
  simp [bind, Except.bind, h1c, Except.toOption]

/-! ## Patched 42's write-back to `barrier_acq[0]`, then patched 43 -/

/-- The write-back statement of patched 42, with the loaded int32 `i`. -/
def wb42 (i : Int) : Statement :=
  .assign (.index `barrier_acq [.atIndex (.integer 0)]) (MemCut.literal i)

theorem wb42_site (signals : List Name) (i : Int) : Cursor.site signals (wb42 i) = Bool.false := by
  unfold wb42 MemCut.literal; split <;> rfl

open private int32 negate binary signed intOf from VeriTile.TileLang.DSL.Expr in
/-- The source literal of a loaded int32 evaluates to that integer. -/
theorem eval_literal (f : Expr.Frame) {i : Int} (hi : -2^31 ≤ i ∧ i < 2^31) :
    Expr.eval f (MemCut.literal i) = .ok (.integer i) := by
  unfold MemCut.literal
  split
  · rename_i h
    simp [Expr.eval, bind, Except.bind, pure, Except.pure]
    rw [if_pos (by omega), max_eq_left h]
  · rename_i h
    have h1 : (-i).toNat - 1 < 2147483648 := by omega
    have h2 : (((-i).toNat - 1 : Nat) : Int) = -i - 1 := by omega
    simp [Expr.eval, negate, int32, binary, signed, intOf, bind, Except.bind, pure, Except.pure, h1,
      h2]
    rw [if_pos ⟨by omega, by omega⟩]
    simp only
    rw [if_neg (by decide), if_pos ⟨by omega, by omega⟩]
    simp only [Except.ok.injEq, Expr.Scalar.integer.injEq]
    omega

open private assign lookupView integer from VeriTile.TileLang.DSL.Expr in
/-- The write-back stores one cell, the thread's own `barrier_acq[0]`, and changes no binding. -/
theorem wb_run (ctx : Worker) (lib : Ops.Library) (g : Expr.Frame) {r tx : Nat} {i : Int}
    (hi : -2^31 ≤ i ∧ i < 2^31) (h : g.names.lookup `barrier_acq = some (.region (acqView r tx))) :
    ∃ c, (stmtFx ctx (wb42 i) lib).run g =
      .ok {g with memory := g.memory.putCell (acqView r tx).base c} := by
  simp [wb42, stmtFx, stepFx, Expr.step, eval_literal g hi, assign, lookupView, h,
    Expr.subscripts, Expr.eval, integer, acqView, Expr.Region.select, bind, Except.bind, pure,
    Except.pure]

/-- **Patched 42's write-back, then patched 43.** At the continuation of the patched-42 load
(`ldNext`) with the loaded int32 `i`, the segment stores into the thread's own `barrier_acq[0]`
cell and changes no binding, and the next event is the patched-43 block-barrier arrival
(`SyncCut.half` at the even phase `2 j`) on the `T N`-thread barrier of the thread's CTA, then the
return and the finish (`SyncFinish`). -/
theorem genK27_cta0_wb_sync (plan : Ops.FillPlan) (N C M r tx j : Nat) (g : Expr.Frame) {i : Int}
    (hi : -2^31 ≤ i ∧ i < 2^31)
    (h3 : g.names.lookup `barrier_acq = some (.region (acqView r tx)))
    (hn : SyncCut.threadsOf g.names = .ok (threadsOf N)) (hk : SyncCut.phaseOf g.names = .ok (2 * j))
    (σ : DistState) :
    (∃ c, (ldNext (Cursor.start g [sync43] []) (MemCut.literal i)).after (genArgs N C M r 0 tx).worker
        σ (genLib plan N C M r 0 tx) =
      .ok {(ldNext (Cursor.start g [sync43] []) (MemCut.literal i)).frame σ with
        memory := σ.putCell (acqView r tx).base c}) ∧
    SyncFinish plan N C M r tx j (ldNext (Cursor.start g [sync43] []) (MemCut.literal i)) σ := by
  have hag := worker0_agent N C M r tx
  have hsync : Cursor.site [] sync43 = Bool.true := rfl
  have hcode : (ldNext (Cursor.start g [sync43] []) (MemCut.literal i)).code = [wb42 i] := by
    simp only [Cursor.code, ldNext, Cursor.start]
    rw [show Statement.assign _ (MemCut.literal i) = wb42 i from rfl]
    simp [List.takeWhile, wb42_site, hsync]
  have hrest : (ldNext (Cursor.start g [sync43] []) (MemCut.literal i)).rest =
      Cursor.syncThreads :: [] := by
    simp only [Cursor.rest, ldNext, Cursor.start]
    rw [show Statement.assign _ (MemCut.literal i) = wb42 i from rfl]
    simp [List.dropWhile, wb42_site, hsync]; rfl
  have hnest0 : Macro.anyNestedList (Cursor.site []) [wb42 i] = Bool.false := by
    show (Macro.anyNested (Cursor.site []) (wb42 i) || Bool.false) = Bool.false
    rw [show Macro.anyNested (Cursor.site []) (wb42 i) = Cursor.site [] (wb42 i) from rfl,
      wb42_site]
    rfl
  have hnest : Macro.anyNestedList (Cursor.site (ldNext (Cursor.start g [sync43] [])
      (MemCut.literal i)).signals) (ldNext (Cursor.start g [sync43] []) (MemCut.literal i)).code =
        Bool.false := by
    rw [hcode]; exact hnest0
  obtain ⟨c, hc⟩ := wb_run (genArgs N C M r 0 tx).worker (genLib plan N C M r 0 tx)
    ((ldNext (Cursor.start g [sync43] []) (MemCut.literal i)).frame σ) hi
    (by simpa [ldNext, Cursor.start, Cursor.frame] using h3)
  have hafter : (ldNext (Cursor.start g [sync43] []) (MemCut.literal i)).after
      (genArgs N C M r 0 tx).worker σ (genLib plan N C M r 0 tx) =
      .ok {(ldNext (Cursor.start g [sync43] []) (MemCut.literal i)).frame σ with
        memory := σ.putCell (acqView r tx).base c} := by
    have hl : (ldNext (Cursor.start g [sync43] []) (MemCut.literal i)).localPrefix = .ok [wb42 i] := by
      simp only [Cursor.localPrefix, hcode]
      rw [show (ldNext (Cursor.start g [sync43] []) (MemCut.literal i)).signals = [] from rfl,
        hnest0]
      rfl
    simp only [ldNext, Cursor.start, Cursor.frame] at hc
    simp only [Cursor.after, Cursor.effect, hl]
    simp [ldNext, Cursor.start, Cursor.frame, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx, bind,
      Except.bind, hc]
  refine ⟨⟨c, hafter⟩, ?_⟩
  obtain ⟨k1, h1c, hs⟩ := sync_rest plan N C M r tx j
    (q := ldNext (Cursor.start g [sync43] []) (MemCut.literal i))
    (f := {(ldNext (Cursor.start g [sync43] []) (MemCut.literal i)).frame σ with
      memory := σ.putCell (acqView r tx).base c}) rfl hrest
    (by simpa [ldNext, Cursor.start, Cursor.frame] using hn)
    (by simpa [ldNext, Cursor.start, Cursor.frame] using hk)
  refine ⟨k1, ?_, hs⟩
  unfold prog
  rw [unroll_next_eq_lib _ _ _ hnest]
  simp [Cursor.program, hafter, bind, Except.bind, h1c, Except.toOption]

/-- A load result is the source literal of an int32: an `.int` cell in range, or (#2804 F1c) a
counting-view `.nat` cell below `2^32` read back as the int32 of its 32 bits. -/
theorem loadValue_int32 {cell : VeriTile.Triton.MemCell} {v : Value}
    (h : MemCut.loadValue cell = .ok v) : ∃ i : Int, (-2^31 ≤ i ∧ i < 2^31) ∧ v = MemCut.literal i := by
  unfold MemCut.loadValue at h
  repeat' split at h
  all_goals first
    | (cases h; exact ⟨_, ‹_›, rfl⟩)
    | (cases h; exact ⟨_, ⟨le_trans (by norm_num) (BitVec.le_toInt _),
        lt_of_lt_of_le BitVec.toInt_lt (by norm_num)⟩, rfl⟩)
    | cases h

/-- **Patched 42 to the finish.** At the continuation of a patched-42 load whose cell holds an
int32 (`MemCut.loadValue`), the segment stores the thread's own `barrier_acq[0]` and changes no
binding, then patched 43 and the finish. -/
theorem genK27_cta0_ld_finish (plan : Ops.FillPlan) (N C M r tx j : Nat) (q : Cursor) (σ : DistState)
    (hn : SyncCut.threadsOf q.names = .ok (threadsOf N)) (hk : SyncCut.phaseOf q.names = .ok (2 * j))
    (cell : VeriTile.Triton.MemCell) {v : Value} (hv : MemCut.loadValue cell = .ok v)
    (σ' : DistState) :
    (∃ c, (ldNext (Cursor.start (withAcq (q.frame σ) r tx) [sync43] []) v).after
        (genArgs N C M r 0 tx).worker σ' (genLib plan N C M r 0 tx) =
      .ok {(ldNext (Cursor.start (withAcq (q.frame σ) r tx) [sync43] []) v).frame σ' with
        memory := σ'.putCell (acqView r tx).base c}) ∧
    SyncFinish plan N C M r tx j (ldNext (Cursor.start (withAcq (q.frame σ) r tx) [sync43] []) v) σ' := by
  obtain ⟨i, hi, rfl⟩ := loadValue_int32 hv
  exact genK27_cta0_wb_sync plan N C M r tx j _ hi (by simp [withAcq, Cursor.frame])
    (by simpa [withAcq, Cursor.frame, SyncCut.threadsOf, List.lookup, ne4] using hn)
    (by simpa [withAcq, Cursor.frame, SyncCut.phaseOf, List.lookup, ne5] using hk) σ'

/-! ## `DC:39` chained to patched 41–43 -/

private theorem nb1 : (`tx == BlocksCut.phaseName `barrier_signal) = Bool.false := by decide
private theorem nb2 : (`num_ranks == BlocksCut.phaseName `barrier_signal) = Bool.false := by decide
private theorem nb3 : (`barrier_signal == BlocksCut.phaseName `barrier_signal) = Bool.false := by
  decide
private theorem nb4 : (SyncCut.threadsName == BlocksCut.phaseName `barrier_signal) = Bool.false := by
  decide
private theorem nb5 : (SyncCut.phaseName == BlocksCut.phaseName `barrier_signal) = Bool.false := by
  decide

private theorem nw1 : (`tx == BlocksCut.wordsName `barrier_signal) = Bool.false := by decide
private theorem nw2 : (`num_ranks == BlocksCut.wordsName `barrier_signal) = Bool.false := by decide
private theorem nw3 : (`barrier_signal == BlocksCut.wordsName `barrier_signal) = Bool.false := by
  decide
private theorem nw4 : (SyncCut.threadsName == BlocksCut.wordsName `barrier_signal) = Bool.false := by
  decide
private theorem nw5 : (SyncCut.phaseName == BlocksCut.wordsName `barrier_signal) = Bool.false := by
  decide

private theorem nwc : (BlocksCut.countName `barrier_signal == BlocksCut.wordsName `barrier_signal) =
    Bool.false := by decide
private theorem nwk : (BlocksCut.keyName `barrier_signal == BlocksCut.wordsName `barrier_signal) =
    Bool.false := by decide
private theorem nwr1 : (Name.mkSimple "channel_start_offset" == BlocksCut.wordsName `barrier_signal) =
    Bool.false := by decide
private theorem nwr2 : (Name.mkSimple "channel_end_offset" == BlocksCut.wordsName `barrier_signal) =
    Bool.false := by decide
private theorem nwr3 : (Name.mkSimple "channel_head_idx" == BlocksCut.wordsName `barrier_signal) =
    Bool.false := by decide
private theorem nwr4 : (Name.mkSimple "channel_tail_idx" == BlocksCut.wordsName `barrier_signal) =
    Bool.false := by decide

/-- At the `DC:39` return cursor: either the patched-42 load (`tx < N`), its write-back and
patched 43, or patched 43 directly (`N ≤ tx`); each ends in the thread's finish. -/
def TailP (plan : Ops.FillPlan) (N C M r tx j : Nat) (p4 : Cursor) : Prop :=
  p4.todo = [acq, if41, sync43] ∧ p4.signals = [] ∧
    p4.pending = none ∧ ∀ σ2,
    (tx < N → ∃ k, (prog plan N C M r tx).next (.ok p4) σ2 =
        .emitGroup ⟨genAgent r 0 tx, .access .load ⟨.global r, ⟨"barrier_signal"⟩, tx⟩
          (.atomic .sys .acquire), .noValue⟩ [] k ∧
      (∀ cell v, MemCut.loadValue cell = .ok v →
        k [some cell] = .ok (ldNext (Cursor.start (withAcq (p4.frame σ2) r tx) [sync43] []) v) ∧
        ∀ σ3, SyncFinish plan N C M r tx j
          (ldNext (Cursor.start (withAcq (p4.frame σ2) r tx) [sync43] []) v) σ3) ∧
      (∀ cell e, MemCut.loadValue cell = .error e → k [some cell] = .error e)) ∧
    (N ≤ tx → SyncFinish plan N C M r tx j p4 σ2)

/-- From a `DC:39` cursor, once the two clears have run (`after` gives the frame `f`)
(restated for #2804 F21): the DL-140 word release alone if `tx < N` (`RelThen`), the release
arrival alone and the return at `2 * (threadsOf N * N)` (`ArrRound`), then `TailP` at the return
cursor. -/
def Dc39Tail (plan : Ops.FillPlan) (N C M r tx j : Nat) (p2 : Cursor) (σ : DistState) : Prop :=
  RelThen plan N C M r tx (ArrRound plan N C M r tx (TailP plan N C M r tx j)) p2 σ

/-- **`DC:39`, then patched 41–43** (restated for #2804 F21). From a `DC:39` cursor that
binds `tx`, `num_ranks = N`, the block thread count `T N`, block-barrier phase `2 j` and no
word release of the round yet, once the two clears have run: the DL-140 word release alone if
`tx < N`, the release arrival alone, the return at `2 * (threadsOf N * N)`, and then, at the return
cursor, the patched-42 load of `barrier_signal[tx]` if `tx < N` (its continuation assigns the
loaded value to `barrier_acq[0]`), or else the patched-43 block-barrier arrival, and in both
cases patched 43's return and the finish. The return cursor's bindings are no longer premises:
the round adds only its words and phase bindings (`rendezvous_round_names`). -/
theorem genK27_cta0_dc39_tail (plan : Ops.FillPlan) (N C M r tx j : Nat) (hr : r < N)
    (p2 : Cursor) (ht : p2.todo = k27ClearTail) (hsig : p2.signals = []) (hpend : p2.pending = none)
    (hterm : p2.terminal = none)
    (hv : p2.names.lookup `barrier_signal = some (.region (barrierView N r)))
    (hkey : BlocksCut.natOf p2.names (BlocksCut.keyName `barrier_signal) "key" = .ok 0)
    (hc : BlocksCut.countOf p2.names `barrier_signal = .ok (threadsOf N * N))
    (hph : BlocksCut.phaseOf p2.names `barrier_signal = .ok 2)
    (hw : BlocksCut.wordsOf p2.names `barrier_signal = 0)
    (h1 : p2.names.lookup `tx = some (.integer tx))
    (h2 : p2.names.lookup `num_ranks = some (.integer N))
    (hn : SyncCut.threadsOf p2.names = .ok (threadsOf N)) (hk : SyncCut.phaseOf p2.names = .ok (2 * j))
    (σ : DistState) (f : Expr.Frame)
    (hf : p2.after (genArgs N C M r 0 tx).worker σ (genLib plan N C M r 0 tx) = .ok f) :
    Dc39Tail plan N C M r tx j p2 σ := by
  refine RelThen.mono (fun q σ1 h => ArrRound.mono (fun p4 hp => ?_) h)
    (genK27_cta0_dc39 plan N C M r tx hr p2 ht hsig hpend hterm hv hkey hc hph hw σ f hf)
  obtain ⟨ht4, hsig4, hpend4, hterm4, hn4⟩ := hp
  replace ht4 : p4.todo = [acq, if41, sync43] := ht4
  have l1 : p4.names.lookup `tx = some (.integer tx) := by
    rw [hn4]; simp [List.lookup, nb1, nw1, lookup_wordsPre nw1, h1]
  have l2 : p4.names.lookup `num_ranks = some (.integer N) := by
    rw [hn4]; simp [List.lookup, nb2, nw2, lookup_wordsPre nw2, h2]
  have l3 : p4.names.lookup `barrier_signal = some (.region (barrierView N r)) := by
    rw [hn4]; simp [List.lookup, nb3, nw3, lookup_wordsPre nw3, hv]
  have l4 : SyncCut.threadsOf p4.names = .ok (threadsOf N) := by
    rw [hn4]; simpa [SyncCut.threadsOf, List.lookup, nb4, nw4, lookup_wordsPre nw4] using hn
  have l5 : SyncCut.phaseOf p4.names = .ok (2 * j) := by
    rw [hn4]; simpa [SyncCut.phaseOf, List.lookup, nb5, nw5, lookup_wordsPre nw5] using hk
  refine ⟨ht4, hsig4, hpend4,
    fun σ2 => ⟨fun htx => ?_,
    fun htx => genK27_cta0_tail_skip plan N C M r tx j htx p4 ht4 hsig4 hpend4 hterm4 l1 l2 l4 l5 σ2⟩⟩
  obtain ⟨k, e, hk', herr⟩ := genK27_cta0_tail_ld plan N C M r tx htx p4 ht4 hsig4 hpend4 hterm4 l1 l2 l3 σ2
  exact ⟨k, e, fun cell v hv => ⟨hk' cell v hv,
    fun σ3 => (genK27_cta0_ld_finish plan N C M r tx j p4 σ2 l4 l5 cell hv σ3).2⟩, herr⟩

/-- UNSIGNED, CANDIDATE. **CTA 0 on `genK27Launch`, from the start to the finish.** Every thread
`tx < T N` of CTA `0` of rank `r < N` starts at its start cursor and issues the `DC:36` arrival
and return. Once its two clears have run (the DL-130 fill premise), it runs `Dc39Tail` at
block-barrier phase `0`: `DC:39` (word release if `tx < N`, release arrival, return at
`2 (T N * N)`), then the patched-42 acquire load of `barrier_signal[tx]` if `tx < N` (and its
write-back to `barrier_acq[0]` when the loaded cell is an int32), patched 43's arrival and
return on the `T N`-thread barrier of its CTA, and the finish. -/
theorem genK27_cta0_finish (plan : Ops.FillPlan) (env : Dist.Launch Unit) {σ₀ : DistState}
    {N C M r tx : Nat} (hr : r < N) (hN : 32 * N < int32Limit) (hC : C + 1 < int32Limit)
    (htx : tx < threadsOf N) (hσ : σ₀.numRanks = N) (hcount : threadsOf N * N < 2 ^ 31)
    (hM : M < 2 ^ 31) (hck : K27Check N C M) :
    (genK27Launch plan env σ₀ N C M).start (genAgent r 0 tx) =
        some (.ok (Cursor.start (frameW N C M r 0 tx σ₀) (genBodyW N C M tx) [])) ∧
    (genK27Launch plan env σ₀ N C M).program (genAgent r 0 tx) = prog plan N C M r tx ∧
    ∀ σ, ∃ k1, (prog plan N C M r tx).next
        (.ok (Cursor.start (frameW N C M r 0 tx σ₀) (genBodyW N C M tx) [])) σ =
      .emitGroup ⟨genAgent r 0 tx, .bump ⟨BlocksCut.counter 0, .add, 1, .plain⟩, .noValue⟩ [] k1 ∧
    ∀ vs, ∃ p1, k1 vs = .ok p1 ∧ ∀ σ1, ∃ k2, (prog plan N C M r tx).next (.ok p1) σ1 =
        .emitGroup ⟨genAgent r 0 tx, .wait (BlocksCut.counter 0) .ge (threadsOf N * N) .plain,
          .noValue⟩ [] k2 ∧
      ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ ∀ σ2 f,
        p2.after (genArgs N C M r 0 tx).worker σ2 (genLib plan N C M r 0 tx) = .ok f →
        Dc39Tail plan N C M r tx 0 p2 σ2 := by
  have hs := genK27_start plan env (M := M) hck hr hN hC (Nat.zero_le C) htx hσ
  have hp := genK27_program plan env σ₀ (M := M) hr (Nat.zero_le C) htx
  unfold int32Limit at hN hC
  have ht : tx < 2 ^ 31 := by unfold threadsOf at htx; omega
  refine ⟨hs, hp, fun σ => ?_⟩
  obtain ⟨k1, e1, h1⟩ := genK27_cta0_dc36 plan (C := C) (M := M) (tx := tx) hr hcount hN (by omega) hM ht σ σ₀
  refine ⟨k1, e1, fun vs => ?_⟩
  obtain ⟨p1, hp1, -, -, h2⟩ := h1 vs
  refine ⟨p1, hp1, fun σ1 => ?_⟩
  obtain ⟨k2, e2, h3⟩ := h2 σ1
  refine ⟨k2, e2, fun ws => ?_⟩
  obtain ⟨p2, hp2, ht2, hsig, hpend, hterm, hn⟩ := h3 ws
  refine ⟨p2, hp2, fun σ2 f hf => ?_⟩
  have hN0 : 0 < N := by omega
  have hpos : 0 < threadsOf N * N := Nat.mul_pos (by unfold threadsOf; omega) hN0
  have hTN : ((threadsOf N * N : Nat) : Int).toNat = threadsOf N * N := Int.toNat_natCast _
  have hI1 : (0 : Int) ≤ (threadsOf N : Int) * (N : Int) := by positivity
  have hI2 : ((threadsOf N : Int) * (N : Int)).toNat = threadsOf N * N := by
    rw [← Int.natCast_mul, Int.toNat_natCast]
  have hT0 : (0 : Int) ≤ (threadsOf N : Int) := by positivity
  have hTpos : 0 < threadsOf N := by unfold threadsOf; omega
  exact genK27_cta0_dc39_tail plan N C M r tx 0 hr p2 ht2 hsig hpend hterm
    (by rw [hn]; simp +decide [frame1, frameW, bindW, WarpShuffle.bindings, frame0, tensors, List.lookup, name_beq])
    (by rw [hn]; simp +decide [BlocksCut.natOf, frame1, List.lookup, name_beq])
    (by rw [hn]; simp +decide [BlocksCut.countOf, BlocksCut.natOf, frame1, hpos, hTN, hI1, hI2,
      List.lookup, name_beq, bind, Except.bind, pure, Except.pure])
    (by rw [hn]; simp +decide [BlocksCut.phaseOf, List.lookup, name_beq])
    (by rw [hn]; simp +decide [BlocksCut.wordsOf, List.lookup, name_beq])
    (by rw [hn]; simp +decide [frame1, frameW, bindW, WarpShuffle.bindings, frame0, tensors, List.lookup, name_beq])
    (by rw [hn]; simp +decide [frame1, frameW, bindW, WarpShuffle.bindings, frame0, tensors, List.lookup, name_beq])
    (by rw [hn]; simp +decide [SyncCut.threadsOf, frame1, List.lookup, name_beq, hT0, hTpos,
      bind, Except.bind, pure, Except.pure])
    (by rw [hn]; simp +decide [SyncCut.phaseOf, frame1, frameW, bindW, WarpShuffle.bindings, frame0, tensors, List.lookup, name_beq])
    σ2 f hf



/-! ## Round 5: `rosters`, the trace half (under the named premise `K27Roster`) -/

section Own
variable (N r tx : Nat)

/-- The events of thread `tx` of CTA `0` on rank `r`, in program order (`genK27_cta0_finish`). -/
def eArr : Emission := ⟨genAgent r 0 tx, .bump ⟨BlocksCut.counter 0, .add, 1, .plain⟩, .noValue⟩
def eWait1 : Emission :=
  ⟨genAgent r 0 tx, .wait (BlocksCut.counter 0) .ge (threadsOf N * N) .plain, .noValue⟩
def xRel : Emission :=
  ⟨genAgent r 0 tx, BlocksCut.wordRelease (barrierView N r).base 1 r tx, .noValue⟩
def eRel : Emission :=
  ⟨genAgent r 0 tx, .bump ⟨BlocksCut.counter 0, .add, 1, .atomic .sys .release⟩, .noValue⟩
def eWait2 : Emission :=
  ⟨genAgent r 0 tx, .wait (BlocksCut.counter 0) .ge (2 * (threadsOf N * N)) .plain, .noValue⟩
def eLd : Emission :=
  ⟨genAgent r 0 tx, .access .load ⟨.global r, ⟨"barrier_signal"⟩, tx⟩ (.atomic .sys .acquire),
    .noValue⟩
def eSync (m : Nat) : Emission := ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ (threadsOf N) m, .noValue⟩

/-- The whole own trace of a CTA-0 thread, from its start to its finish. -/
def ownTrace : Trace :=
  ([eArr r tx, eWait1 N r tx] ++ (if tx < N then [xRel N r tx] else []) ++
    [eRel r tx, eWait2 N r tx] ++ (if tx < N then [eLd r tx] else []) ++
    [eSync N r tx 0, eSync N r tx 1]).map fun x => (x.actor, x.event)

end Own

/-- UNSIGNED, CANDIDATE PREMISE (named, not proved; `env.roster`, modeled on `K24Roster`). The
rendezvous counter of key `0` has the `T N * N` CTA-0 threads as its roster, and the block phase
object of CTA `0` of each rank has its `T N` threads, starting at `0`. -/
def K27Roster {P : Type} (N : Nat) (l : Launch P) : Prop :=
  (∃ L, l.roster (BlocksCut.counter 0) = some L ∧ L.Nodup ∧ L.length = threadsOf N * N ∧
    ∀ r tx, r < N → tx < threadsOf N → genAgent r 0 tx ∈ L) ∧
  ∀ r, r < N → ∃ L, l.roster (SyncCut.phaseObject ⟨r, [0]⟩ (threadsOf N)) = some L ∧ L.Nodup ∧
    L.length = threadsOf N ∧ l.initialCount (SyncCut.phaseObject ⟨r, [0]⟩ (threadsOf N)) = 0 ∧
    ∀ tx, tx < threadsOf N → genAgent r 0 tx ∈ L

/-- UNSIGNED, CANDIDATE PREMISE (named, not proved): the rendezvous counter of key `0` starts at
`0` (the generated launch takes it from the environment), as `K24CounterInit`. -/
def K27CounterInit {P : Type} (l : Launch P) : Prop := l.initialCount (BlocksCut.counter 0) = 0

/-- UNSIGNED, CANDIDATE. **A CTA-0 thread's own trace keeps the roster discipline**, under
`K27Roster` and `K27CounterInit`. -/
theorem own_disc {P : Type} {l : Launch P} {N r tx : Nat} (hr : r < N) (htx : tx < threadsOf N)
    (hro : K27Roster N l) (hinit : K27CounterInit l) :
    RosterDiscipline l (ownTrace N r tx) := by
  obtain ⟨⟨L0, h0, l0, n0, m0⟩, hph⟩ := hro
  obtain ⟨L1, h1, l1, n1, i1, m1⟩ := hph r hr
  have a0 := m0 r tx hr htx
  have a1 := m1 tx htx
  unfold K27CounterInit at hinit
  unfold ownTrace
  by_cases htn : tx < N
  all_goals
    simp only [htn, if_true, if_false, List.map, List.cons_append, List.nil_append,
      List.append_nil]
    apply RosterDiscipline.of_entries
    intro i hi c hc
    simp at hi
    interval_cases i
  all_goals
    simp [eArr, eWait1, eRel, xRel, eWait2, eLd, eSync, SyncCut.half, BlocksCut.wordRelease,
      Event.bump?, Trace.arrivals]
  all_goals
    intros
    subst_vars
    simp_all [BlocksCut.counter, SyncCut.phaseObject, Counter.IsBarrier]

/-- UNSIGNED, CANDIDATE. **`rosters` from the own traces.** Under `K27Roster` and
`K27CounterInit`, a trace keeps the roster discipline once every entry is a CTA-0 thread's and
each CTA-0 thread's entries are a prefix of its own trace. For a run of `genK27Launch`, that
last fact is the run invariant (the K24 `OInv` analogue), which is not proved here. -/
theorem genK27_rosters_of_own {P : Type} {l : Launch P} {N : Nat} (hro : K27Roster N l)
    (hinit : K27CounterInit l) {tr : Trace}
    (hown : ∀ r tx, r < N → tx < threadsOf N →
      tr.filter (fun y => decide (y.1 = genAgent r 0 tx)) <+: ownTrace N r tx)
    (hall : ∀ y ∈ tr, ∃ r tx, r < N ∧ tx < threadsOf N ∧ y.1 = genAgent r 0 tx) :
    RosterDiscipline l tr := by
  apply RosterDiscipline.of_actors
  intro x
  by_cases hx : ∃ r tx, r < N ∧ tx < threadsOf N ∧ x = genAgent r 0 tx
  · obtain ⟨r, tx, hr, htx, rfl⟩ := hx
    exact (own_disc hr htx hro hinit).of_prefix (hown r tx hr htx)
  · have hnil : tr.filter (fun y => decide (y.1 = x)) = [] :=
      List.filter_eq_nil_iff.2 fun y hy => by
        obtain ⟨r, tx, hr, htx, he⟩ := hall y hy
        simp only [decide_eq_true_eq]
        intro hyx
        exact hx ⟨r, tx, hr, htx, by rw [← hyx]; exact he⟩
    rw [hnil]
    exact RosterDiscipline.of_quiet (by simp)


/-! ## Round 6: the run invariant and `rosters` (K24 round 10/11 ported onto CTA 0)

`StageE` (the stages of a CTA-0 thread with their depth, built from `genK27_cta0_finish`),
`stageE_next`, `stageE_fire`, `grp`, `ownL`, `EInv` (nothing pending, only generated threads hold
a cursor, the scan threads never leave their start cursor), `OInv` (each CTA-0 thread's entries
of the trace are its own trace up to its depth, and every entry is a CTA-0 thread's),
`oinv_step`, `genK27_run_oinv` and **`genK27_rosters`**. -/

/-- A thread `tx < N` issues its word release at depth 5 and its release arrival at depth 7;
other threads issue the release arrival at depth 5. -/
def rd (N tx : Nat) : Nat := if tx < N then 7 else 5

/-- The depth of the patched-43 arrival. -/
def sd (N tx : Nat) : Nat := if tx < N then 13 else 9

section StagesK27
variable (plan : Ops.FillPlan) (N C M r tx : Nat)

def FinS (q : Cursor) : Prop := q.todo = [] ∧ q.pending = none ∧ q.terminal = none ∧
  ∀ σ, (prog plan N C M r tx).next (.ok q) σ = .finish
def SR2 (k : List (Option VeriTile.Triton.MemCell) → Except String Cursor) : Prop :=
  ∀ ws, ∃ p, k ws = .ok p ∧ FinS plan N C M r tx p
def SR1 (q : Cursor) : Prop := ∀ σ, ∃ k, (prog plan N C M r tx).next (.ok q) σ =
  .emitGroup (eSync N r tx (2 * 0 + 1)) [] k ∧ SR2 plan N C M r tx k
def SF (q : Cursor) : Prop := ∀ σ, SyncFinish plan N C M r tx 0 q σ
def LdK (k : List (Option VeriTile.Triton.MemCell) → Except String Cursor) : Prop :=
  (∀ cell w, MemCut.loadValue cell = .ok w → ∃ q, k [some cell] = .ok q ∧ SF plan N C M r tx q) ∧
  ∀ cell e, MemCut.loadValue cell = .error e → k [some cell] = .error e
def K3 (k : List (Option VeriTile.Triton.MemCell) → Except String Cursor) : Prop :=
  ∀ ws, ∃ p, k ws = .ok p ∧ TailP plan N C M r tx 0 p
def Q3 (q : Cursor) : Prop := ∀ σ, ∃ k, (prog plan N C M r tx).next (.ok q) σ =
  .emitGroup (eWait2 N r tx) [] k ∧ K3 plan N C M r tx k
def K2' (k : List (Option VeriTile.Triton.MemCell) → Except String Cursor) : Prop :=
  ∀ vs, ∃ p, k vs = .ok p ∧ Q3 plan N C M r tx p
def QA (q : Cursor) : Prop := ∀ σ, ArrRound plan N C M r tx (TailP plan N C M r tx 0) q σ
def KW (k : List (Option VeriTile.Triton.MemCell) → Except String Cursor) : Prop :=
  ∀ vs, ∃ p, k vs = .ok p ∧ QA plan N C M r tx p
/-- `DC:37`: the clears either fail (the thread finishes) or run, and `Dc39Tail` follows. -/
def Q2 (q : Cursor) : Prop := ∀ σ, (prog plan N C M r tx).next (.ok q) σ = .finish ∨
  Dc39Tail plan N C M r tx 0 q σ
def K2 (k : List (Option VeriTile.Triton.MemCell) → Except String Cursor) : Prop :=
  ∀ ws, ∃ p, k ws = .ok p ∧ Q2 plan N C M r tx p
def Q1 (q : Cursor) : Prop := ∀ σ, ∃ k, (prog plan N C M r tx).next (.ok q) σ =
  .emitGroup (eWait1 N r tx) [] k ∧ K2 plan N C M r tx k
def K1 (k : List (Option VeriTile.Triton.MemCell) → Except String Cursor) : Prop :=
  ∀ vs, ∃ p, k vs = .ok p ∧ Q1 plan N C M r tx p

/-- **The stages of a CTA-0 thread with their depth** (the number of its own steps before
it), with the error state of a load whose cell is not an int32. -/
inductive StageE (σ₀ : DistState) : VeriTile.Dist.Cursor (Except String Cursor) → Nat → Prop
  | start : StageE σ₀ (.ready (.ok (Cursor.start (frameW N C M r 0 tx σ₀) (genBodyW N C M tx) []))) 0
  | arr {k} : K1 plan N C M r tx k → StageE σ₀ (.waiting (eArr r tx) [] k) 1
  | q1 {q} : Q1 plan N C M r tx q → StageE σ₀ (.ready (.ok q)) 2
  | wait1 {k} : K2 plan N C M r tx k → StageE σ₀ (.waiting (eWait1 N r tx) [] k) 3
  | q2 {q} : Q2 plan N C M r tx q → StageE σ₀ (.ready (.ok q)) 4
  | wrel {k} : tx < N → KW plan N C M r tx k → StageE σ₀ (.waiting (xRel N r tx) [] k) 5
  | qa {q} : tx < N → QA plan N C M r tx q → StageE σ₀ (.ready (.ok q)) 6
  | rel {k} : K2' plan N C M r tx k → StageE σ₀ (.waiting (eRel r tx) [] k) (rd N tx)
  | q3 {q} : Q3 plan N C M r tx q → StageE σ₀ (.ready (.ok q)) (rd N tx + 1)
  | wait2 {k} : K3 plan N C M r tx k → StageE σ₀ (.waiting (eWait2 N r tx) [] k) (rd N tx + 2)
  | q4 {q} : TailP plan N C M r tx 0 q → StageE σ₀ (.ready (.ok q)) (rd N tx + 3)
  | ld {k} : tx < N → LdK plan N C M r tx k → StageE σ₀ (.waiting (eLd r tx) [] k) (rd N tx + 4)
  | sf {q} : tx < N → SF plan N C M r tx q → StageE σ₀ (.ready (.ok q)) (rd N tx + 5)
  | sync0 {k} : SyncRest plan N C M r tx 0 k →
      StageE σ₀ (.waiting (eSync N r tx (2 * 0)) [] k) (sd N tx)
  | sr1 {q} : SR1 plan N C M r tx q → StageE σ₀ (.ready (.ok q)) (sd N tx + 1)
  | sync1 {k} : SR2 plan N C M r tx k →
      StageE σ₀ (.waiting (eSync N r tx (2 * 0 + 1)) [] k) (sd N tx + 2)
  | fin {q} : FinS plan N C M r tx q → StageE σ₀ (.ready (.ok q)) (sd N tx + 3)
  | err {e n} : StageE σ₀ (.ready (.error e)) n

end StagesK27

/-- UNSIGNED, CANDIDATE. **The start stage of a CTA-0 thread**, from `genK27_cta0_finish`'s
chain: the `DC:36` arrival, its return, and at the `DC:37` cursor either the clears fail (the
thread finishes) or `Dc39Tail` follows. -/
theorem genK27_cta0_k1 (plan : Ops.FillPlan) {σ₀ : DistState}
    {N C M r tx : Nat} (hr : r < N) (hN : 32 * N < int32Limit) (hC : C + 1 < int32Limit)
    (htx : tx < threadsOf N) (hcount : threadsOf N * N < 2 ^ 31) (hM : M < 2 ^ 31)
    (σ : DistState) :
    ∃ k, (prog plan N C M r tx).next
      (.ok (Cursor.start (frameW N C M r 0 tx σ₀) (genBodyW N C M tx) [])) σ =
        .emitGroup (eArr r tx) [] k ∧ K1 plan N C M r tx k := by
  unfold int32Limit at hN hC
  have ht : tx < 2 ^ 31 := by unfold threadsOf at htx; omega
  obtain ⟨k1, e1, h1⟩ := genK27_cta0_dc36 plan (C := C) (M := M) (tx := tx) hr hcount hN (by omega) hM ht σ σ₀
  refine ⟨k1, e1, fun vs => ?_⟩
  obtain ⟨p1, hp1, -, -, h2⟩ := h1 vs
  refine ⟨p1, hp1, fun σ1 => ?_⟩
  obtain ⟨k2, e2, h3⟩ := h2 σ1
  refine ⟨k2, e2, fun ws => ?_⟩
  obtain ⟨p2, hp2, ht2, hsig, hpend, hterm, hn⟩ := h3 ws
  refine ⟨p2, hp2, fun σ2 => ?_⟩
  cases hf : p2.after (genArgs N C M r 0 tx).worker σ2 (genLib plan N C M r 0 tx) with
  | error e =>
    left
    have hcode : Macro.anyNestedList (Cursor.site p2.signals) p2.code = Bool.false := by
      simp only [Cursor.code, ht2, hsig]; rfl
    unfold prog
    rw [unroll_next_eq_lib _ _ _ hcode]
    simp [Cursor.program, hf, bind, Except.bind, Except.toOption]
  | ok f =>
  right
  have hN0 : 0 < N := by omega
  have hpos : 0 < threadsOf N * N := Nat.mul_pos (by unfold threadsOf; omega) hN0
  have hTN : ((threadsOf N * N : Nat) : Int).toNat = threadsOf N * N := Int.toNat_natCast _
  have hI1 : (0 : Int) ≤ (threadsOf N : Int) * (N : Int) := by positivity
  have hI2 : ((threadsOf N : Int) * (N : Int)).toNat = threadsOf N * N := by
    rw [← Int.natCast_mul, Int.toNat_natCast]
  have hT0 : (0 : Int) ≤ (threadsOf N : Int) := by positivity
  have hTpos : 0 < threadsOf N := by unfold threadsOf; omega
  exact genK27_cta0_dc39_tail plan N C M r tx 0 hr p2 ht2 hsig hpend hterm
    (by rw [hn]; simp +decide [frame1, frameW, bindW, WarpShuffle.bindings, frame0, tensors, List.lookup, name_beq])
    (by rw [hn]; simp +decide [BlocksCut.natOf, frame1, List.lookup, name_beq])
    (by rw [hn]; simp +decide [BlocksCut.countOf, BlocksCut.natOf, frame1, hpos, hTN, hI1, hI2,
      List.lookup, name_beq, bind, Except.bind, pure, Except.pure])
    (by rw [hn]; simp +decide [BlocksCut.phaseOf, List.lookup, name_beq])
    (by rw [hn]; simp +decide [BlocksCut.wordsOf, List.lookup, name_beq])
    (by rw [hn]; simp +decide [frame1, frameW, bindW, WarpShuffle.bindings, frame0, tensors, List.lookup, name_beq])
    (by rw [hn]; simp +decide [frame1, frameW, bindW, WarpShuffle.bindings, frame0, tensors, List.lookup, name_beq])
    (by rw [hn]; simp +decide [SyncCut.threadsOf, frame1, List.lookup, name_beq, hT0, hTpos,
      bind, Except.bind, pure, Except.pure])
    (by rw [hn]; simp +decide [SyncCut.phaseOf, frame1, frameW, bindW, WarpShuffle.bindings, frame0, tensors, List.lookup, name_beq])
    σ2 f hf

theorem cursor_emit' {P : Type} {h : Emission} {t : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → P} {c : VeriTile.Dist.Cursor P}
    (hc : (Next.emitGroup h t k).cursor = some c) : c = .waiting h t k := by
  simp only [Next.cursor, Option.some.injEq] at hc; exact hc.symm

/-- A segment step moves a stage one depth further (or the thread finishes). -/
theorem stageE_next {plan : Ops.FillPlan} {N C M r tx : Nat} {σ₀ : DistState}
    (h0 : ∀ σ, ∃ k, (prog plan N C M r tx).next
      (.ok (Cursor.start (frameW N C M r 0 tx σ₀) (genBodyW N C M tx) [])) σ =
        .emitGroup (eArr r tx) [] k ∧ K1 plan N C M r tx k)
    {σ : DistState} {pc : Except String Cursor} {n : Nat}
    (h : StageE plan N C M r tx σ₀ (.ready pc) n) :
    ∀ c, ((prog plan N C M r tx).next pc σ).cursor = some c →
      StageE plan N C M r tx σ₀ c (n + 1) := by
  intro c hc
  generalize hc0 : (VeriTile.Dist.Cursor.ready pc : VeriTile.Dist.Cursor (Except String Cursor)) = c0 at h
  cases h with
  | start =>
    cases hc0
    obtain ⟨k, hk, hK⟩ := h0 σ
    rw [hk] at hc; rw [cursor_emit' hc]; exact .arr hK
  | q1 hQ =>
    cases hc0; obtain ⟨k, hk, hK⟩ := hQ σ
    rw [hk] at hc; rw [cursor_emit' hc]; exact .wait1 hK
  | q2 hQ =>
    cases hc0
    rcases hQ σ with hf | hD
    · rw [hf] at hc; simp [Next.cursor] at hc
    · unfold Dc39Tail RelThen at hD
      by_cases hlt : tx < N
      · obtain ⟨k, hk, hK⟩ := hD.1 hlt
        rw [hk] at hc; rw [cursor_emit' hc]
        exact .wrel hlt fun vs => by
          obtain ⟨p, hp, -, -, hF⟩ := hK vs; exact ⟨p, hp, hF⟩
      · obtain ⟨k, hk, hK⟩ := hD.2 (Nat.le_of_not_lt hlt)
        rw [hk] at hc; rw [cursor_emit' hc]
        have : 4 + 1 = rd N tx := by simp [rd, hlt]
        rw [this]
        exact .rel fun vs => by
          obtain ⟨p, hp, -, -, hF⟩ := hK vs; exact ⟨p, hp, hF⟩
  | qa hlt hQ =>
    cases hc0; obtain ⟨k, hk, hK⟩ := hQ σ
    rw [hk] at hc; rw [cursor_emit' hc]
    have : 6 + 1 = rd N tx := by simp [rd, hlt]
    rw [this]
    exact .rel fun vs => by obtain ⟨p, hp, -, -, hF⟩ := hK vs; exact ⟨p, hp, hF⟩
  | q3 hQ =>
    cases hc0; obtain ⟨k, hk, hK⟩ := hQ σ
    rw [hk] at hc; rw [cursor_emit' hc]; exact .wait2 hK
  | q4 hQ =>
    cases hc0
    obtain ⟨-, -, -, hT⟩ := hQ
    by_cases hlt : tx < N
    · obtain ⟨k, hk, hK1, hK2⟩ := (hT σ).1 hlt
      rw [hk] at hc; rw [cursor_emit' hc]
      exact .ld hlt ⟨fun cell w hw => ⟨_, (hK1 cell w hw).1, (hK1 cell w hw).2⟩, hK2⟩
    · obtain ⟨k, hk, hK⟩ := (hT σ).2 (Nat.le_of_not_lt hlt)
      rw [hk] at hc; rw [cursor_emit' hc]
      have : rd N tx + 3 + 1 = sd N tx := by simp [sd, rd, hlt]
      rw [this]; exact .sync0 hK
  | sf hlt hQ =>
    cases hc0; obtain ⟨k, hk, hK⟩ := hQ σ
    rw [hk] at hc; rw [cursor_emit' hc]
    have : rd N tx + 5 + 1 = sd N tx := by simp [sd, rd, hlt]
    rw [this]; exact .sync0 hK
  | sr1 hQ =>
    cases hc0; obtain ⟨k, hk, hK⟩ := hQ σ
    rw [hk] at hc; rw [cursor_emit' hc]; exact .sync1 hK
  | fin hQ => cases hc0; rw [hQ.2.2.2 σ] at hc; simp [Next.cursor] at hc
  | err =>
    cases hc0
    simp [show ∀ e, (prog plan N C M r tx).next (.error e) σ = .finish from fun _ => rfl,
      Next.cursor] at hc
  | _ => cases hc0

/-- A load group fires with the loaded cell (copy of the K24 lane's). -/
theorem fireGroup_load {P : Type} {l : Launch P} {a : Agent} {s final : Machine} {x : Emission}
    {vs : List (Option VeriTile.Triton.MemCell)} {p : Addr} {m : VeriTile.Dist.Mode}
    (hx : x.event = .access .load p m) (hd : x.data = .noValue)
    (g : FireGroup l a s [x] final vs) : vs = [some (s.mem.cell p)] := by
  cases g with
  | cons _ _ _ fire rest =>
    cases rest
    obtain ⟨act, ev, dat⟩ := x
    simp only at hx hd
    subst hx hd
    cases fire
    rfl

/-- A group that fires moves a stage one depth further (the error state of a refused load). -/
theorem stageE_fire {P : Type} {l : Launch P} {a : Agent} {s final : Machine}
    {plan : Ops.FillPlan} {N C M r tx : Nat} {σ₀ : DistState} {h : Emission} {t : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor} {vs : List (Option VeriTile.Triton.MemCell)} {n : Nat}
    (hs : StageE plan N C M r tx σ₀ (.waiting h t k) n) (g : FireGroup l a s (h :: t) final vs) :
    StageE plan N C M r tx σ₀ (.ready (k vs)) (n + 1) := by
  generalize hc0 : (VeriTile.Dist.Cursor.waiting h t k : VeriTile.Dist.Cursor (Except String Cursor)) = c0 at hs
  cases hs with
  | arr hK => cases hc0; obtain ⟨p, hp, hQ⟩ := hK vs; rw [hp]; exact .q1 hQ
  | wait1 hK => cases hc0; obtain ⟨p, hp, hQ⟩ := hK vs; rw [hp]; exact .q2 hQ
  | wrel hlt hK => cases hc0; obtain ⟨p, hp, hQ⟩ := hK vs; rw [hp]; exact .qa hlt hQ
  | rel hK => cases hc0; obtain ⟨p, hp, hQ⟩ := hK vs; rw [hp]; exact .q3 hQ
  | wait2 hK => cases hc0; obtain ⟨p, hp, hQ⟩ := hK vs; rw [hp]; exact .q4 hQ
  | ld hlt hK =>
    cases hc0
    rw [fireGroup_load rfl rfl g]
    cases hv : MemCut.loadValue (s.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, tx⟩) with
    | ok w => obtain ⟨q, hq, hQ⟩ := hK.1 _ w hv; rw [hq]; exact .sf hlt hQ
    | error e => rw [hK.2 _ e hv]; exact .err
  | sync0 hK => cases hc0; obtain ⟨p, hp, -, -, hQ⟩ := hK vs; rw [hp]; exact .sr1 hQ
  | sync1 hK => cases hc0; obtain ⟨p, hp, hQ⟩ := hK vs; rw [hp]; exact .fin hQ
  | _ => cases hc0

/-- The group a CTA-0 thread fires at the waiting stage of depth `n` (empty at every other depth). -/
def grp (N r tx n : Nat) : List Emission :=
  if n = 1 then [eArr r tx] else if n = 3 then [eWait1 N r tx]
  else if tx < N ∧ n = 5 then [xRel N r tx] else if n = rd N tx then [eRel r tx]
  else if n = rd N tx + 2 then [eWait2 N r tx] else if tx < N ∧ n = rd N tx + 4 then [eLd r tx]
  else if n = sd N tx then [eSync N r tx 0] else if n = sd N tx + 2 then [eSync N r tx 1]
  else []

/-- The own trace of a CTA-0 thread after `d` steps. -/
def ownL (N r tx d : Nat) : Trace :=
  ((List.range d).flatMap (grp N r tx)).map fun x => (x.actor, x.event)

theorem ownL_succ (N r tx d : Nat) :
    ownL N r tx (d + 1) = ownL N r tx d ++ (grp N r tx d).map fun x => (x.actor, x.event) := by
  simp [ownL, List.range_succ, List.flatMap_append]

theorem grp_actor {N r tx n : Nat} : ∀ x ∈ grp N r tx n, x.actor = genAgent r 0 tx := by
  unfold grp; split_ifs <;> simp [eArr, eWait1, eRel, xRel, eWait2, eLd, eSync]

theorem grp_noInit {N r tx n : Nat} : ∀ x ∈ grp N r tx n, ∀ t, x.event ≠ .initiate t := by
  unfold grp; split_ifs <;>
    simp [eArr, eWait1, eRel, xRel, eWait2, eLd, eSync, SyncCut.half, BlocksCut.wordRelease]

theorem grp_ready {plan : Ops.FillPlan} {N C M r tx : Nat} {σ₀ : DistState} {q : Cursor} {d : Nat}
    (hs : StageE plan N C M r tx σ₀ (.ready (.ok q)) d) : grp N r tx d = [] := by
  generalize hc0 : (VeriTile.Dist.Cursor.ready (.ok q) : VeriTile.Dist.Cursor (Except String Cursor)) = c0 at hs
  cases hs <;> first | (cases hc0; done) |
    (by_cases htn : tx < N <;> simp [grp, sd, rd, htn])

theorem grp_wait {plan : Ops.FillPlan} {N C M r tx : Nat} {σ₀ : DistState} {h : Emission}
    {t : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor} {d : Nat}
    (hs : StageE plan N C M r tx σ₀ (.waiting h t k) d) : h :: t = grp N r tx d := by
  generalize hc0 : (VeriTile.Dist.Cursor.waiting h t k : VeriTile.Dist.Cursor (Except String Cursor)) = c0 at hs
  cases hs <;> first | (cases hc0; done) |
    (cases hc0; by_cases htn : tx < N <;> first | (simp [grp, sd, rd, htn]; done) | omega)

theorem grp_late {N r tx n : Nat} (hn : 16 ≤ n) : grp N r tx n = [] := by
  have : sd N tx ≤ 13 := by unfold sd; split <;> omega
  have : rd N tx ≤ 7 := by unfold rd; split <;> omega
  unfold grp; split_ifs <;> first | omega | rfl

/-- The full own trace is `ownTrace`. -/
theorem ownL16_eq (N r tx : Nat) : ownL N r tx 16 = ownTrace N r tx := by
  unfold ownL ownTrace
  by_cases htn : tx < N
  · have hsd : sd N tx = 13 := by simp [sd, htn]
    have hrd : rd N tx = 7 := by simp [rd, htn]
    simp [List.range_succ, grp, hsd, hrd, htn]
  · have hsd : sd N tx = 9 := by simp [sd, htn]
    have hrd : rd N tx = 5 := by simp [rd, htn]
    simp [List.range_succ, grp, hsd, hrd, htn]

theorem ownL_prefix (N r tx d : Nat) : ownL N r tx d <+: ownTrace N r tx := by
  rw [← ownL16_eq]
  have hp : ∀ d m, ownL N r tx d <+: ownL N r tx (d + m) := by
    intro d m
    induction m with
    | zero => exact List.prefix_refl _
    | succ m ih => rw [← Nat.add_assoc, ownL_succ]; exact ih.trans (List.prefix_append _ _)
  have he : ∀ m, ownL N r tx (16 + m) = ownL N r tx 16 := by
    intro m
    induction m with
    | zero => rfl
    | succ m ih => rw [← Nat.add_assoc, ownL_succ, grp_late (by omega), ih]; simp
  by_cases hd : d ≤ 16
  · have := hp d (16 - d); rwa [show d + (16 - d) = 16 by omega] at this
  · have := he (d - 16); rw [show 16 + (d - 16) = d by omega] at this; rw [this]

theorem genAgent_inj' {r b tx r' b' tx' : Nat} (h : genAgent r b tx = genAgent r' b' tx') :
    r = r' ∧ b = b' ∧ tx = tx' := by
  simp only [genAgent, Agent.thread.injEq, Cta.mk.injEq, List.cons.injEq] at h
  exact ⟨h.1.1, h.1.2.1, h.2.2⟩

/-- A group of non-initiation events leaves the pending transfers unchanged (copy of the K24
lane's). -/
theorem fireGroup_pending {P : Type} {l : Launch P} {a : Agent} {s final : Machine}
    {es : List Emission} {vs : List (Option VeriTile.Triton.MemCell)}
    (g : FireGroup l a s es final vs) (hes : ∀ x ∈ es, ∀ t, x.event ≠ .initiate t) :
    final.pending = s.pending := by
  induction g with
  | nil => rfl
  | @cons _ x _ _ _ _ _ _ _ _ _ fire _ ih =>
    rw [ih (fun x hx => hes x (List.mem_cons_of_mem _ hx))]
    have h0 := hes x List.mem_cons_self
    cases fire <;> first | rfl | exact absurd rfl (h0 _)

/- WITHDRAWN FROM THE BUILD (round 8), NOT REFUTED. The run invariant below has the clause that
every scan thread (CTA `b > 0`) keeps its start cursor, and `OInv` says every trace entry is a
CTA-0 thread's. `oinv_step` discharges scan-thread steps by `genK27_scan_segment_none`, which is
withdrawn above. With the loop walk of #2946 a scan thread may step (its walk takes `DC:52`
iteration by iteration and may issue the `DC:56` load), so these clauses need a scan-arm stage
invariant. `genK27_rosters` (and, in `GeneratedK27Fields`, `k27Wrap_soundLaunch`) rest on them.
Round 9: `oinv_step`'s scan case rested on `genK27_scan_segment_none`, whose restatement on the
generated start is refuted at one launch (`genK27_scan_segment_runs`). So the `EInv` scan clause
has no proof, and it fails at the first segment step of that thread wherever the step's access
premise holds (a Lean `Run` reaching it is not built). Whether a scan thread issues the `DC:56`
load (`M > 0`, against `OInv`'s second clause) is not decided: the kernel reduction of that walk
is stuck. They are replaced by `RInv`, `rinv_step`, `genK27_run_rinv` and `genK27_rosters_quiet`
(round 9, below), which need the named premise `K27ScanQuiet`. The text is kept verbatim.

/-- **The run invariant, part 1**: nothing is pending, only generated threads hold a cursor, and
every scan thread (CTA `b > 0`) still holds its start cursor. -/
def EInv (N C M : Nat) (σ₀ : DistState) (s : Config (Except String Cursor)) : Prop :=
  s.pending = [] ∧
  (∀ a c, s.pc a = some c → ∃ r b tx, r < N ∧ b ≤ C ∧ tx < threadsOf N ∧ a = genAgent r b tx) ∧
  ∀ r b tx c, 0 < b → s.pc (genAgent r b tx) = some c →
    c = .ready (.ok (Cursor.start (frame0 N C M r b σ₀) (genBodyL N C M tx) []))

/-- **The run invariant, part 2 (the own-trace invariant)**: each CTA-0 thread is at the stage of
some depth `d` and its entries of the trace are its own trace after `d` steps, and every entry
of the trace is a CTA-0 thread's. -/
def OInv (plan : Ops.FillPlan) (N C M : Nat) (σ₀ : DistState) (s : Config (Except String Cursor)) :
    Prop :=
  (∀ r tx, r < N → tx < threadsOf N → ∃ d,
    s.trace.filter (fun y => decide (y.1 = genAgent r 0 tx)) = ownL N r tx d ∧
    ∀ c, s.pc (genAgent r 0 tx) = some c → StageE plan N C M r tx σ₀ c d) ∧
  ∀ y ∈ s.trace, ∃ r tx, r < N ∧ tx < threadsOf N ∧ y.1 = genAgent r 0 tx

theorem oinv_initial (plan : Ops.FillPlan) (env : Dist.Launch Unit) {σ₀ : DistState} {N C M : Nat}
    (hN : 32 * N < int32Limit) (hC : C + 1 < int32Limit) (hσ : σ₀.numRanks = N) (σ : DistState) :
    EInv N C M σ₀ ((genK27Launch plan env σ₀ N C M).initial σ) ∧
      OInv plan N C M σ₀ ((genK27Launch plan env σ₀ N C M).initial σ) := by
  refine ⟨⟨rfl, fun a c hc => ?_, fun r b tx c hb hc => ?_⟩,
    fun r tx hr htx => ⟨0, by simp [Launch.initial, Machine.trace, ownL], fun c hc => ?_⟩,
    fun y hy => by simp [Launch.initial, Machine.trace] at hy⟩
  · simp only [Launch.initial, Option.map_eq_some_iff] at hc
    obtain ⟨pc, hpc, -⟩ := hc
    exact VeriTile.Bench.DeepEP.GeneratedK27Wrap.genK27_start_some hpc
  · simp only [Launch.initial, Option.map_eq_some_iff] at hc
    obtain ⟨pc, hpc, rfl⟩ := hc
    obtain ⟨r', b', tx', hr', hb', htx', he⟩ :=
      VeriTile.Bench.DeepEP.GeneratedK27Wrap.genK27_start_some hpc
    obtain ⟨rfl, rfl, rfl⟩ := genAgent_inj' he
    rw [genK27_start plan env hr' hN hC hb' htx' hσ] at hpc
    simp only [Option.some.injEq] at hpc
    subst hpc; rfl
  · simp only [Launch.initial, genK27_start plan env hr hN hC (Nat.zero_le C) htx hσ,
      Option.map_some, Option.some.injEq] at hc
    subst hc; exact .start

/-- UNSIGNED, CANDIDATE. **One step keeps the run invariant** (`EInv` and `OInv`). -/
theorem oinv_step (plan : Ops.FillPlan) (env : Dist.Launch Unit) {σ₀ : DistState} {N C M : Nat}
    (hN : 32 * N < int32Limit) (hC : C + 1 < int32Limit) (hcount : threadsOf N * N < 2 ^ 31)
    (hM : M < 2 ^ 31) {s t : Config (Except String Cursor)} {c : Choice}
    (hE : EInv N C M σ₀ s) (hO : OInv plan N C M σ₀ s)
    (st : step (genK27Launch plan env σ₀ N C M) s c t) :
    EInv N C M σ₀ t ∧ OInv plan N C M σ₀ t := by
  obtain ⟨hpend, hag, hscan⟩ := hE
  obtain ⟨hO1, hO2⟩ := hO
  have hN' := hN
  have hC' := hC
  unfold int32Limit at hN' hC'
  cases st with
  | segment atPC code owner access success =>
    rename_i a pc seg mem
    obtain ⟨rb, bb, tb, hrb, hbb, htb, rfl⟩ := hag _ _ atPC
    have htr : (s.history ++ [Occurrence.segment (genAgent rb bb tb) (seg.reads s.mem)
        (seg.writes s.mem)]).filterMap Occurrence.event? = s.trace := by
      simp [Machine.trace, Occurrence.event?]
    have hb0 : bb = 0 := by
      by_contra hne
      have hc := hscan rb bb tb _ (Nat.pos_of_ne_zero hne) atPC
      simp only [VeriTile.Dist.Cursor.ready.injEq] at hc
      subst hc code
      rw [genK27_scan_segment_none plan env σ₀ hrb (Nat.pos_of_ne_zero hne) hbb htb hcount
        (by omega) (by omega) hM] at success
      cases success
    subst hb0
    have hprog := genK27_program plan env σ₀ (M := M) hrb hbb htb
    refine ⟨⟨hpend, fun a c' hc => ?_, fun r b tx c' hb hc => ?_⟩, fun r tx hr htx => ?_,
      fun y hy => hO2 y (by rw [← htr]; exact hy)⟩
    · by_cases hab : a = genAgent rb 0 tb
      · subst hab; exact ⟨rb, 0, tb, hrb, hbb, htb, rfl⟩
      · simp only [Function.update_of_ne hab] at hc; exact hag _ _ hc
    · have hne : genAgent r b tx ≠ genAgent rb 0 tb := fun he => by
        have := (genAgent_inj' he).2.1; omega
      simp only [Function.update_of_ne hne] at hc; exact hscan r b tx c' hb hc
    · obtain ⟨d, hd, hst⟩ := hO1 r tx hr htx
      by_cases hab : genAgent r 0 tx = genAgent rb 0 tb
      · obtain ⟨rfl, -, rfl⟩ := genAgent_inj' hab
        have hs0 := hst _ atPC
        cases pc with
        | error e =>
          subst code; rw [hprog] at success
          simp [Nested.program] at success
        | ok q =>
          refine ⟨d + 1, ?_, fun c' hc => ?_⟩
          · show (List.filterMap Occurrence.event? _).filter _ = _
            rw [htr, hd, ownL_succ, grp_ready hs0]; simp
          · simp only [Function.update_self] at hc
            rw [hprog] at hc
            exact stageE_next (fun σ => genK27_cta0_k1 plan hr hN hC htx hcount hM σ) hs0 _ hc
      · refine ⟨d, ?_, fun c' hc => ?_⟩
        · show (List.filterMap Occurrence.event? _).filter _ = _
          rw [htr, hd]
        · simp only [Function.update_of_ne hab] at hc; exact hst _ hc
  | fire atPC owned events =>
    rename_i a h t' k final values
    obtain ⟨rb, bb, tb, hrb, hbb, htb, rfl⟩ := hag _ _ atPC
    have hb0 : bb = 0 := by
      by_contra hne
      have hc := hscan rb bb tb _ (Nat.pos_of_ne_zero hne) atPC
      cases hc
    subst hb0
    obtain ⟨d, hd, hst⟩ := hO1 rb tb hrb htb
    have hs0 := hst _ atPC
    have hgb := grp_wait hs0
    have htr : final.trace = s.trace ++ (h :: t').map fun x => (x.actor, x.event) := by
      simp [Machine.trace, VeriTile.Bench.DeepEP.ReachWrap.fireGroup_history events,
        List.filterMap_map, Occurrence.event?]
    have hact : ∀ x ∈ h :: t', x.actor = genAgent rb 0 tb := by rw [hgb]; exact grp_actor
    refine ⟨⟨(fireGroup_pending events (by rw [hgb]; exact grp_noInit)).trans hpend,
      fun a c' hc => ?_, fun r b tx c' hb hc => ?_⟩, fun r tx hr htx => ?_, fun y hy => ?_⟩
    · by_cases hab : a = genAgent rb 0 tb
      · subst hab; exact ⟨rb, 0, tb, hrb, hbb, htb, rfl⟩
      · simp only [Function.update_of_ne hab] at hc; exact hag _ _ hc
    · have hne : genAgent r b tx ≠ genAgent rb 0 tb := fun he => by
        have := (genAgent_inj' he).2.1; omega
      simp only [Function.update_of_ne hne] at hc; exact hscan r b tx c' hb hc
    · by_cases hab : genAgent r 0 tx = genAgent rb 0 tb
      · obtain ⟨rfl, -, rfl⟩ := genAgent_inj' hab
        refine ⟨d + 1, ?_, fun c' hc => ?_⟩
        · show final.trace.filter _ = _
          rw [htr, List.filter_append, hd, ownL_succ, ← hgb, List.filter_eq_self.2]
          intro y hy
          obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
          simp [hact x hx]
        · simp only [Function.update_self, Option.some.injEq] at hc
          subst hc; exact stageE_fire hs0 events
      · obtain ⟨d', hd', hst'⟩ := hO1 r tx hr htx
        refine ⟨d', ?_, fun c' hc => ?_⟩
        · show final.trace.filter _ = _
          rw [htr, List.filter_append, hd', List.filter_eq_nil_iff.2, List.append_nil]
          intro y hy
          obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
          simp [hact x hx, Ne.symm hab]
        · simp only [Function.update_of_ne hab] at hc; exact hst' _ hc
    · change y ∈ final.trace at hy
      rw [htr, List.mem_append] at hy
      rcases hy with hy | hy
      · exact hO2 y hy
      · obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
        exact ⟨rb, tb, hrb, htb, hact x hx⟩
  | deliver outstanding =>
    rw [hpend] at outstanding; simp at outstanding

/-- UNSIGNED, CANDIDATE. **The run invariant over runs**: every state of every run of
`genK27Launch` from any state satisfies `EInv` and `OInv`. -/
theorem genK27_run_oinv (plan : Ops.FillPlan) (env : Dist.Launch Unit) {σ₀ : DistState}
    {N C M : Nat} (hN : 32 * N < int32Limit) (hC : C + 1 < int32Limit) (hσ : σ₀.numRanks = N)
    (hcount : threadsOf N * N < 2 ^ 31) (hM : M < 2 ^ 31) {σ : DistState} {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK27Launch plan env σ₀ N C M) ((genK27Launch plan env σ₀ N C M).initial σ) sched f) :
    EInv N C M σ₀ f ∧ OInv plan N C M σ₀ f := by
  suffices ∀ s, EInv N C M σ₀ s ∧ OInv plan N C M σ₀ s → ∀ {sched f},
      Run (genK27Launch plan env σ₀ N C M) s sched f → EInv N C M σ₀ f ∧ OInv plan N C M σ₀ f from
    this _ (oinv_initial plan env hN hC hσ σ) run
  intro s hs sched f run
  induction run with
  | nil => exact hs
  | cons st _ ih => exact ih (oinv_step plan env hN hC hcount hM hs.1 hs.2 st)

/-- UNSIGNED, CANDIDATE. **The `rosters` field of `SoundLaunch` for `genK27Launch`**, for every
fill plan, under the candidate premises `K27Roster` and `K27CounterInit` and the launch shape. -/
theorem genK27_rosters (plan : Ops.FillPlan) (env : Dist.Launch Unit) {σ₀ : DistState}
    {N C M : Nat} (hN : 32 * N < int32Limit) (hC : C + 1 < int32Limit) (hσ : σ₀.numRanks = N)
    (hcount : threadsOf N * N < 2 ^ 31) (hM : M < 2 ^ 31)
    (hro : K27Roster N (genK27Launch plan env σ₀ N C M))
    (hinit : K27CounterInit (genK27Launch plan env σ₀ N C M)) :
    ∀ σ sched f, Run (genK27Launch plan env σ₀ N C M)
      ((genK27Launch plan env σ₀ N C M).initial σ) sched f →
      RosterDiscipline (genK27Launch plan env σ₀ N C M) f.trace := by
  intro σ sched f run
  obtain ⟨-, hO1, hO2⟩ := genK27_run_oinv plan env hN hC hσ hcount hM run
  refine genK27_rosters_of_own hro hinit (fun r tx hr htx => ?_) hO2
  obtain ⟨d, hd, -⟩ := hO1 r tx hr htx
  rw [hd]; exact ownL_prefix N r tx d
-/


/-! ## Round 9 (a): one scan thread walked at one concrete launch -/

/-- The concrete start state of round 9 (a): one rank, every cell the default. -/
noncomputable def σ1 : DistState := .single default

/-- The concrete fill plan of round 9 (a). -/
def plan0 : Ops.FillPlan := fun _ => (0, 0, 0)

-- `K27Check 1 1 0` holds at every thread (compiled check, as for the two launches of
-- `GeneratedK27Launch`; a kernel proof of it ran out of memory).
#guard (List.range 128).all fun tx => WarpShuffle.check 0 [threadsOf 1, 1, 1] tx (genBody 1 1 0) matches .ok (1, [])

set_option maxRecDepth 200000 in
set_option maxHeartbeats 4000000 in
/-- UNSIGNED. The start segment of thread `0` of CTA `1` on rank `0` of the `N = 1`, `C = 1`,
`M = 0` launch runs from `σ1`: its walk takes the launch facts, the scan arm's prefix
(`DC:41`–`DC:51`, with `rank_id = 0 < N`) and the `DC:52` loop with no iteration (`M = 0`),
and stops at the end. Decided by the kernel (`decide +kernel`). -/
theorem scan_segment_runs_110 :
    (((Unroll.program (genArgs 1 1 0 0 1 0).worker (genArgs 1 1 0 0 1 0).signalRegion
      (genLib plan0 1 1 0 0 1 0)).segment
        (.ok (Cursor.start (frameW 1 1 0 0 1 0 σ1) (genBodyW 1 1 0 0) []))).run σ1).isSome =
      Bool.true := by
  change ((Prod.fst <$> (Unroll.walk (genArgs 1 1 0 0 1 0).worker (genArgs 1 1 0 0 1 0).signalRegion
      (Cursor.start (frameW 1 1 0 0 1 0 σ1) (genBodyW 1 1 0 0) []) (genLib plan0 1 1 0 0 1 0)).run
      ((Cursor.start (frameW 1 1 0 0 1 0 σ1) (genBodyW 1 1 0 0) []).frame σ1)).toOption.map
        (·.memory)).isSome = Bool.true
  decide +kernel

/-! ## Round 9: the run invariant without a scan-thread clause, and `rosters` under `K27ScanQuiet`

Round 9 (a) refutes, at one concrete launch, the round-6 premise that scan threads never step:
`genK27_scan_segment_runs` shows that thread `(0, 1, 0)` of the `N = 1`, `C = 1`, `M = 0` launch
starts on the generated start cursor and its start segment runs. So the withdrawn `EInv` (its
scan clause) and `OInv` (its clause that every trace entry is a CTA-0 thread's) cannot be kept.
`RInv` below drops both: it constrains only CTA-0 threads, and keeps "no pending transfer is a
CTA-0 thread's" in place of "nothing is pending". `rosters` then needs, for the scan threads, only
that they touch no barrier counter. That is the named candidate premise `K27ScanQuiet`, the
consequence the scan-arm stage invariant must give; that invariant is not built. -/

/-- UNSIGNED, CANDIDATE. **Counterexample (round 9 (a)) to "a scan thread's start segment never
runs"** on the generated start: at the `N = 1`, `C = 1`, `M = 0` launch, thread `0` of CTA `1`
on rank `0` starts on `frameW`/`genBodyW` (under `K27Check 1 1 0`, the named premise of the start,
`#guard`-checked above), and its start segment runs (`scan_segment_runs_110`). -/
theorem genK27_scan_segment_runs (env : Dist.Launch Unit) (hck : K27Check 1 1 0) :
    (genK27Launch plan0 env σ1 1 1 0).start (genAgent 0 1 0) =
        some (.ok (Cursor.start (frameW 1 1 0 0 1 0 σ1) (genBodyW 1 1 0 0) [])) ∧
      ((((genK27Launch plan0 env σ1 1 1 0).program (genAgent 0 1 0)).segment
        (.ok (Cursor.start (frameW 1 1 0 0 1 0 σ1) (genBodyW 1 1 0 0) []))).run σ1).isSome =
        Bool.true :=
  ⟨genK27_start plan0 env hck (by decide) (by decide) (by decide) (by decide) (by decide) rfl, by
    rw [genK27_program plan0 env σ1 (by decide) (by decide) (by decide)]
    exact scan_segment_runs_110⟩

set_option maxRecDepth 200000 in
set_option maxHeartbeats 4000000 in
/-- UNSIGNED. The start segment of thread `32` of CTA `1` on rank `0` of the same launch does not
run from `σ1`: its walk fails (decided by the kernel, `decide +kernel`). Here `rank_id = 1 ≥ N`,
so by the statement list the walk takes `DC:45`'s `T.thread_return` arm; the error string is not
decided. -/
theorem scan32_segment_fails_110 :
    (((Unroll.program (genArgs 1 1 0 0 1 32).worker (genArgs 1 1 0 0 1 32).signalRegion
      (genLib plan0 1 1 0 0 1 32)).segment
        (.ok (Cursor.start (frameW 1 1 0 0 1 32 σ1) (genBodyW 1 1 0 32) []))).run σ1) = none := by
  have h : ((Prod.fst <$> (Unroll.walk (genArgs 1 1 0 0 1 32).worker (genArgs 1 1 0 0 1 32).signalRegion
      (Cursor.start (frameW 1 1 0 0 1 32 σ1) (genBodyW 1 1 0 32) []) (genLib plan0 1 1 0 0 1 32)).run
      ((Cursor.start (frameW 1 1 0 0 1 32 σ1) (genBodyW 1 1 0 32) []).frame σ1)).toOption.map
        (·.memory)).isSome = Bool.false := by
    decide +kernel
  change ((Prod.fst <$> (Unroll.walk (genArgs 1 1 0 0 1 32).worker (genArgs 1 1 0 0 1 32).signalRegion
      (Cursor.start (frameW 1 1 0 0 1 32 σ1) (genBodyW 1 1 0 32) []) (genLib plan0 1 1 0 0 1 32)).run
      ((Cursor.start (frameW 1 1 0 0 1 32 σ1) (genBodyW 1 1 0 32) []).frame σ1)).toOption.map
        (·.memory)) = none
  revert h
  cases ((Prod.fst <$> (Unroll.walk (genArgs 1 1 0 0 1 32).worker (genArgs 1 1 0 0 1 32).signalRegion
      (Cursor.start (frameW 1 1 0 0 1 32 σ1) (genBodyW 1 1 0 32) []) (genLib plan0 1 1 0 0 1 32)).run
      ((Cursor.start (frameW 1 1 0 0 1 32 σ1) (genBodyW 1 1 0 32) []).frame σ1)).toOption.map
        (·.memory)) <;> simp

/-- UNSIGNED, CANDIDATE. **`genK27_initial_fault` restated on the generated start, at one launch**
(round 9 (a)): the initial configuration of the `N = 1`, `C = 1`, `M = 0` launch from `σ1` is a
`Fault`, under `K27Check 1 1 0`. The witness is now thread `32` of CTA `1` on rank `0` (not thread
`0`, whose start segment runs: `genK27_scan_segment_runs`). Like the round-6 theorem this is a
model gap of the front end (`DC:45` `T.thread_return` without F11's `ThreadReturn.elim`, by the
statement list), not a kernel finding. For `N ≥ 4` no thread has `tx / 32 ≥ N`, and nothing is
decided there. -/
theorem genK27_initial_fault_110 (env : Dist.Launch Unit) (hck : K27Check 1 1 0) :
    Fault (genK27Launch plan0 env σ1 1 1 0) ((genK27Launch plan0 env σ1 1 1 0).initial σ1) := by
  have hs := genK27_start plan0 env hck (σ₀ := σ1) (r := 0) (b := 1) (tx := 32) (by decide) (by decide)
    (by decide) (by decide) (by decide) rfl
  have hseg : (((genK27Launch plan0 env σ1 1 1 0).program (genAgent 0 1 32)).segment
      (.ok (Cursor.start (frameW 1 1 0 0 1 32 σ1) (genBodyW 1 1 0 32) []))).run σ1 = none := by
    rw [genK27_program plan0 env σ1 (by decide) (by decide) (by decide)]
    exact scan32_segment_fails_110
  left
  refine ⟨genAgent 0 1 32, .ready (.ok (Cursor.start (frameW 1 1 0 0 1 32 σ1) (genBodyW 1 1 0 32) [])),
    by simp [Launch.initial, hs], ?_, trivial⟩
  rintro ⟨next, st⟩
  cases st with
  | segment atPC code owner access success =>
    simp only [Launch.initial, hs, Option.map_some, Option.some.injEq,
      VeriTile.Dist.Cursor.ready.injEq] at atPC
    subst atPC
    subst code
    exact absurd (success.symm.trans hseg) (by simp)
  | fire atPC => simp [Launch.initial, hs] at atPC

/-- A CTA-0 thread of the launch. -/
def Cta0 (N : Nat) (a : Agent) : Prop := ∃ r tx, r < N ∧ tx < threadsOf N ∧ a = genAgent r 0 tx

/-- A pending transfer of a group came from one of its initiations (copy of `Judgment`'s
private `FireGroup.pending_from`). -/
theorem fireGroup_pending_from {P : Type} {l : Launch P} {a : Agent} {m final : Machine} {xs vs}
    (g : FireGroup l a m xs final vs) :
    ∀ o ∈ final.pending, o ∈ m.pending ∨
      ∃ x ∈ xs, x.actor = o.owner ∧ x.event = .initiate o.transfer := by
  induction g with
  | nil => exact fun o ho => .inl ho
  | cons _ _ _ fire _ ih =>
    intro o ho
    rcases ih o ho with h | ⟨y, hy, e⟩
    · cases fire with
      | initiate b t _ =>
        rcases List.mem_cons.mp h with rfl | h
        · exact .inr ⟨_, List.mem_cons_self .., rfl, rfl⟩
        · exact .inl h
      | _ => exact .inl h
    · exact .inr ⟨y, List.mem_cons_of_mem _ hy, e⟩

/-- **The run invariant (round 9)**: only generated threads hold a cursor, no pending transfer is
a CTA-0 thread's, and each CTA-0 thread is at the stage of some depth `d` with its entries of the
trace its own trace after `d` steps. It says nothing about the scan threads. -/
def RInv (plan : Ops.FillPlan) (N C M : Nat) (σ₀ : DistState) (s : Config (Except String Cursor)) :
    Prop :=
  (∀ a c, s.pc a = some c → ∃ r b tx, r < N ∧ b ≤ C ∧ tx < threadsOf N ∧ a = genAgent r b tx) ∧
  (∀ o ∈ s.pending, ¬ Cta0 N o.owner) ∧
  ∀ r tx, r < N → tx < threadsOf N → ∃ d,
    s.trace.filter (fun y => decide (y.1 = genAgent r 0 tx)) = ownL N r tx d ∧
    ∀ c, s.pc (genAgent r 0 tx) = some c → StageE plan N C M r tx σ₀ c d

theorem rinv_initial (plan : Ops.FillPlan) (env : Dist.Launch Unit) {σ₀ : DistState} {N C M : Nat}
    (hck : K27Check N C M) (hN : 32 * N < int32Limit) (hC : C + 1 < int32Limit)
    (hσ : σ₀.numRanks = N) (σ : DistState) :
    RInv plan N C M σ₀ ((genK27Launch plan env σ₀ N C M).initial σ) := by
  refine ⟨fun a c hc => ?_, fun o ho => by simp [Launch.initial] at ho,
    fun r tx hr htx => ⟨0, by simp [Launch.initial, Machine.trace, ownL], fun c hc => ?_⟩⟩
  · simp only [Launch.initial, Option.map_eq_some_iff] at hc
    obtain ⟨pc, hpc, -⟩ := hc
    exact VeriTile.Bench.DeepEP.GeneratedK27Wrap.genK27_start_some hpc
  · simp only [Launch.initial, genK27_start plan env hck hr hN hC (Nat.zero_le C) htx hσ,
      Option.map_some, Option.some.injEq] at hc
    subst hc; exact .start

/-- UNSIGNED, CANDIDATE. **One step keeps `RInv`**, whichever thread moves. -/
theorem rinv_step (plan : Ops.FillPlan) (env : Dist.Launch Unit) {σ₀ : DistState} {N C M : Nat}
    (hN : 32 * N < int32Limit) (hC : C + 1 < int32Limit) (hcount : threadsOf N * N < 2 ^ 31)
    (hM : M < 2 ^ 31) {s t : Config (Except String Cursor)} {c : Choice}
    (hI : RInv plan N C M σ₀ s) (st : step (genK27Launch plan env σ₀ N C M) s c t) :
    RInv plan N C M σ₀ t := by
  obtain ⟨hag, hpend, hO1⟩ := hI
  cases st with
  | segment atPC code owner access success =>
    rename_i a pc seg mem
    obtain ⟨rb, bb, tb, hrb, hbb, htb, rfl⟩ := hag _ _ atPC
    have htr : (s.history ++ [Occurrence.segment (genAgent rb bb tb) (seg.reads s.mem)
        (seg.writes s.mem)]).filterMap Occurrence.event? = s.trace := by
      simp [Machine.trace, Occurrence.event?]
    have hprog := genK27_program plan env σ₀ (M := M) hrb hbb htb
    refine ⟨fun a c' hc => ?_, hpend, fun r tx hr htx => ?_⟩
    · by_cases hab : a = genAgent rb bb tb
      · subst hab; exact ⟨rb, bb, tb, hrb, hbb, htb, rfl⟩
      · simp only [Function.update_of_ne hab] at hc; exact hag _ _ hc
    · obtain ⟨d, hd, hst⟩ := hO1 r tx hr htx
      by_cases hab : genAgent r 0 tx = genAgent rb bb tb
      · obtain ⟨rfl, rfl, rfl⟩ := genAgent_inj' hab
        have hs0 := hst _ atPC
        cases pc with
        | error e =>
          subst code; rw [hprog] at success
          simp [Unroll.program] at success
        | ok q =>
          refine ⟨d + 1, ?_, fun c' hc => ?_⟩
          · show (List.filterMap Occurrence.event? _).filter _ = _
            rw [htr, hd, ownL_succ, grp_ready hs0]; simp
          · simp only [Function.update_self] at hc
            rw [hprog] at hc
            exact stageE_next (fun σ => genK27_cta0_k1 plan hr hN hC htx hcount hM σ) hs0 _ hc
      · refine ⟨d, ?_, fun c' hc => ?_⟩
        · show (List.filterMap Occurrence.event? _).filter _ = _
          rw [htr, hd]
        · simp only [Function.update_of_ne hab] at hc; exact hst _ hc
  | fire atPC owned events =>
    rename_i a h t' k final values
    obtain ⟨rb, bb, tb, hrb, hbb, htb, rfl⟩ := hag _ _ atPC
    have htr : final.trace = s.trace ++ (h :: t').map fun x => (x.actor, x.event) := by
      simp [Machine.trace, VeriTile.Bench.DeepEP.ReachWrap.fireGroup_history events,
        List.filterMap_map, Occurrence.event?]
    have hact : ∀ x ∈ h :: t', x.actor = genAgent rb bb tb := fun x hx => owned x hx
    refine ⟨fun a c' hc => ?_, fun o ho => ?_, fun r tx hr htx => ?_⟩
    · by_cases hab : a = genAgent rb bb tb
      · subst hab; exact ⟨rb, bb, tb, hrb, hbb, htb, rfl⟩
      · simp only [Function.update_of_ne hab] at hc; exact hag _ _ hc
    · rcases fireGroup_pending_from events o ho with h0 | ⟨x, hx, hxo, hxe⟩
      · exact hpend o h0
      · by_cases hb0 : bb = 0
        · subst hb0
          obtain ⟨d, -, hst⟩ := hO1 rb tb hrb htb
          have hgb := grp_wait (hst _ atPC)
          rw [hgb] at hx
          exact absurd hxe (grp_noInit x hx _)
        · rintro ⟨r', tx', -, -, he⟩
          rw [← hxo, hact x hx] at he
          have := (genAgent_inj' he).2.1; omega
    · obtain ⟨d', hd', hst'⟩ := hO1 r tx hr htx
      by_cases hab : genAgent r 0 tx = genAgent rb bb tb
      · obtain ⟨rfl, rfl, rfl⟩ := genAgent_inj' hab
        have hs0 := hst' _ atPC
        have hgb := grp_wait hs0
        refine ⟨d' + 1, ?_, fun c' hc => ?_⟩
        · show final.trace.filter _ = _
          rw [htr, List.filter_append, hd', ownL_succ, ← hgb, List.filter_eq_self.2]
          intro y hy
          obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
          simp [hact x hx]
        · simp only [Function.update_self, Option.some.injEq] at hc
          subst hc; exact stageE_fire hs0 events
      · refine ⟨d', ?_, fun c' hc => ?_⟩
        · show final.trace.filter _ = _
          rw [htr, List.filter_append, hd', List.filter_eq_nil_iff.2, List.append_nil]
          intro y hy
          obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
          simp [hact x hx, Ne.symm hab]
        · simp only [Function.update_of_ne hab] at hc; exact hst' _ hc
  | deliver outstanding bound counter ordered disjointSignal access free =>
    rename_i pre post o b old
    have hno := hpend o (by rw [outstanding]; simp)
    refine ⟨hag, fun o' ho' => hpend o' (by rw [outstanding]; simp at ho' ⊢; tauto),
      fun r tx hr htx => ?_⟩
    obtain ⟨d, hd, hst⟩ := hO1 r tx hr htx
    refine ⟨d, ?_, hst⟩
    have hne : o.owner ≠ genAgent r 0 tx := fun he => hno ⟨r, tx, hr, htx, he⟩
    show (List.filterMap Occurrence.event? (s.history ++ [.delivered o.owner o.transfer o.start])).filter _ = _
    rw [List.filterMap_append, List.filter_append]
    have hd0 : (List.filterMap Occurrence.event? s.history).filter
        (fun y => decide (y.1 = genAgent r 0 tx)) = ownL N r tx d := hd
    rw [hd0]
    simp [Occurrence.event?, hne]

/-- UNSIGNED, CANDIDATE. **`RInv` over runs**: every state of every run of `genK27Launch` from
its initial configuration satisfies `RInv`. -/
theorem genK27_run_rinv (plan : Ops.FillPlan) (env : Dist.Launch Unit) {σ₀ : DistState}
    {N C M : Nat} (hck : K27Check N C M) (hN : 32 * N < int32Limit) (hC : C + 1 < int32Limit)
    (hσ : σ₀.numRanks = N) (hcount : threadsOf N * N < 2 ^ 31) (hM : M < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK27Launch plan env σ₀ N C M) ((genK27Launch plan env σ₀ N C M).initial σ) sched f) :
    RInv plan N C M σ₀ f := by
  suffices ∀ s, RInv plan N C M σ₀ s → ∀ {sched f},
      Run (genK27Launch plan env σ₀ N C M) s sched f → RInv plan N C M σ₀ f from
    this _ (rinv_initial plan env hck hN hC hσ σ) run
  intro s hs sched f run
  induction run with
  | nil => exact hs
  | cons st _ ih => exact ih (rinv_step plan env hN hC hcount hM hs st)

/-- UNSIGNED, CANDIDATE PREMISE (named, not proved; round 9). **The threads outside CTA 0 touch no
barrier counter**: in every trace of every run of `l` from its initial configuration, an entry
whose actor is not a CTA-0 thread neither writes nor waits on a barrier counter. It is the part
of the (not built) scan-arm stage invariant that `rosters` needs. -/
def K27ScanQuiet {P : Type} (N : Nat) (l : Launch P) : Prop :=
  ∀ σ sched f, Run l (l.initial σ) sched f → ∀ y ∈ f.trace, ¬ Cta0 N y.1 →
    (∀ b, y.2.bump? = some b → ¬ b.counter.IsBarrier) ∧
    ∀ c cmp n m, y.2 = .wait c cmp n m → ¬ c.IsBarrier

/-- UNSIGNED, CANDIDATE. **`rosters` from the CTA-0 own traces and quiet other actors.** -/
theorem genK27_rosters_of_quiet {P : Type} {l : Launch P} {N : Nat} (hro : K27Roster N l)
    (hinit : K27CounterInit l) {tr : Trace}
    (hown : ∀ r tx, r < N → tx < threadsOf N →
      tr.filter (fun y => decide (y.1 = genAgent r 0 tx)) <+: ownTrace N r tx)
    (hq : ∀ y ∈ tr, ¬ Cta0 N y.1 → (∀ b, y.2.bump? = some b → ¬ b.counter.IsBarrier) ∧
      ∀ c cmp n m, y.2 = .wait c cmp n m → ¬ c.IsBarrier) :
    RosterDiscipline l tr := by
  apply RosterDiscipline.of_actors
  intro x
  by_cases hx : Cta0 N x
  · obtain ⟨r, tx, hr, htx, rfl⟩ := hx
    exact (own_disc hr htx hro hinit).of_prefix (hown r tx hr htx)
  · apply RosterDiscipline.of_quiet
    intro y hy
    obtain ⟨hy, hyx⟩ := List.mem_filter.1 hy
    have hyx' : y.1 = x := by simpa using hyx
    exact hq y hy (by rw [hyx']; exact hx)

/-- UNSIGNED, CANDIDATE (round 9; replaces the withdrawn `genK27_rosters`, whose run invariant
assumed scan threads never step). **The `rosters` field of `SoundLaunch` for `genK27Launch`**, for
every fill plan, under the convergence check `K27Check`, the candidate premises `K27Roster`,
`K27CounterInit` and `K27ScanQuiet`, and the launch shape. -/
theorem genK27_rosters_quiet (plan : Ops.FillPlan) (env : Dist.Launch Unit) {σ₀ : DistState}
    {N C M : Nat} (hck : K27Check N C M) (hN : 32 * N < int32Limit) (hC : C + 1 < int32Limit)
    (hσ : σ₀.numRanks = N) (hcount : threadsOf N * N < 2 ^ 31) (hM : M < 2 ^ 31)
    (hro : K27Roster N (genK27Launch plan env σ₀ N C M))
    (hinit : K27CounterInit (genK27Launch plan env σ₀ N C M))
    (hq : K27ScanQuiet N (genK27Launch plan env σ₀ N C M)) :
    ∀ σ sched f, Run (genK27Launch plan env σ₀ N C M)
      ((genK27Launch plan env σ₀ N C M).initial σ) sched f →
      RosterDiscipline (genK27Launch plan env σ₀ N C M) f.trace := by
  intro σ sched f run
  obtain ⟨-, -, hO1⟩ := genK27_run_rinv plan env hck hN hC hσ hcount hM run
  refine genK27_rosters_of_quiet hro hinit (fun r tx hr htx => ?_) (hq σ sched f run)
  obtain ⟨d, hd, -⟩ := hO1 r tx hr htx
  rw [hd]; exact ownL_prefix N r tx d

#axiomsClean rendezvous_round_names
#axiomsClean nested_next_eq_lib
#axiomsClean unroll_next_eq_lib
#axiomsClean prog_next_nested
#axiomsClean genK27_cta0_walk
#axiomsClean genK27_cta0_dc36
#axiomsClean clears_names
#axiomsClean dc39_after_names
#axiomsClean genK27_cta0_dc39
#axiomsClean genK27_cta0_to_p40
#axiomsClean genK27_cta0_tail_ld
#axiomsClean genK27_cta0_tail_skip
#axiomsClean genK27_cta0_wb_sync
#axiomsClean genK27_cta0_ld_finish
#axiomsClean genK27_cta0_dc39_tail
#axiomsClean genK27_cta0_finish
#axiomsClean own_disc
#axiomsClean genK27_rosters_of_own

#print axioms genK27_cta0_dc36
#print axioms genK27_cta0_dc39
#print axioms genK27_cta0_to_p40
#print axioms genK27_cta0_dc39_tail
#print axioms genK27_cta0_finish
#print axioms own_disc
#print axioms genK27_rosters_of_own
#axiomsClean genK27_cta0_k1
#axiomsClean stageE_next
#axiomsClean stageE_fire
#axiomsClean scan_segment_runs_110
#axiomsClean genK27_scan_segment_runs
#axiomsClean scan32_segment_fails_110
#axiomsClean genK27_initial_fault_110
#print axioms genK27_initial_fault_110
#axiomsClean fireGroup_pending_from
#axiomsClean rinv_initial
#axiomsClean rinv_step
#axiomsClean genK27_run_rinv
#axiomsClean genK27_rosters_of_quiet
#axiomsClean genK27_rosters_quiet
#print axioms genK27_scan_segment_runs
#print axioms genK27_run_rinv
#print axioms genK27_rosters_quiet

end VeriTile.Bench.DeepEP.GeneratedK27Clear
