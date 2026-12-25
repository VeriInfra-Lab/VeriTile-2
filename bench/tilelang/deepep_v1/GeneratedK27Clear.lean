import bench.tilelang.deepep_v1.GeneratedK27Start
import VeriTile.Dist.Judgment

/-! # #2597 K27: CTA 0 past the `DC:36` arrival, and the initial `Fault` of the scan arm

UNSIGNED, CANDIDATE, NO CLAIM. No ledger row, signed statement or frozen definition changes.

- `genK27_scan_segment_none`, **`genK27_initial_fault`**: the start segment of a scan thread
  (CTA `b > 0`) never runs, so for every `N ≥ 1` and `C ≥ 1` the initial configuration of
  `genK27Launch` is a `Fault` (scan thread `(0, 1, 0)` is ready and has no step).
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

Not proved here: the patched-40 to patched-43 steps of CTA 0 (the acquire load, its write-back
and `T.sync_threads()`) and its finish; the clears' run itself (the DL-130 fill); `rosters`. -/

namespace VeriTile.Bench.DeepEP.GeneratedK27Clear
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.GeneratedK27 VeriTile.Bench.DeepEP.GeneratedK27Start
open private walk_flat_lib walk_nested_lib resume_cut from VeriTile.TileLang.Scale.CursorNested

/-! ## The initial `Fault` of the scan arm -/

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
until the front end admits the scan arm (`DC:47`, `DC:45`, `DC:52`). -/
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

/-- The frame of CTA 0 after the launch facts and `DC:31`. -/
def frame1 (N C M r tx : Nat) (σ : DistState) : Expr.Frame :=
  {frame0 N C M r 0 σ with
    names := (`tx, .integer (tx : Int)) ::
      (BlocksCut.countName `barrier_signal, .integer ((threadsOf N * N : Nat) : Int)) ::
      (BlocksCut.keyName `barrier_signal, .integer ((0 : Nat) : Int)) ::
      (SyncCut.threadsName, .integer ((threadsOf N : Nat) : Int)) ::
      (`num_recv_tokens, .integer (M : Int)) :: (`num_channels, .integer (C : Int)) ::
      (`num_ranks, .integer (N : Int)) :: (frame0 N C M r 0 σ).names}

/-- The program of thread `tx` of CTA `0` on rank `r`. -/
noncomputable def prog (plan : Ops.FillPlan) (N C M r tx : Nat) : AgentProgram (Except String Cursor) :=
  Nested.program (genArgs N C M r 0 tx).worker (genArgs N C M r 0 tx).signalRegion
    (genLib plan N C M r 0 tx)

theorem worker0_agent (N C M r tx : Nat) : (genArgs N C M r 0 tx).worker.agent = genAgent r 0 tx := by
  rw [ScaleArgs.worker_agent, genArgs_agent]

open private assign binary intOf from VeriTile.TileLang.DSL.Expr in
/-- The walk of a CTA-0 start cursor: the launch facts and `DC:31` run, `DC:35` selects the
clear arm, and the walk stops before `DC:36` with the clear arm left. -/
theorem genK27_cta0_walk (plan : Ops.FillPlan) {N C M r tx : Nat} (hr : r < N)
    (hcount : threadsOf N * N < 2 ^ 31) (hN : 32 * N < 2 ^ 31) (hC : C < 2 ^ 31)
    (hM : M < 2 ^ 31) (htx : tx < 2 ^ 31) (σ σ' : DistState) :
    (Nested.walk (genArgs N C M r 0 tx).worker (genArgs N C M r 0 tx).signalRegion
      (Cursor.start (frame0 N C M r 0 σ') (genBodyL N C M tx) []) (genLib plan N C M r 0 tx)).run
      ((Cursor.start (frame0 N C M r 0 σ') (genBodyL N C M tx) []).frame σ) =
      .ok (frame1 N C M r tx σ, k27Clear) := by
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
  unfold Nested.walk
  rw [if_pos (by rfl)]
  simp only [Cursor.start, genBodyL, fact, SyncCut.declareThreads, BlocksCut.declare, tidL,
    List.cons_append, List.nil_append, Nested.walkL, Nested.walkS, Nested.plain, k27Clear,
    Cursor.rendezvousCall]
  simp +decide only [Cursor.site, Macro.anyNested, Macro.anyNestedList, if_false, if_true,
    Bool.false_eq_true, Bool.or_false, Bool.or_true, Bool.true_or]
  simp +decide [Walk.seq, Walk.cond, Walk.leaf, LocalWord.writeback, Exec.stmtFx, Exec.stepFx, Fx.seq, Fx.ok,
    Expr.step, Expr.eval, assign, Cursor.frame, frame0, frame1, tensors, bind, Except.bind, pure,
    Except.pure, List.lookup, bx0, hN', hC', hM', ht', hT', hc', name_beq,
    BlocksCut.countName, BlocksCut.keyName, SyncCut.threadsName, binary, intOf, Nested.check,
    Nested.resume, Cursor.cutAfter, Cursor.rest, Cursor.resolveCut, Cursor.resolveRendezvous,
    Cursor.rendezvousSite, hag, genAgent, barrierView, BlocksCut.natOf, BlocksCut.countOf,
    BlocksCut.phaseOf, BlocksCut.peers, BlocksCut.Site.nextRelease, BlocksCut.wordsOf, Agent.rankOf,
    hr, hpos, Cursor.start, h1, h2, BlocksCut.roundEvent_eq _ _ _ _ _ hpos]

/-- UNSIGNED, CANDIDATE. **`DC:36` on CTA 0, arrival and return.** From its start cursor a CTA-0
thread issues the plain arrival on the rendezvous counter of key `0`; from the arrival's
continuation, in every state, the plain return at `T N * N` arrivals; and from the return's
continuation it is at `DC:37` (`k27ClearTail`) with no pending write-back, rendezvous phase `2`
and no word releases since the return. -/
theorem genK27_cta0_dc36 (plan : Ops.FillPlan) {N C M r tx : Nat} (hr : r < N)
    (hcount : threadsOf N * N < 2 ^ 31) (hN : 32 * N < 2 ^ 31) (hC : C < 2 ^ 31)
    (hM : M < 2 ^ 31) (htx : tx < 2 ^ 31) (σ σ' : DistState) :
    ∃ k1, (prog plan N C M r tx).next
        (.ok (Cursor.start (frame0 N C M r 0 σ') (genBodyL N C M tx) [])) σ =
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
  obtain ⟨k1, h1, hk⟩ := rendezvous_round_names (m := 0) (release := Bool.false)
    (ds := if tx < N then [tx] else []) (ctx := (genArgs N C M r 0 tx).worker)
    (layout := (genArgs N C M r 0 tx).signalRegion)
    (p := Nested.resume (Cursor.start (frame0 N C M r 0 σ') (genBodyL N C M tx) []) k27Clear)
    (f := frame1 N C M r tx σ) (ss := k27ClearTail) (view := barrierView N r) (extent := N)
    (stride := 1) (key := 0) (count := threadsOf N * N) rfl rfl
    (by simp +decide [frame1, frame0, tensors, List.lookup, name_beq]) rfl rfl rfl
    (by rw [hag]; rfl) (by rw [hag]; exact hr)
    (by simp +decide [BlocksCut.natOf, frame1, List.lookup, name_beq])
    (by simp +decide [BlocksCut.countOf, BlocksCut.natOf, frame1, hpos, hTN, hI1, hI2, List.lookup, name_beq,
      bind, Except.bind, pure, Except.pure])
    (by simp +decide [BlocksCut.phaseOf, frame1, frame0, tensors, List.lookup, name_beq])
    (by simp +decide [BlocksCut.wordsOf, frame1, frame0, tensors, List.lookup, name_beq])
    (by rw [hag]; rfl)
  have hw := genK27_cta0_walk plan hr hcount hN hC hM htx σ σ'
  refine ⟨k1, ?_, fun vs => ?_⟩
  · unfold prog
    show (((Nested.walk _ _ _ _).run _ >>= fun fr =>
      (Nested.resume _ fr.2).cutAfter _ _ fr.1).toOption.getD .finish) = _
    rw [hw]
    simp only [bind, Except.bind, h1, hag]
    simp [Except.toOption, BlocksCut.arrivalMode]
  obtain ⟨p1, hp1, hc1, ha1, h2⟩ := hk vs
  refine ⟨p1, hp1, hc1, ha1, fun σ1 => ?_⟩
  obtain ⟨k2, hk2, hw2⟩ := h2 σ1
  have hn1 : Macro.anyNestedList (Cursor.site p1.signals) p1.code = Bool.false := by rw [hc1]; rfl
  refine ⟨k2, ?_, fun ws => ?_⟩
  · unfold prog
    rw [nested_next_eq_lib _ _ _ hn1]
    simp only [Cursor.program, after_lib_of_code_nil hc1, ha1, bind, Except.bind, hk2, hag]
    simp [Except.toOption]
  obtain ⟨p2, hp2, ht, hsig, hpend, hterm, hn⟩ := hw2 ws
  refine ⟨p2, hp2, ht, hsig, hpend, hterm, ?_⟩
  rw [hn]
  rfl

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
        rw [nested_next_eq_lib _ _ _ hcode3]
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
    rw [nested_next_eq_lib _ _ _ hcode]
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
    rw [nested_next_eq_lib _ _ _ hc']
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
    (hM : M < 2 ^ 31) :
    (genK27Launch plan env σ₀ N C M).start (genAgent r 0 tx) =
        some (.ok (Cursor.start (frame0 N C M r 0 σ₀) (genBodyL N C M tx) [])) ∧
    (genK27Launch plan env σ₀ N C M).program (genAgent r 0 tx) = prog plan N C M r tx ∧
    ∀ σ, ∃ k1, (prog plan N C M r tx).next
        (.ok (Cursor.start (frame0 N C M r 0 σ₀) (genBodyL N C M tx) [])) σ =
      .emitGroup ⟨genAgent r 0 tx, .bump ⟨BlocksCut.counter 0, .add, 1, .plain⟩, .noValue⟩ [] k1 ∧
    ∀ vs, ∃ p1, k1 vs = .ok p1 ∧ ∀ σ1, ∃ k2, (prog plan N C M r tx).next (.ok p1) σ1 =
        .emitGroup ⟨genAgent r 0 tx, .wait (BlocksCut.counter 0) .ge (threadsOf N * N) .plain,
          .noValue⟩ [] k2 ∧
      ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ ∀ σ2 f,
        p2.after (genArgs N C M r 0 tx).worker σ2 (genLib plan N C M r 0 tx) = .ok f →
        RelThen plan N C M r tx (ArrRound plan N C M r tx fun p4 =>
          p4.todo = k27P40 ∧ p4.signals = [] ∧ p4.pending = none ∧ p4.terminal = none) p2 σ2 := by
  have hs := genK27_start plan env (M := M) hr hN hC (Nat.zero_le C) htx hσ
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
    (by rw [hn]; simp +decide [frame1, frame0, tensors, List.lookup, name_beq])
    (by rw [hn]; simp +decide [BlocksCut.natOf, frame1, List.lookup, name_beq])
    (by rw [hn]; simp +decide [BlocksCut.countOf, BlocksCut.natOf, frame1, hpos, hTN, hI1, hI2, List.lookup,
      name_beq, bind, Except.bind, pure, Except.pure])
    (by rw [hn]; simp +decide [BlocksCut.phaseOf, List.lookup, name_beq])
    (by rw [hn]; simp +decide [BlocksCut.wordsOf, List.lookup, name_beq])
    σ2 f hf
  exact RelThen.mono (fun q σ h => ArrRound.mono (fun p4 h4 => ⟨h4.1, h4.2.1, h4.2.2.1, h4.2.2.2.1⟩) h) h4

#axiomsClean genK27_scan_segment_none
#axiomsClean genK27_initial_fault
#axiomsClean rendezvous_round_names
#axiomsClean nested_next_eq_lib
#axiomsClean genK27_cta0_walk
#axiomsClean genK27_cta0_dc36
#axiomsClean clears_names
#axiomsClean dc39_after_names
#axiomsClean genK27_cta0_dc39
#axiomsClean genK27_cta0_to_p40

#print axioms genK27_initial_fault
#print axioms genK27_cta0_dc36
#print axioms genK27_cta0_dc39
#print axioms genK27_cta0_to_p40

end VeriTile.Bench.DeepEP.GeneratedK27Clear
