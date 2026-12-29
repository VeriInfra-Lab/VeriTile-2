import bench.tilelang.deepep_v1.GeneratedK23Wit

/-! # #2597 K23, round 89 B: the `tx = 0` tail `DD:115`–`DD:117`, and the `DD:114` order inside a CTA `bx ≥ 1`

UNSIGNED, CANDIDATE, NO CLAIM. It states no ledger result, changes no signed statement and no
frozen definition, and changes no earlier statement: every theorem here is new.

**Item 4, the `tx = 0` tail.** `DD:115`–`DD:117` is `if tx == 0: for i in serial(1, C):
channel_prefix_matrix[dst_rank, i] += channel_prefix_matrix[dst_rank, i - 1]`. It reads and writes
only the row `dst_rank = bx - 1` of `channel_prefix_matrix` on the thread's own rank. It runs
without error exactly as the `DD:74` loop does (`prefix73_run`): every cell it reads must hold an
int32 integer, and every partial sum of the int32 truncations must stay in int32 (the `T.add` of
`Expr.binary` errors outside it). That is the named input premise `K23CpmIn C r d σ`.
`genK23_tailB_walk0` proves the walk from `qB115` for `tx = 0` under it, with the prefix sums it
leaves and its frame; `genK23_tailB_seg0` is the same for the launch's program segment. The range
clause is needed: with int cells whose truncations sum past `2^31` the tail errors
(`tailB_run0_ovf`, satisfiable by `nw_ovf_witness`).

Where the premise comes from (reading, not proved here): each cell `[d, c]`, `c < C`, is written
by the `DD:113` store of the elected lane of warp `c % 4` of the same CTA, which stores an int32
integer (`iterC_step`). So the int typing would follow from those four stores once they precede
thread 0's tail (item 6 below, with the run-to-trace link of item 5). The int32 range of the
partial sums does not follow: the stored value is the `DD:111` warp sum, read from the exchange
cells, and `hx` fixes only their int typing. With the DL-158 values (`WarpShuffle.Faithful`) each
stored value would be a token count, nonnegative, with total at most `T < 2^31`; that is not used.

**Item 6, the `DD:114` order (D8) inside a CTA `bx ≥ 1`.** Follows `genK23_order70F`: the CTA
`(r, bx)` entries of the trace keep the roster discipline, their held waits are the run's, and
`k23_noLag` orders every member's arrival before a return. The run-to-trace link of the CTAs
`bx ≥ 1` (item 5, writer A) is the named hypothesis `K23LinkB`. Results:
- `genK23_order114`: in every run, a `DD:114` return of a thread of CTA `(r, bx)` comes after the
  `DD:114` arrival of every thread of that CTA;
- `genK23_hb114`: on the run's history, every occurrence of thread `t` before its `DD:114`
  arrival happens before (`HB`, at every cell) every occurrence of thread `tx` after its `DD:114`
  return, through the `RoundEdge` of the CTA phase object. With `t` a warp leader and `tx = 0`
  this orders the `DD:113` stores before the `DD:116` reads, so they are not a `DataRace`
  (`genK23_noRace114`).

**Round 90 B.**
- *Item 2: the positional premises are discharged.* An alternation invariant holds in every run of
  every launch (`Run.altInv`). The next step of a CTA `bx ≥ 1` start is `.finish` or the `DD:114`
  arrival at every memory (`genK23_startB_next_any`). So every segment of such a thread ran at
  its start (as its first segment), at `qB114`, or at `qB115` after its `DD:114` return
  (`genK23_stageInv`). `genK23_noRace114U` and `genK23_race_cta` use this with no positional
  premise. The `qB114` segment and the `qB115` segment of a thread `≠ 0` touch no cell
  (`genK23_seg114_writes`, `genK23_seg115_ne`). Inside a CTA `bx ≥ 1`, two segments can form a
  `DataRace` pair only if both are start segments (`genK23_race_cta`). Those start-against-start
  pairs are what is left of item 9.
- *Item 1: where `K23CpmIn` comes from.* The `DD:113` store writes an int cell holding the int32
  truncation of the thread's exchange cell (`s113_step`, `s111_s113`). Typing follows from int
  cells (`k23CpmIn_of_cells`). The range follows from token counts with total at most `T < 2^31`
  (`k23CpmIn_of_counts`). It does not follow from sizes, because the exchange cells are
  unconstrained inputs. Not proved: that the tail's memory holds the four stores (visibility).
-/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap

/-! ## Item 4: the `tx = 0` tail -/

/-- `DD:116`: `channel_prefix_matrix[dst_rank, i] += channel_prefix_matrix[dst_rank, i - 1]`. -/
def updT : Statement :=
  .update (.index `channel_prefix_matrix [.atIndex (.ident `dst_rank), .atIndex (.ident `i)]) .add
    (.index `channel_prefix_matrix [.atIndex (.ident `dst_rank), .atIndex (.binary .sub (.ident `i) (.integer 1))])

def bodyT : List Statement := [updT]

/-- `DD:116`'s loop `for i in T.serial(1, num_channels)`. -/
def loopT : Statement := .loop [`i] `T.serial [.pos (.integer 1), .pos (.ident `num_channels)] bodyT

def lT : LoopForm := ⟨.serial, [⟨`i, .integer 1, .ident `num_channels, .integer 1⟩], bodyT⟩

/-- Round 89. The tail of `bxRestW` is the `DD:115` guard around `loopT`. -/
theorem tailB_eq (tx : Nat) :
    (bxRestW tx).drop 3 = [.branch (.binary .eq (.ident `tx) (.integer 0)) [loopT] []] := rfl

open private intBound from VeriTile.TileLang.Exec.Stmt in
theorem loopPlanT {F : Expr.Frame} {C : Nat}
    (hk : F.names.lookup `num_channels = some (.integer (C : Int)))
    (hi : F.fixed.contains `i = Bool.false) :
    loopPlan F lT = .ok ((List.range (C - 1)).map fun (j : Nat) => [(`i, Expr.Scalar.integer ((j + 1 : Nat) : Int))]) := by
  have h1 : intBound F (.integer 1) = .ok 1 := by
    simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
  have hs : intBound F (.ident `num_channels) = .ok C := by
    simp [intBound, Expr.eval, hk, bind, Except.bind, pure, Except.pure]
  have hn : ¬ `i ∈ F.fixed := by simpa using hi
  have hd : ((C : Int) - 1).toNat = C - 1 := by omega
  have hfm : ∀ l : List Nat, List.flatMap (fun (a : Nat) => [(a : Int)]) l = l.map (fun (a : Nat) => (a : Int)) := by
    intro l; induction l <;> simp_all
  simp [loopPlan, loopPlanWith, lT, h1, hs, hn, hd, bind, Except.bind, pure, Except.pure]
  rw [hfm, List.map_map]
  exact List.map_congr_left (fun a _ => by simp [Int.add_comm])

/-- One iteration of `DD:116` (`i = k + 1`). -/
theorem iterT_step {ctx : Worker} {lib : Ops.Library} {F : Expr.Frame} {N C r d k : Nat} {m : DistState} {a b : Int}
    (hcp : F.names.lookup `channel_prefix_matrix = some (.region (view r "channel_prefix_matrix" [N, C])))
    (hd : F.names.lookup `dst_rank = some (.integer (d : Int)))
    (hdN : d < N) (hk : k + 1 < C) (hC : C < 2^31)
    (ha : (m.cell (cpmA C r d (k + 1))).readAs .int = some a)
    (hb : (m.cell (cpmA C r d k)).readAs .int = some b)
    (h0 : -2^31 ≤ nw a + nw b) (h1 : nw a + nw b < 2^31) :
    (Fx.scope [(`i, Expr.Scalar.integer ((k + 1 : Nat) : Int))] (stmtsFx ctx bodyT lib)).run {F with memory := m} =
      .ok {F with memory := m.putCell (cpmA C r d (k + 1)) (VeriTile.Triton.MemCell.of .int (nw a + nw b))} := by
  rw [Unroll.scope_run]
  have hcp' : (Unroll.enter {F with memory := m} `i (k + 1)).names.lookup `channel_prefix_matrix =
      some (.region (view r "channel_prefix_matrix" [N, C])) := (lookup_i (l := F.names) rfl).trans hcp
  have hd' : (Unroll.enter {F with memory := m} `i (k + 1)).names.lookup `dst_rank = some (.integer (d : Int)) :=
    (lookup_i (l := F.names) rfl).trans hd
  have hi' : (Unroll.enter {F with memory := m} `i (k + 1)).names.lookup `i = some (.integer ((k + 1 : Nat) : Int)) := by
    simp [Unroll.enter]
  have e1 := eval_idx2 (g := Unroll.enter {F with memory := m} `i (k + 1)) (R := N) (C := C) (i := d) (j := k + 1)
    (z := a) hcp' rfl rfl rfl (eval_ident hd') (eval_ident hi') hdN hk (by simpa [view, cpmA, Unroll.enter] using ha)
  have e2 := eval_idx2 (g := Unroll.enter {F with memory := m} `i (k + 1)) (R := N) (C := C) (i := d) (j := k)
    (z := b) hcp' rfl rfl rfl (eval_ident hd') (eval_sub1 hi' (by omega)) hdN (by omega)
    (by simpa [view, cpmA, Unroll.enter] using hb)
  have e3 := assign_idx2 (g := Unroll.enter {F with memory := m} `i (k + 1)) (R := N) (C := C) (i := d) (j := k + 1)
    (x := nw a + nw b) hcp' rfl rfl rfl (eval_ident hd') (eval_ident hi') hdN hk
  rw [show bodyT = [updT] from rfl, stmts_single, show stmtFx ctx updT lib = stepFx updT from rfl]
  have c0 : (-2147483648 : Int) ≤ nw a + nw b := by simpa using h0
  have c1 : nw a + nw b < 2147483648 := by simpa using h1
  rw [stepFx_run', updT, Expr.step, e1]
  simp only [bind, Except.bind, e2, binary_add c0 c1, e3]
  simp [Unroll.enter, nw_of h0 h1, view, cpmA]

theorem cpmA_ne {C r d j j' : Nat} (h : j ≠ j') : cpmA C r d j ≠ cpmA C r d j' := by
  intro e
  have := congrArg Addr.offset e
  simp only [cpmA] at this
  omega

/-- The `DD:116` loop invariant after `k` iterations. -/
def InvT (C r d : Nat) (z : Nat → Int) (m : DistState) (k : Nat) : Prop :=
  ∀ j < C, ∃ v, (m.cell (cpmA C r d j)).readAs .int = some v ∧
    nw v = if j ≤ k then psum (fun j => nw (z j)) (j + 1) else nw (z j)

theorem foldT {ctx : Worker} {lib : Ops.Library} {F : Expr.Frame} {N C r d : Nat} {z : Nat → Int}
    (hcp : F.names.lookup `channel_prefix_matrix = some (.region (view r "channel_prefix_matrix" [N, C])))
    (hd : F.names.lookup `dst_rank = some (.integer (d : Int)))
    (hdN : d < N) (hC : C < 2^31)
    (hz : ∀ j < C, (F.memory.cell (cpmA C r d j)).readAs .int = some (z j))
    (hs : ∀ k ≤ C, In32 (psum (fun j => nw (z j)) k)) :
    ∀ n, n + 1 ≤ C → ∃ m, ((List.range n).map fun (j : Nat) => [(`i, Expr.Scalar.integer ((j + 1 : Nat) : Int))]).foldlM
        (fun acc x => (Fx.scope x (stmtsFx ctx bodyT lib)).run acc) F = .ok {F with memory := m} ∧
      InvT C r d z m n ∧ ∀ p : Addr, p.region ≠ ⟨"channel_prefix_matrix"⟩ → m.cell p = F.memory.cell p
  | 0, _ => ⟨F.memory, rfl, fun j hj => ⟨z j, hz j hj, by
      by_cases h : j = 0
      · subst h; simp [psum]
      · rw [if_neg (by omega)]⟩, fun _ _ => rfl⟩
  | n + 1, hn => by
    obtain ⟨m, hm, hinv, hkeep⟩ := foldT hcp hd hdN hC hz hs n (by omega)
    obtain ⟨a, ha, ea⟩ := hinv (n + 1) (by omega)
    obtain ⟨b, hb, eb⟩ := hinv n (by omega)
    rw [if_neg (by omega)] at ea
    rw [if_pos (le_refl _)] at eb
    have hsum : nw a + nw b = psum (fun j => nw (z j)) (n + 2) := by
      rw [ea, eb]; simp only [psum]; ring
    obtain ⟨h0, h1⟩ := hs (n + 2) hn
    rw [← hsum] at h0 h1
    refine ⟨m.putCell (cpmA C r d (n + 1)) (VeriTile.Triton.MemCell.of .int (nw a + nw b)), ?_, ?_, ?_⟩
    · rw [List.range_succ, List.map_append, List.foldlM_append, hm]
      simp only [List.map_cons, List.map_nil, List.foldlM_cons, List.foldlM_nil, ok_bind']
      rw [iterT_step hcp hd hdN (by omega) hC ha hb h0 h1]
      rfl
    · intro j hj
      by_cases e : j = n + 1
      · subst e
        refine ⟨nw a + nw b, by simp, ?_⟩
        rw [nw_of h0 h1, if_pos (le_refl _), hsum]
      · rw [DistState.cell_putCell_ne _ (cpmA_ne e)]
        obtain ⟨v, hv, ev⟩ := hinv j hj
        refine ⟨v, hv, ?_⟩
        rw [ev]
        by_cases hj' : j ≤ n
        · rw [if_pos hj', if_pos (by omega)]
        · rw [if_neg hj', if_neg (by omega)]
    · intro p hp
      rw [DistState.cell_putCell_ne _ (fun e => hp (by rw [e]; rfl)), hkeep p hp]

/-- **Named input premise `K23CpmIn C r d σ`** (round 89, item 4). The row `d` of
`channel_prefix_matrix` on rank `r` holds int32 integers `z 0, …, z (C - 1)` at `σ`, and every
partial sum of their int32 truncations, `nw (z 0) + ⋯ + nw (z (k - 1))` for `k ≤ C`, lies in
int32. These are exactly the conditions under which the `DD:116` loop runs without error. -/
def K23CpmIn (C r d : Nat) (σ : DistState) : Prop :=
  ∃ z : Nat → Int, (∀ j < C, (σ.cell (cpmA C r d j)).readAs .int = some (z j)) ∧
    ∀ k ≤ C, In32 (psum (fun j => nw (z j)) k)

open private binary from VeriTile.TileLang.DSL.Expr in
/-- Round 89. The `DD:115` guard `tx == 0` is true for thread `0`. -/
theorem eval_tx0_true {f : Expr.Frame} (h : f.names.lookup `tx = some (.integer 0)) :
    Expr.eval f (.binary .eq (.ident `tx) (.integer 0)) = .ok (.boolean Bool.true) := by
  have e : Expr.eval f (.binary .eq (.ident `tx) (.integer 0)) = binary f.floats .eq (.integer 0) (.integer 0) := by
    simp [Expr.eval, h]
  rw [e]
  rfl

/-- CANDIDATE (round 89). **The `DD:115`–`DD:117` tail runs for `tx = 0`** on any frame that names
`channel_prefix_matrix`, `dst_rank = d < N`, `num_channels = C` and `tx = 0`, with `i` free, under
`K23CpmIn C r d` at its memory: it leaves the prefix sums in row `d` and changes no other region. -/
theorem tailB_run0 {ctx : Worker} {lib : Ops.Library} {f : Expr.Frame} {N C r d tx' : Nat}
    (hcp : f.names.lookup `channel_prefix_matrix = some (.region (view r "channel_prefix_matrix" [N, C])))
    (hd : f.names.lookup `dst_rank = some (.integer (d : Int)))
    (hk : f.names.lookup `num_channels = some (.integer (C : Int)))
    (ht : f.names.lookup `tx = some (.integer 0))
    (hi : f.fixed.contains `i = Bool.false) (hdN : d < N) (hC : C < 2^31)
    (hin : K23CpmIn C r d f.memory) :
    ∃ m, (stmtsFx ctx ((bxRestW tx').drop 3) lib).run f = .ok {f with memory := m} ∧
      (∃ z : Nat → Int, (∀ j < C, (f.memory.cell (cpmA C r d j)).readAs .int = some (z j)) ∧
        ∀ j < C, ∃ v, (m.cell (cpmA C r d j)).readAs .int = some v ∧ nw v = psum (fun j => nw (z j)) (j + 1)) ∧
      ∀ p : Addr, p.region ≠ ⟨"channel_prefix_matrix"⟩ → m.cell p = f.memory.cell p := by
  obtain ⟨z, hz, hs⟩ := hin
  rw [tailB_eq, stmts_single, branch_run (eval_tx0_true ht), if_pos rfl, stmts_single]
  by_cases hC0 : C = 0
  · subst hC0
    refine ⟨f.memory, ?_, ⟨z, hz, fun j hj => absurd hj (by omega)⟩, fun _ _ => rfl⟩
    show loopPlan f lT >>= (fun plan => (Fx.iter (fun b => Fx.scope b (stmtsFx ctx bodyT lib)) plan).run f) = _
    rw [loopPlanT hk hi, ok_bind', Fx.iter_run]
    rfl
  · obtain ⟨m, hm, hinv, hkeep⟩ := foldT (ctx := ctx) (lib := lib) hcp hd hdN hC hz hs (C - 1) (by omega)
    refine ⟨m, ?_, ⟨z, hz, fun j hj => ?_⟩, hkeep⟩
    · show loopPlan f lT >>= (fun plan => (Fx.iter (fun b => Fx.scope b (stmtsFx ctx bodyT lib)) plan).run f) = _
      rw [loopPlanT hk hi, ok_bind', Fx.iter_run]
      exact hm
    · obtain ⟨v, hv, ev⟩ := hinv j hj
      exact ⟨v, hv, by rw [ev, if_pos (by omega)]⟩

/-- CANDIDATE (round 89, item 4). **The walk from `qB115` for `tx = 0`**: under `K23CpmIn C r (bx - 1)`
at the memory, the `DD:115`–`DD:117` tail runs without error, the walk ends with nothing left, row
`bx - 1` of `channel_prefix_matrix` holds the prefix sums, and no other region changes. -/
theorem genK23_tailB_walk0 {N E C A T r bx : Nat} {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} (hbx : bx < N + 1) (h1 : 1 ≤ bx) (hC : C < 2^31) (σ : DistState)
    (hin : K23CpmIn C r (bx - 1) σ) :
    ∃ m, (Nested.walk ctx layout (qB115 N E C A T r bx 0) lib).run ((qB115 N E C A T r bx 0).frame σ) =
        .ok ({(qB115 N E C A T r bx 0).frame σ with memory := m}, []) ∧
      (∃ z : Nat → Int, (∀ j < C, (σ.cell (cpmA C r (bx - 1) j)).readAs .int = some (z j)) ∧
        ∀ j < C, ∃ v, (m.cell (cpmA C r (bx - 1) j)).readAs .int = some v ∧ nw v = psum (fun j => nw (z j)) (j + 1)) ∧
      ∀ p : Addr, p.region ≠ ⟨"channel_prefix_matrix"⟩ → m.cell p = σ.cell p := by
  obtain ⟨m, hrun, hval, hkeep⟩ := tailB_run0 (ctx := ctx) (lib := lib) (f := (qB115 N E C A T r bx 0).frame σ)
    (N := N) (tx' := 0) rfl rfl rfl rfl rfl (by omega) hC hin
  refine ⟨m, ?_, hval, hkeep⟩
  have hn : Macro.anyNestedList (Cursor.site (qB115 N E C A T r bx 0).signals) (qB115 N E C A T r bx 0).code =
      Bool.false := rfl
  unfold Nested.walk
  rw [if_neg (by rw [hn]; decide)]
  simp only [Nested.flat, Cursor.checkedEffect, Cursor.effect, Cursor.localPrefix, hn, Bool.false_eq_true, if_false,
    LocalWord.writeback, Fx.seq, Fx.ok, Fx.cond]
  simp only [bind, Except.bind]
  simp only [show (qB115 N E C A T r bx 0).pending = none from rfl]
  rw [show (qB115 N E C A T r bx 0).code = (bxRestW 0).drop 3 from rfl, hrun]
  rfl

/-- CANDIDATE (round 89, item 4). **The `tx = 0` tail segment of the generated launch runs**: the
program segment of thread `0` of CTA `bx ≥ 1` at `qB115` succeeds at every memory with
`K23CpmIn C r (bx - 1)`, with the memory of `genK23_tailB_walk0`. -/
theorem genK23_tailB_seg0 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1) (hC : C < 2^31) (σ : DistState)
    (hin : K23CpmIn C r (bx - 1) σ) :
    ∃ m, (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx 0)).segment
        (.ok (qB115 N E C A T r bx 0))).run σ = some m ∧
      (∃ z : Nat → Int, (∀ j < C, (σ.cell (cpmA C r (bx - 1) j)).readAs .int = some (z j)) ∧
        ∀ j < C, ∃ v, (m.cell (cpmA C r (bx - 1) j)).readAs .int = some v ∧ nw v = psum (fun j => nw (z j)) (j + 1)) ∧
      ∀ p : Addr, p.region ≠ ⟨"channel_prefix_matrix"⟩ → m.cell p = σ.cell p := by
  obtain ⟨m, hw, hval, hkeep⟩ := genK23_tailB_walk0 (E := E) (A := A) (T := T)
    (ctx := (genArgs N E C T r bx 0).worker) (layout := (genArgs N E C T r bx 0).signalRegion)
    (lib := genLib plan N E C T r bx 0) hbx h1 hC σ hin
  refine ⟨m, ?_, hval, hkeep⟩
  rw [genK23_program plan env σ₀ hr hbx (by norm_num),
    (program_eq_hides _ _ _ (rfl : hidesL (qB115 N E C A T r bx 0).signals Bool.false
      (qB115 N E C A T r bx 0).todo = Bool.false)).1]
  show ((Nested.walk _ _ (qB115 N E C A T r bx 0) _).fx.run ((qB115 N E C A T r bx 0).frame σ)).toOption.map
    (·.memory) = _
  have e : (Nested.walk (genArgs N E C T r bx 0).worker (genArgs N E C T r bx 0).signalRegion
      (qB115 N E C A T r bx 0) (genLib plan N E C T r bx 0)).fx.run ((qB115 N E C A T r bx 0).frame σ) =
      Prod.fst <$> (Nested.walk (genArgs N E C T r bx 0).worker (genArgs N E C T r bx 0).signalRegion
      (qB115 N E C A T r bx 0) (genLib plan N E C T r bx 0)).run ((qB115 N E C A T r bx 0).frame σ) := rfl
  rw [e, hw]
  rfl

/-! ## Item 6: the `DD:114` order (D8) inside a CTA `bx ≥ 1` -/

/-- Round 89. The agents of CTA `(r, bx)`. -/
def ctaB (r bx : Nat) (a : Agent) : Bool := decide (a.cta? = some ⟨r, [bx]⟩)

/-- Round 89. The phase object of the `DD:114` barrier of CTA `(r, bx)`. -/
abbrev c114 (r bx : Nat) : Counter := SyncCut.phaseObject ⟨r, [bx]⟩ 128

/-- **Named hypothesis `K23LinkB` (item 5, writer A; not proved here).** In a trace `tr`, the
entries of every thread of every CTA `bx ≥ 1` are a prefix of its two `DD:114` halves
`k23SegB`. Used here for the trace of the run at hand. -/
def K23LinkB (N : Nat) (tr : Trace) : Prop :=
  ∀ r bx tx, r < N → 1 ≤ bx → bx < N + 1 → tx < 128 → ownOf (genAgent r bx tx) tr <+: k23SegB r bx tx

/-- Round 89. Every trace entry of a run is by a thread of the launch. -/
theorem genK23_trace_agent (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σ : DistState} {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    ∀ y ∈ f.trace, ∃ r bx tx, r < N ∧ bx < N + 1 ∧ tx < 128 ∧ y.1 = genAgent r bx tx := by
  intro y hy
  have hy' : y ∈ f.history.filterMap Occurrence.event? := hy
  obtain ⟨o, ho, hoy⟩ := List.mem_filterMap.1 hy'
  cases o with
  | segment => simp [Occurrence.event?] at hoy
  | delivered a t v => exact absurd rfl (genK23_noDelivered plan env σ₀ hN run _ ho a t v)
  | issued a x =>
    simp only [Occurrence.event?, Option.some.injEq] at hoy
    subst hoy
    obtain ⟨h, t, k, hw, hx⟩ := (run_reach run).2 _ ho
    have hact := genK23_ownActor_all plan env σ₀ N E C A T a h t k hw x hx
    obtain ⟨pc0, hs0⟩ := pcReach_started hw
    obtain ⟨r, bx, tx, hr, hbx, htx, rfl⟩ := genK23_start_some hs0
    exact ⟨r, bx, tx, hr, hbx, htx, hact⟩

/-- Round 89. Under `K23Roster`, the roster of `c114 r bx` is exactly the 128 threads of CTA
`(r, bx)`. -/
theorem k23_roster114 {P : Type} {l : Launch P} {N r bx : Nat} (hro : K23Roster N l) (hr : r < N)
    (hbx : bx < N + 1) :
    ∃ L, l.roster (c114 r bx) = some L ∧ L.Nodup ∧ L.length = 128 ∧ l.initialCount (c114 r bx) = 0 ∧
      (∀ tx, tx < 128 → genAgent r bx tx ∈ L) ∧ ∀ a ∈ L, ∃ tx, tx < 128 ∧ a = genAgent r bx tx := by
  obtain ⟨L, h1, h2, h3, h4, h5⟩ := hro.2 r bx hr hbx
  refine ⟨L, h1, h2, h3, h4, h5, ?_⟩
  have hM : ((List.range 128).map (genAgent r bx)).Nodup :=
    List.Nodup.map (fun _ _ e => (genAgent_inj e).2.2) List.nodup_range
  have hsub : (List.range 128).map (genAgent r bx) ⊆ L := by
    intro a ha
    obtain ⟨t, ht, rfl⟩ := List.mem_map.1 ha
    exact h5 t (List.mem_range.1 ht)
  have hperm := (List.subperm_of_subset hM hsub).perm_of_length_le (by simp [h3])
  intro a ha
  obtain ⟨t, ht, rfl⟩ := List.mem_map.1 (hperm.symm.subset ha)
  exact ⟨t, List.mem_range.1 ht, rfl⟩

theorem mem_k23SegB {r bx tx : Nat} {y : Agent × Event} (h : y ∈ k23SegB r bx tx) :
    y = (genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 0) ∨ y = (genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 1) := by
  simpa [k23SegB] using h

theorem half0_eq (r bx : Nat) :
    SyncCut.half ⟨r, [bx]⟩ 128 0 = .bump ⟨c114 r bx, .add, 1, .atomic .cta .release⟩ := by
  simp [SyncCut.half]

theorem half1_eq (r bx : Nat) :
    SyncCut.half ⟨r, [bx]⟩ 128 1 = .wait (c114 r bx) .ge 128 (.atomic .cta .acquire) := by
  simp [SyncCut.half]

theorem c114_barrier (r bx : Nat) : (c114 r bx).IsBarrier := by
  simp [c114, SyncCut.phaseObject, Counter.IsBarrier]

theorem c114_inj {r bx r' bx' : Nat} (h : c114 r' bx' = c114 r bx) : r' = r ∧ bx' = bx := by
  simp [c114, SyncCut.phaseObject] at h
  exact h

/-- CANDIDATE (round 89). **The roster discipline of one CTA `bx ≥ 1` thread's `DD:114` halves.** -/
theorem k23SegB_disc {P : Type} {l : Launch P} {N r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128)
    (hro : K23Roster N l) : RosterDiscipline l (k23SegB r bx tx) := by
  obtain ⟨L, hL, nd, len, init, mem, -⟩ := k23_roster114 hro hr hbx
  have a0 := mem tx htx
  apply RosterDiscipline.of_entries
  intro i hi c hc
  simp [k23SegB] at hi
  interval_cases i
  · refine ⟨fun b hb hcb => ?_, fun cmp n m members hw _ => ?_⟩
    · simp only [k23SegB, List.getElem_cons_zero, half0_eq, Event.bump?, Option.some.injEq] at hb
      subst hb
      subst hcb
      exact ⟨L, _, hL, nd, init, a0, rfl, .inl (by simp [Trace.arrivals])⟩
    · simp [k23SegB, half0_eq] at hw
  · refine ⟨fun b hb _ => ?_, fun cmp n m members hw hm => ?_⟩
    · simp [k23SegB, half1_eq, Event.bump?] at hb
    · simp only [k23SegB, List.getElem_cons_succ, List.getElem_cons_zero, half1_eq, Event.wait.injEq] at hw
      obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
      rw [hL] at hm
      cases hm
      refine ⟨a0, rfl, ?_, ?_⟩
      · simp [Trace.arrivals, k23SegB, half0_eq, Event.bump?]
      · simp [Trace.arrivals, k23SegB, half0_eq, Event.bump?, len]

/-- CANDIDATE (round 89). **Every trace entry that writes `c114 r bx` is a `DD:114` arrival of a
thread of CTA `(r, bx)`**, in every run from the int32 range, given `K23LinkB` for its trace. The
CTA 0 entries are excluded by the proved CTA 0 roster chain (`genK23_cta0_rosters_range_closed`)
and `K23Roster` (the roster of `c114 r bx` is CTA `(r, bx)`); the other CTAs `bx' ≥ 1` emit only
their own `DD:114` halves (`K23LinkB`). -/
theorem genK23_phase114 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) {r bx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1) :
    ∀ y ∈ f.trace, ∀ b, y.2.bump? = some b → b.counter = c114 r bx →
      ∃ t, t < 128 ∧ y = (genAgent r bx t, SyncCut.half ⟨r, [bx]⟩ 128 0) := by
  intro y hy b hb hc
  obtain ⟨r', bx', t', hr', hbx', ht', hy1⟩ := genK23_trace_agent plan env σ₀ hN run y hy
  obtain ⟨L, hL, -, -, -, -, memL⟩ := k23_roster114 hro hr hbx
  rcases Nat.eq_zero_or_pos bx' with h0 | hpos
  · subst h0
    have disc0 := genK23_cta0_rosters_range_closed plan env σ₀ hN hS hP hNE hro hR run
    have hyf : y ∈ f.trace.filter (fun y => cta0Agent y.1) :=
      List.mem_filter.2 ⟨hy, by rw [hy1]; rfl⟩
    obtain ⟨p1, p2, e⟩ := List.append_of_mem hyf
    obtain ⟨members, m, hm, -, -, hmem, -⟩ := (disc0 p1 y p2 e (c114 r bx) (c114_barrier r bx)).1 b hb hc
    rw [hL] at hm
    cases hm
    obtain ⟨t, -, ht⟩ := memL _ hmem
    rw [hy1] at ht
    have := (genAgent_inj ht).2.1
    omega
  · have hyo : y ∈ ownOf (genAgent r' bx' t') f.trace := List.mem_filter.2 ⟨hy, by simp [hy1]⟩
    rcases mem_k23SegB ((hlink r' bx' t' hr' hpos hbx' ht').subset hyo) with e | e
    · subst e
      simp only [half0_eq, Event.bump?, Option.some.injEq] at hb
      subst hb
      obtain ⟨rfl, rfl⟩ := c114_inj hc
      exact ⟨t', ht', rfl⟩
    · subst e
      simp [half1_eq, Event.bump?] at hb

/-- CANDIDATE (round 89, item 6). **The `DD:114` order (D8) inside a CTA `bx ≥ 1`**: in every run
from the int32 range, given `K23LinkB` for its trace, a `DD:114` return of thread `tx` of CTA
`(r, bx)` comes after the `DD:114` arrival of every thread of that CTA. As `genK23_order70F`: the
CTA `(r, bx)` entries keep the roster discipline (`k23SegB_disc`, `K23LinkB`), their held waits on
`c114 r bx` are the run's (`Run.waits_held`, `k23_value_filter` with `genK23_phase114`), and
`k23_noLag` puts every member's arrival before the return. -/
theorem genK23_order114 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) {r bx tx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1)
    {pre post : Trace} (tr : f.trace = pre ++ (genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 1) :: post) :
    ∀ t, t < 128 → (genAgent r bx t, SyncCut.half ⟨r, [bx]⟩ 128 0) ∈ pre := by
  obtain ⟨L, hL, -, len, -, memL, inL⟩ := k23_roster114 hro hr hbx
  have hown := genK23_phase114 plan env σ₀ hN hS hP hNE hro hR run hlink hr h1 hbx
  let X := f.trace.filter (fun y => ctaB r bx y.1)
  have disc : RosterDiscipline (genK23Launch plan env σ₀ N E C A T) X := by
    apply RosterDiscipline.of_actors
    intro a
    by_cases hq : X.filter (fun y => decide (y.1 = a)) = []
    · rw [hq]; exact RosterDiscipline.of_quiet (by simp)
    · obtain ⟨y, hy⟩ := List.exists_mem_of_ne_nil _ hq
      obtain ⟨hyX, hya⟩ := List.mem_filter.1 hy
      obtain ⟨hyt, hyc⟩ := List.mem_filter.1 hyX
      obtain ⟨r', bx', t', hr', hbx', ht', hy1⟩ := genK23_trace_agent plan env σ₀ hN run y hyt
      have ha : a = genAgent r' bx' t' := by rw [← of_decide_eq_true hya, hy1]
      subst ha
      rw [hy1] at hyc
      simp [ctaB, genAgent] at hyc
      obtain ⟨rfl, rfl⟩ := hyc
      have e : X.filter (fun y => decide (y.1 = genAgent r bx t')) = ownOf (genAgent r bx t') f.trace := by
        simp only [X, ownOf, List.filter_filter]
        congr 1
        funext z
        by_cases hz : z.1 = genAgent r bx t'
        · simp [hz, ctaB, genAgent, Agent.cta?]
        · simp [hz]
      rw [e]
      exact (k23SegB_disc hr hbx ht' hro).of_prefix (hlink r bx t' hr h1 hbx ht')
  have hheld : ∀ pre' a cmp n m post', X = pre' ++ (a, .wait (c114 r bx) cmp n m) :: post' →
      cmp.holds (Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount pre' (c114 r bx)) n := by
    intro pre' a cmp n m post' e
    obtain ⟨pre0, post0, e0, hf⟩ := k23_filter_split e
    have held := Run.waits_held run e0 (by intro p h; simp [c114, SyncCut.phaseObject] at h)
    rw [← hf, k23_value_filter]
    · exact held
    · intro y hy hc b hb hcb
      have hyt : y ∈ f.trace := by rw [e0]; exact List.mem_append_left _ hy
      obtain ⟨t, -, rfl⟩ := hown y hyt b hb hcb
      simp [ctaB, genAgent, Agent.cta?] at hc
  have trX : X = pre.filter (fun y => ctaB r bx y.1) ++
      (genAgent r bx tx, .wait (c114 r bx) .ge 128 (.atomic .cta .acquire)) :: post.filter (fun y => ctaB r bx y.1) := by
    simp only [X]
    rw [tr, List.filter_append, List.filter_cons_of_pos (by simp [ctaB, genAgent, Agent.cta?]), half1_eq]
  obtain ⟨-, -, hpos, -⟩ := (disc _ _ _ trX _ (c114_barrier r bx)).2 .ge 128 _ L rfl hL
  intro t ht
  have lag := k23_noLag disc hheld (c114_barrier r bx) hL _ _ .ge _ _ _ trX (genAgent r bx t) (memL t ht)
  dsimp only at hpos lag
  have hp : 0 < Trace.arrivals (pre.filter fun y => ctaB r bx y.1) (genAgent r bx t) (c114 r bx) := by omega
  obtain ⟨y, hy, hyc⟩ := List.countP_pos_iff.1 hp
  simp only [decide_eq_true_eq] at hyc
  obtain ⟨hy1, hyb⟩ := hyc
  obtain ⟨b, hb, hbc⟩ := Option.map_eq_some_iff.1 hyb
  have hyp : y ∈ pre := (List.mem_filter.1 hy).1
  obtain ⟨t', -, rfl⟩ := hown y (by rw [tr]; exact List.mem_append_left _ hyp) b hb hbc
  have := (genAgent_inj hy1).2.2
  subst this
  exact hyp

/-! ## Item 6 on the history: the `RoundEdge` of `DD:114` -/

/-- Round 89. In a run, the actor of every issued occurrence is its program agent. -/
theorem genK23_issued_actor (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} {σ : DistState} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    ∀ a x, Occurrence.issued a x ∈ f.history → x.actor = a := by
  intro a x ho
  obtain ⟨h, t, k, hw, hx⟩ := (run_reach run).2 _ ho
  exact genK23_ownActor_all plan env σ₀ N E C A T a h t k hw x hx

/-- Round 89. The trace split at a history position. -/
theorem trace_split_at {h : History} {n : Nat} {o : Occurrence} (hn : h[n]? = some o) :
    h.filterMap Occurrence.event? =
      (h.take n).filterMap Occurrence.event? ++ (o.event?.toList ++ (h.drop (n + 1)).filterMap Occurrence.event?) := by
  have e : h = h.take n ++ o :: h.drop (n + 1) := by
    obtain ⟨hlt, rfl⟩ := List.getElem?_eq_some_iff.1 hn
    rw [← List.drop_eq_getElem_cons hlt, List.take_append_drop]
  conv_lhs => rw [e]
  rw [List.filterMap_append, List.filterMap_cons]
  cases o.event? <;> simp

theorem take_succ_filterMap {h : History} {n : Nat} {o : Occurrence} (hn : h[n]? = some o) :
    (h.take (n + 1)).filterMap Occurrence.event? = (h.take n).filterMap Occurrence.event? ++ o.event?.toList := by
  rw [List.take_add_one, hn, List.filterMap_append]
  cases he : o.event? <;> simp [he]

/-- Round 89. Before its `DD:114` arrival a CTA `bx ≥ 1` thread has no entry (`K23LinkB`). -/
theorem own_nil_before114 {N r bx t : Nat} {T R tr : Trace} (hlink : K23LinkB N tr) (hr : r < N) (h1 : 1 ≤ bx)
    (hbx : bx < N + 1) (ht : t < 128)
    (e : tr = T ++ (genAgent r bx t, SyncCut.half ⟨r, [bx]⟩ 128 0) :: R) : ownOf (genAgent r bx t) T = [] := by
  have hp := hlink r bx t hr h1 hbx ht
  rw [e] at hp
  simp only [ownOf, List.filter_append] at hp
  unfold ownOf
  generalize T.filter (fun y => decide (y.1 = genAgent r bx t)) = O at hp ⊢
  match O, hp with
  | [], _ => rfl
  | [_], hp =>
    obtain ⟨u, hu⟩ := hp
    simp [k23SegB] at hu
    exact absurd hu.2.1 (by rw [half0_eq, half1_eq]; simp)
  | _ :: _ :: _, hp =>
    have := hp.length_le
    simp [k23SegB] at this

theorem half01_ne (r bx : Nat) : SyncCut.half ⟨r, [bx]⟩ 128 0 ≠ SyncCut.half ⟨r, [bx]⟩ 128 1 := by
  rw [half0_eq, half1_eq]; simp

/-- Round 89. A history position whose event is a `DD:114` half of a thread is an issued
occurrence of that thread's program. -/
theorem genK23_prog_of_event (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} {σ : DistState} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    {n : Nat} {g : Agent} {ev : Event} (hev : ∀ t', ev ≠ .complete t')
    (hn : (f.history[n]? >>= Occurrence.event?) = some (g, ev)) :
    ∃ o, f.history[n]? = some o ∧ o.event? = some (g, ev) ∧ o.program? = some g := by
  obtain ⟨o, ho, he⟩ := Option.bind_eq_some_iff.1 hn
  refine ⟨o, ho, he, ?_⟩
  have hm : o ∈ f.history := List.mem_of_getElem? ho
  cases o with
  | segment => simp [Occurrence.event?] at he
  | delivered a t' v =>
    simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at he
    exact absurd he.2.symm (hev t')
  | issued a x =>
    simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at he
    rw [genK23_issued_actor plan env σ₀ run a x hm] at he
    simp [Occurrence.program?, he.1]

/-- CANDIDATE (round 89, item 6). **The `DD:114` barrier orders a CTA `bx ≥ 1` on the history
(D8)**: in every run from the int32 range, given `K23LinkB` for its trace, if `ia` is the
`DD:114` arrival of thread `t` and `jr` the `DD:114` return of thread `tx` of CTA `(r, bx)`, then
every occurrence `i < ia` of thread `t` happens before every occurrence `j > jr` of thread `tx`
(`HB` at every cell `p`): program order to `ia`, the `RoundEdge` of `c114 r bx` from `ia` to `jr`
(with `ia < jr` proved), program order from `jr`. -/
theorem genK23_hb114 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) {r bx t tx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1)
    (ht : t < 128) (htx : tx < 128) {ia jr i j : Nat}
    (hia : (f.history[ia]? >>= Occurrence.event?) = some (genAgent r bx t, SyncCut.half ⟨r, [bx]⟩ 128 0))
    (hjr : (f.history[jr]? >>= Occurrence.event?) = some (genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 1))
    (hi : (f.history[i]? >>= Occurrence.program?) = some (genAgent r bx t)) (hii : i < ia)
    (hj : (f.history[j]? >>= Occurrence.program?) = some (genAgent r bx tx)) (hjj : jr < j) (p : Addr) :
    HB (genK23Launch plan env σ₀ N E C A T) f.history p i j := by
  obtain ⟨L, hL, nd, len, init, memL, inL⟩ := k23_roster114 hro hr hbx
  have hown := genK23_phase114 plan env σ₀ hN hS hP hNE hro hR run hlink hr h1 hbx
  obtain ⟨oa, hoa, hea, hpa⟩ := genK23_prog_of_event plan env σ₀ run
    (by intro t' e; rw [half0_eq] at e; cases e) hia
  obtain ⟨ob, hob, heb, hpb⟩ := genK23_prog_of_event plan env σ₀ run
    (by intro t' e; rw [half1_eq] at e; cases e) hjr
  obtain ⟨oi, hoi, hpi⟩ := Option.bind_eq_some_iff.1 hi
  obtain ⟨oj, hoj, hpj⟩ := Option.bind_eq_some_iff.1 hj
  have trA := trace_split_at hoa
  have trB := trace_split_at hob
  rw [hea] at trA
  rw [heb] at trB
  simp only [Option.toList_some, List.singleton_append] at trA trB
  have hnilA := own_nil_before114 hlink hr h1 hbx ht trA
  have ord := genK23_order114 plan env σ₀ hN hS hP hNE hro hR run hlink hr h1 hbx trB
  -- `ia < jr`
  have hlt : ia < jr := by
    rcases Nat.lt_trichotomy ia jr with h | h | h
    · exact h
    · subst h
      rw [hoa] at hob
      cases hob
      rw [hea] at heb
      simp only [Option.some.injEq, Prod.mk.injEq] at heb
      exact absurd heb.2 (half01_ne r bx)
    · have hpre : (f.history.take jr).filterMap Occurrence.event? <+: (f.history.take ia).filterMap Occurrence.event? := by
        have : f.history.take jr <+: f.history.take ia := List.take_prefix_take_left (by omega)
        exact this.filterMap _
      have hm := hpre.subset (ord t ht)
      have : (genAgent r bx t, SyncCut.half ⟨r, [bx]⟩ 128 0) ∈ ownOf (genAgent r bx t)
          ((f.history.take ia).filterMap Occurrence.event?) := List.mem_filter.2 ⟨hm, by simp⟩
      rw [hnilA] at this
      cases this
  have re : RoundEdge (genK23Launch plan env σ₀ N E C A T) f.history p ia jr := by
    refine ⟨c114 r bx, genAgent r bx t, genAgent r bx tx, .atomic .cta .release, .atomic .cta .acquire, L, 1,
      by simp [c114, SyncCut.phaseObject], hL, nd, memL t ht, memL tx htx, init, by norm_num, hlt,
      by rw [hia, half0_eq], by rw [hjr, half1_eq, len, one_mul], ?_, ⟨?_, ?_⟩, ?_⟩
    · intro x hx ae hae bump hbump hbc
      have hxh : x ∈ f.history := List.mem_of_mem_take hx
      have hae' : ae ∈ f.trace := List.mem_filterMap.2 ⟨x, hxh, hae⟩
      obtain ⟨t', ht', rfl⟩ := hown ae hae' bump hbump hbc
      exact ⟨memL t' ht', half0_eq r bx⟩
    · beta_reduce
      rw [take_succ_filterMap hoa, hea]
      simp only [Option.toList_some, List.countP_append]
      have h0 : ((f.history.take ia).filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = genAgent r bx t ∧ ae.2.bump? = some ⟨c114 r bx, .add, 1, .atomic .cta .release⟩)) = 0 := by
        rw [List.countP_eq_zero]
        intro y hy hc
        simp only [decide_eq_true_eq] at hc
        have : y ∈ ownOf (genAgent r bx t) ((f.history.take ia).filterMap Occurrence.event?) :=
          List.mem_filter.2 ⟨hy, by simp [hc.1]⟩
        rw [hnilA] at this
        cases this
      rw [h0]
      simp [half0_eq, Event.bump?]
    · intro who hwho
      beta_reduce
      obtain ⟨t', ht', rfl⟩ := inL who hwho
      exact List.countP_pos_iff.2 ⟨_, ord t' ht', by simp [half0_eq, Event.bump?]⟩
    · simp [Mode.Pairs, Scope.covers, genAgent, Agent.cta?, MemOrder.releases, MemOrder.acquires]
  have e1 : DirectHB (genK23Launch plan env σ₀ N E C A T) f.history p i ia :=
    ⟨oi, oa, hoi, hoa, hii, .inl ⟨_, hpi, hpa⟩⟩
  have e2 : DirectHB (genK23Launch plan env σ₀ N E C A T) f.history p ia jr :=
    ⟨oa, ob, hoa, hob, hlt, .inr (.inl re)⟩
  have e3 : DirectHB (genK23Launch plan env σ₀ N E C A T) f.history p jr j :=
    ⟨ob, oj, hob, hoj, hjj, .inl ⟨_, hpb, hpj⟩⟩
  exact ((Relation.TransGen.single e1).tail e2).tail e3

/-- CANDIDATE (round 89, item 6). **No `DataRace` pair across the `DD:114` barrier inside a CTA
`bx ≥ 1`**: under the premises of `genK23_hb114`, the positions `i` (thread `t`, before its
`DD:114` arrival) and `j` (thread `tx`, after its `DD:114` return) are not the two positions of a
`DataRace` of the run's history, at any cell. With `t` the elected lane of warp `c % 4` and
`tx = 0` this is the `DD:113` store of `channel_prefix_matrix[bx - 1, c]` against the `DD:116`
reads. -/
theorem genK23_noRace114 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) {r bx t tx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1)
    (ht : t < 128) (htx : tx < 128) {ia jr i j : Nat}
    (hia : (f.history[ia]? >>= Occurrence.event?) = some (genAgent r bx t, SyncCut.half ⟨r, [bx]⟩ 128 0))
    (hjr : (f.history[jr]? >>= Occurrence.event?) = some (genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 1))
    (hi : (f.history[i]? >>= Occurrence.program?) = some (genAgent r bx t)) (hii : i < ia)
    (hj : (f.history[j]? >>= Occurrence.program?) = some (genAgent r bx tx)) (hjj : jr < j) :
    ¬ ∃ x y p k k' m m', f.history[i]? = some x ∧ f.history[j]? = some y ∧
      x.access p k m ∧ y.access p k' m' ∧ (k.writes = Bool.true ∨ k'.writes = Bool.true) ∧
      ¬ Mode.AtomicFor x.owner y.owner m m' ∧ ¬ HB (genK23Launch plan env σ₀ N E C A T) f.history p i j :=
  fun ⟨_, _, p, _, _, _, _, _, _, _, _, _, _, nhb⟩ =>
    nhb (genK23_hb114 plan env σ₀ hN hS hP hNE hro hR run hlink hr h1 hbx ht htx hia hjr hi hii hj hjj p)

/-! ## Item 4: the int32 range part of `K23CpmIn` is needed -/

open private binary signed int32 intOf from VeriTile.TileLang.DSL.Expr in
/-- Round 89. `T.add` of two integers errors when the sum is at least `2^31`. -/
theorem binary_add_ovf {fl : Option Expr.Floats} {a b : Int} (h : 2147483648 ≤ a + b) :
    ∃ e, binary fl .add (.integer a) (.integer b) = .error e := by
  have h' : ¬ a + b < 2147483648 := by omega
  simp [binary, intOf, signed, int32, h', bind, Except.bind]

/-- CANDIDATE (round 89, item 4). **Int cells alone do not make the tail run**: if the first two
cells of row `d` hold integers whose int32 truncations sum to at least `2^31`, the `tx = 0` tail
errors at its first `DD:116` add. So the range clause of `K23CpmIn` is not implied by the int
typing that the `DD:113` stores give. -/
theorem tailB_run0_ovf {ctx : Worker} {lib : Ops.Library} {f : Expr.Frame} {N C r d tx' : Nat}
    (hcp : f.names.lookup `channel_prefix_matrix = some (.region (view r "channel_prefix_matrix" [N, C])))
    (hd : f.names.lookup `dst_rank = some (.integer (d : Int)))
    (hk : f.names.lookup `num_channels = some (.integer (C : Int)))
    (ht : f.names.lookup `tx = some (.integer 0))
    (hi : f.fixed.contains `i = Bool.false) (hdN : d < N) (hC2 : 2 ≤ C) (hC : C < 2^31) {a b : Int}
    (ha : (f.memory.cell (cpmA C r d 1)).readAs .int = some a)
    (hb : (f.memory.cell (cpmA C r d 0)).readAs .int = some b)
    (hov : 2^31 ≤ nw a + nw b) :
    ∃ e, (stmtsFx ctx ((bxRestW tx').drop 3) lib).run f = .error e := by
  rw [tailB_eq, stmts_single, branch_run (eval_tx0_true ht), if_pos rfl, stmts_single]
  show ∃ e, loopPlan f lT >>= (fun plan => (Fx.iter (fun b => Fx.scope b (stmtsFx ctx bodyT lib)) plan).run f) = _
  rw [loopPlanT hk hi, ok_bind', Fx.iter_run, show C - 1 = (C - 2) + 1 by omega, List.range_succ_eq_map,
    List.map_cons, List.foldlM_cons]
  have hcp' : (Unroll.enter f `i 1).names.lookup `channel_prefix_matrix =
      some (.region (view r "channel_prefix_matrix" [N, C])) := (lookup_i (l := f.names) rfl).trans hcp
  have hd' : (Unroll.enter f `i 1).names.lookup `dst_rank = some (.integer (d : Int)) :=
    (lookup_i (l := f.names) rfl).trans hd
  have hi' : (Unroll.enter f `i 1).names.lookup `i = some (.integer ((0 + 1 : Nat) : Int)) := by
    simp [Unroll.enter]
  have e1 := eval_idx2 (g := Unroll.enter f `i 1) (R := N) (C := C) (i := d) (j := 0 + 1)
    (z := a) hcp' rfl rfl rfl (eval_ident hd') (eval_ident hi') hdN (by omega) (by simpa [view, cpmA, Unroll.enter] using ha)
  have e2 := eval_idx2 (g := Unroll.enter f `i 1) (R := N) (C := C) (i := d) (j := 0)
    (z := b) hcp' rfl rfl rfl (eval_ident hd') (eval_sub1 hi' (by omega)) hdN (by omega)
    (by simpa [view, cpmA, Unroll.enter] using hb)
  obtain ⟨e, he⟩ := binary_add_ovf (fl := (Unroll.enter f `i 1).floats) (a := nw a) (b := nw b) (by simpa using hov)
  refine ⟨e, ?_⟩
  have hs : (Fx.scope [(`i, Expr.Scalar.integer ((1 : Nat) : Int))] (stmtsFx ctx bodyT lib)).run f = .error e := by
    rw [Unroll.scope_run, show bodyT = [updT] from rfl,
      stmts_single, show stmtFx ctx updT lib = stepFx updT from rfl, stepFx_run', updT, Expr.step]
    rw [show (Unroll.enter f `i 1) = Unroll.enter f `i (0 + 1) from rfl, e1]
    simp only [bind, Except.bind, e2, he]
  show ((Fx.scope [(`i, Expr.Scalar.integer ((1 : Nat) : Int))] (stmtsFx ctx bodyT lib)).run f >>= _) = _
  rw [hs]
  rfl

/-- Round 89. The overflow premise of `tailB_run0_ovf` is satisfiable: two int32 cells
`2^31 - 1` and `1`. -/
theorem nw_ovf_witness : 2^31 ≤ nw (2^31 - 1) + nw 1 := by
  rw [nw_of (by norm_num) (by norm_num), nw_of (by norm_num) (by norm_num)]
  norm_num

/-! ## The `N = 2` instances on `itrBool oneMem` -/

/-- CANDIDATE (round 89). **`genK23_order114` at the `N = 2` witness from `itrBool oneMem`**: only
`K23LinkB` and the trace split stay. -/
theorem genK23_order114_N2 (e : Dist.Launch Unit) (σ₀ : DistState) {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
      ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial (itrBool oneMem)) sched f)
    (hlink : K23LinkB 2 f.trace) {r bx tx : Nat} (hr : r < 2) (h1 : 1 ≤ bx) (hbx : bx < 2 + 1)
    {pre post : Trace} (tr : f.trace = pre ++ (genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 1) :: post) :
    ∀ t, t < 128 → (genAgent r bx t, SyncCut.half ⟨r, [bx]⟩ 128 0) ∈ pre :=
  genK23_order114 _ _ σ₀ k23N2_hN k23N2_sizes (k23Plan_sat 2 1 1) (by norm_num) (k23N2_roster_sat e σ₀)
    k23N2_itrOneRange run hlink hr h1 hbx tr

/-- CANDIDATE (round 89). **`genK23_hb114` at the `N = 2` witness from `itrBool oneMem`**. -/
theorem genK23_hb114_N2 (e : Dist.Launch Unit) (σ₀ : DistState) {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
      ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial (itrBool oneMem)) sched f)
    (hlink : K23LinkB 2 f.trace) {r bx t tx : Nat} (hr : r < 2) (h1 : 1 ≤ bx) (hbx : bx < 2 + 1)
    (ht : t < 128) (htx : tx < 128) {ia jr i j : Nat}
    (hia : (f.history[ia]? >>= Occurrence.event?) = some (genAgent r bx t, SyncCut.half ⟨r, [bx]⟩ 128 0))
    (hjr : (f.history[jr]? >>= Occurrence.event?) = some (genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 1))
    (hi : (f.history[i]? >>= Occurrence.program?) = some (genAgent r bx t)) (hii : i < ia)
    (hj : (f.history[j]? >>= Occurrence.program?) = some (genAgent r bx tx)) (hjj : jr < j) (p : Addr) :
    HB (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) f.history p i j :=
  genK23_hb114 _ _ σ₀ k23N2_hN k23N2_sizes (k23Plan_sat 2 1 1) (by norm_num) (k23N2_roster_sat e σ₀)
    k23N2_itrOneRange run hlink hr h1 hbx ht htx hia hjr hi hii hj hjj p

#axiomsClean tailB_eq
#axiomsClean loopPlanT
#axiomsClean iterT_step
#axiomsClean cpmA_ne
#axiomsClean foldT
#axiomsClean eval_tx0_true
#axiomsClean tailB_run0
#axiomsClean genK23_tailB_walk0
#axiomsClean genK23_tailB_seg0
#axiomsClean genK23_trace_agent
#axiomsClean k23_roster114
#axiomsClean mem_k23SegB
#axiomsClean half0_eq
#axiomsClean half1_eq
#axiomsClean c114_barrier
#axiomsClean c114_inj
#axiomsClean k23SegB_disc
#axiomsClean genK23_phase114
#axiomsClean genK23_order114
#axiomsClean genK23_issued_actor
#axiomsClean trace_split_at
#axiomsClean take_succ_filterMap
#axiomsClean own_nil_before114
#axiomsClean half01_ne
#axiomsClean genK23_prog_of_event
#axiomsClean genK23_hb114
#axiomsClean genK23_noRace114
#axiomsClean genK23_order114_N2
#axiomsClean binary_add_ovf
#axiomsClean tailB_run0_ovf
#axiomsClean nw_ovf_witness
#axiomsClean genK23_hb114_N2
#print axioms genK23_tailB_walk0
#print axioms genK23_tailB_seg0
#print axioms genK23_order114
#print axioms genK23_hb114
#print axioms genK23_noRace114


/-! ## Round 90 B, item 2: the per-thread history structure

A thread's occurrences alternate: its program runs a segment only from a ready state, a segment
leaves it waiting or finished, and only a group firing makes it ready again. So, in every run of
every launch (`Run.altInv`): the first segment of an agent is its start segment and comes before
every issued occurrence of its program (`AltInv.first_lt`), and a segment with `n` earlier
segments of its agent has at least `n` issued occurrences of that agent before it. For a CTA
`bx ≥ 1` thread, whose issued entries are a prefix of its two `DD:114` halves (`K23LinkB`), a
segment with two earlier segments of its thread therefore comes after that thread's `DD:114`
return (`genK23_ret_before`). This replaces the positional premises `hi`/`hii` and `hj`/`hjj` of
`genK23_noRace114` (`genK23_noRace114S`). -/

section Alt
variable {P : Type}

/-- Round 90. `o` is a segment occurrence of agent `a`. -/
def isSegOf (a : Agent) : Occurrence → Bool
  | .segment b .. => decide (b = a)
  | _ => Bool.false

/-- Round 90. `o` is an issued occurrence of agent `a`'s program. -/
def isIssOf (a : Agent) : Occurrence → Bool
  | .issued b _ => decide (b = a)
  | _ => Bool.false

/-- Round 90. The segments of `a` in a history. -/
def segN (a : Agent) (h : History) : Nat := h.countP (isSegOf a)

/-- Round 90. The issued occurrences of `a`'s program in a history. -/
def issN (a : Agent) (h : History) : Nat := h.countP (isIssOf a)

/-- Round 90. The alternation invariant of agent `a`. -/
structure AltInv (l : Launch P) (a : Agent) (s : Config P) : Prop where
  ready : ∀ pc, s.pc a = some (.ready pc) → segN a s.history ≤ issN a s.history
  waiting : ∀ h t k, s.pc a = some (.waiting h t k) → 1 ≤ segN a s.history
  fresh : segN a s.history = 0 → s.pc a = (l.start a).map VeriTile.Dist.Cursor.ready
  bound : segN a s.history ≤ issN a s.history + 1
  seg : ∀ n o, s.history[n]? = some o → isSegOf a o = Bool.true →
    segN a (s.history.take n) ≤ issN a (s.history.take n) ∧
    (segN a (s.history.take n) = 0 → ∃ pc m, l.start a = some pc ∧
      o = .segment a (((l.program a).segment pc).reads m) (((l.program a).segment pc).writes m))
  iss : ∀ n o, s.history[n]? = some o → isIssOf a o = Bool.true → 1 ≤ segN a (s.history.take n)

theorem altInv_initial (l : Launch P) (a : Agent) (σ : DistState) : AltInv l a (l.initial σ) where
  ready := fun _ _ => by simp [segN, issN, Launch.initial]
  waiting := fun h t k hp => by
    simp only [Launch.initial, Option.map_eq_some_iff] at hp
    obtain ⟨_, _, e⟩ := hp
    cases e
  fresh := fun _ => rfl
  bound := by simp [segN, Launch.initial]
  seg := fun n o h => by simp [Launch.initial] at h
  iss := fun n o h => by simp [Launch.initial] at h

theorem take_snoc_len {α : Type} (h : List α) (x : α) : (h ++ [x]).take h.length = h := by simp

theorem getElem?_snoc_ge {α : Type} {h : List α} {x y : α} {n : Nat} (hge : h.length ≤ n)
    (hn : (h ++ [x])[n]? = some y) : n = h.length ∧ y = x := by
  rw [List.getElem?_append_right hge] at hn
  rcases e : n - h.length with _ | k
  · rw [e] at hn; simp at hn; exact ⟨by omega, hn.symm⟩
  · rw [e] at hn; simp at hn

/-- Round 90. **One step keeps the alternation invariant.** -/
theorem AltInv.step {l : Launch P} {a : Agent} {s u : Config P} {ch : Choice} (inv : AltInv l a s)
    (move : step l s ch u) : AltInv l a u := by
  cases move with
  | @segment b pc seg mem atPC code owner _ _ =>
    by_cases e : b = a
    · subst e
      have hr := inv.ready pc atPC
      have hc : segN b (s.history ++ [.segment b (seg.reads s.mem) (seg.writes s.mem)]) = segN b s.history + 1 := by
        simp [segN, List.countP_append, isSegOf]
      have hc' : issN b (s.history ++ [.segment b (seg.reads s.mem) (seg.writes s.mem)]) = issN b s.history := by
        simp [issN, List.countP_append, isIssOf]
      refine ⟨fun pc' h' => ?_, fun _ _ _ _ => by simp only [hc]; omega, fun h0 => by simp only [hc] at h0; omega,
        by simp only [hc, hc']; omega, fun n o hn ho => ?_, fun n o hn ho => ?_⟩
      · simp only [Function.update_self] at h'
        cases hn : (l.program b).next pc s.mem <;> simp [hn, Next.cursor] at h'
      · rcases Nat.lt_or_ge n s.history.length with hlt | hge
        · rw [List.getElem?_append_left hlt] at hn
          rw [List.take_append_of_le_length hlt.le]
          exact inv.seg n o hn ho
        · obtain ⟨rfl, rfl⟩ := getElem?_snoc_ge hge hn
          rw [take_snoc_len]
          refine ⟨hr, fun h0 => ?_⟩
          have hp := inv.fresh h0
          rw [atPC] at hp
          obtain ⟨pc0, hs0, e0⟩ := Option.map_eq_some_iff.1 hp.symm
          cases e0
          subst code
          exact ⟨pc, s.mem, hs0, rfl⟩
      · rcases Nat.lt_or_ge n s.history.length with hlt | hge
        · rw [List.getElem?_append_left hlt] at hn
          rw [List.take_append_of_le_length hlt.le]
          exact inv.iss n o hn ho
        · obtain ⟨rfl, rfl⟩ := getElem?_snoc_ge hge hn
          simp [isIssOf] at ho
    · have hab : a ≠ b := fun h => e h.symm
      have hc : segN a (s.history ++ [.segment b (seg.reads s.mem) (seg.writes s.mem)]) = segN a s.history := by
        simp [segN, List.countP_append, isSegOf, e]
      have hc' : issN a (s.history ++ [.segment b (seg.reads s.mem) (seg.writes s.mem)]) = issN a s.history := by
        simp [issN, List.countP_append, isIssOf]
      refine ⟨fun pc' h' => ?_, fun h t k h' => ?_, fun h0 => ?_, by simp only [hc, hc']; exact inv.bound,
        fun n o hn ho => ?_, fun n o hn ho => ?_⟩
      · simp only [Function.update_of_ne hab] at h'; simp only [hc, hc']; exact inv.ready pc' h'
      · simp only [Function.update_of_ne hab] at h'; simp only [hc]; exact inv.waiting h t k h'
      · simp only [Function.update_of_ne hab]; simp only [hc] at h0; exact inv.fresh h0
      · rcases Nat.lt_or_ge n s.history.length with hlt | hge
        · rw [List.getElem?_append_left hlt] at hn
          rw [List.take_append_of_le_length hlt.le]
          exact inv.seg n o hn ho
        · obtain ⟨rfl, rfl⟩ := getElem?_snoc_ge hge hn
          simp [isSegOf, e] at ho
      · rcases Nat.lt_or_ge n s.history.length with hlt | hge
        · rw [List.getElem?_append_left hlt] at hn
          rw [List.take_append_of_le_length hlt.le]
          exact inv.iss n o hn ho
        · obtain ⟨rfl, rfl⟩ := getElem?_snoc_ge hge hn
          simp [isIssOf] at ho
  | @fire b h t k final values atPC owned events =>
    have hh : final.history = s.history ++ (h :: t).map (.issued b) := fireGroup_history events
    have hs : segN a final.history = segN a s.history := by
      rw [hh]; simp [segN, List.countP_append, isSegOf]
    have htk : final.history.take s.history.length = s.history := by
      rw [hh, List.take_append_of_le_length le_rfl]; simp
    have hold : ∀ n o, final.history[n]? = some o → (isSegOf a o = Bool.true ∨ (isIssOf a o = Bool.true ∧ b ≠ a)) →
        s.history[n]? = some o ∧ final.history.take n = s.history.take n := by
      intro n o hn ho
      rw [hh] at hn ⊢
      rcases Nat.lt_or_ge n s.history.length with hlt | hge
      · rw [List.getElem?_append_left hlt] at hn
        exact ⟨hn, List.take_append_of_le_length hlt.le⟩
      · rw [List.getElem?_append_right hge] at hn
        obtain ⟨x, -, rfl⟩ := List.mem_map.1 (List.mem_of_getElem? hn)
        rcases ho with ho | ⟨ho, hb⟩
        · simp [isSegOf] at ho
        · simp [isIssOf] at ho; exact absurd ho hb
    by_cases e : b = a
    · subst e
      have hw := inv.waiting h t k atPC
      have hi : issN b s.history + 1 ≤ issN b final.history := by
        rw [hh]; simp [issN, List.countP_append, isIssOf]
      have hb := inv.bound
      refine ⟨fun _ _ => by show segN b final.history ≤ issN b final.history; omega,
        fun h' t' k' h'' => ?_, fun h0 => absurd (hs ▸ h0) (by omega),
        by show segN b final.history ≤ issN b final.history + 1; omega, fun n o hn ho => ?_, fun n o hn ho => ?_⟩
      · simp only [Function.update_self, Option.some.injEq] at h''; cases h''
      · obtain ⟨hn', ht⟩ := hold n o hn (.inl ho)
        show segN b (final.history.take n) ≤ issN b (final.history.take n) ∧ _
        rw [ht]; exact inv.seg n o hn' ho
      · show 1 ≤ segN b (final.history.take n)
        rcases Nat.lt_or_ge n s.history.length with hlt | hge
        · have e1 : final.history.take n = s.history.take n := by
            rw [hh, List.take_append_of_le_length hlt.le]
          have e2 : final.history[n]? = s.history[n]? := by rw [hh, List.getElem?_append_left hlt]
          rw [e1]; exact inv.iss n o (e2 ▸ hn) ho
        · have hm : segN b s.history ≤ segN b (final.history.take n) := by
            rw [← htk]; exact (List.take_prefix_take_left hge).sublist.countP_le
          omega
    · have hab : a ≠ b := fun h => e h.symm
      have hi : issN a final.history = issN a s.history := by
        rw [hh]; simp [issN, List.countP_append, isIssOf, e]
      refine ⟨fun pc' h' => ?_, fun h t k h' => ?_, fun h0 => ?_, ?_, fun n o hn ho => ?_, fun n o hn ho => ?_⟩
      · simp only [Function.update_of_ne hab] at h'
        show segN a final.history ≤ issN a final.history; rw [hs, hi]; exact inv.ready pc' h'
      · simp only [Function.update_of_ne hab] at h'
        show 1 ≤ segN a final.history; rw [hs]; exact inv.waiting h t k h'
      · simp only [Function.update_of_ne hab]
        exact inv.fresh (hs ▸ h0)
      · show segN a final.history ≤ issN a final.history + 1; rw [hs, hi]; exact inv.bound
      · obtain ⟨hn', ht⟩ := hold n o hn (.inl ho)
        show segN a (final.history.take n) ≤ issN a (final.history.take n) ∧ _
        rw [ht]; exact inv.seg n o hn' ho
      · obtain ⟨hn', ht⟩ := hold n o hn (.inr ⟨ho, e⟩)
        show 1 ≤ segN a (final.history.take n)
        rw [ht]; exact inv.iss n o hn' ho
  | deliver outstanding bound counter ordered disjointSignal access free =>
    rename_i pre post o b old
    have hc : segN a (s.history ++ [.delivered o.owner o.transfer o.start]) = segN a s.history := by
      simp [segN, List.countP_append, isSegOf]
    have hc' : issN a (s.history ++ [.delivered o.owner o.transfer o.start]) = issN a s.history := by
      simp [issN, List.countP_append, isIssOf]
    refine ⟨fun pc' h' => ?_, fun h t k h' => ?_, fun h0 => ?_, ?_, fun n o' hn ho => ?_, fun n o' hn ho => ?_⟩
    · show segN a (s.history ++ _) ≤ issN a (s.history ++ _); rw [hc, hc']; exact inv.ready pc' h'
    · show 1 ≤ segN a (s.history ++ _); rw [hc]; exact inv.waiting h t k h'
    · exact inv.fresh (hc ▸ h0)
    · show segN a (s.history ++ _) ≤ issN a (s.history ++ _) + 1; rw [hc, hc']; exact inv.bound
    · rcases Nat.lt_or_ge n s.history.length with hlt | hge
      · rw [List.getElem?_append_left hlt] at hn
        show segN a ((s.history ++ _).take n) ≤ issN a ((s.history ++ _).take n) ∧ _
        rw [List.take_append_of_le_length hlt.le]
        exact inv.seg n o' hn ho
      · obtain ⟨rfl, rfl⟩ := getElem?_snoc_ge hge hn
        simp [isSegOf] at ho
    · rcases Nat.lt_or_ge n s.history.length with hlt | hge
      · rw [List.getElem?_append_left hlt] at hn
        show 1 ≤ segN a ((s.history ++ _).take n)
        rw [List.take_append_of_le_length hlt.le]
        exact inv.iss n o' hn ho
      · obtain ⟨rfl, rfl⟩ := getElem?_snoc_ge hge hn
        simp [isIssOf] at ho

/-- CANDIDATE (round 90). **The alternation invariant holds in every run**, of every launch and
for every agent. -/
theorem Run.altInv {l : Launch P} {σ : DistState} {sched : Schedule} {f : Config P}
    (run : Run l (l.initial σ) sched f) (a : Agent) : AltInv l a f := by
  suffices ∀ s, AltInv l a s → ∀ {sched f}, Run l s sched f → AltInv l a f from
    this _ (altInv_initial l a σ) run
  intro s hs sched f run
  induction run with
  | nil => exact hs
  | cons st _ ih => exact ih (hs.step st)

/-- CANDIDATE (round 90). **An agent's first segment is its start segment and precedes every issued
occurrence of its program**: if position `i` holds a segment of `a` with no segment of `a` before
it, it is the segment of `a`'s start state, and every position `ia` holding an issued occurrence
of `a`'s program is after `i`. -/
theorem AltInv.first_lt {l : Launch P} {a : Agent} {f : Config P} (inv : AltInv l a f) {i ia : Nat}
    {o oa : Occurrence} (hi : f.history[i]? = some o) (hs : isSegOf a o = Bool.true)
    (h0 : segN a (f.history.take i) = 0) (hia : f.history[ia]? = some oa) (hio : isIssOf a oa = Bool.true) :
    i < ia ∧ ∃ pc m, l.start a = some pc ∧
      o = .segment a (((l.program a).segment pc).reads m) (((l.program a).segment pc).writes m) := by
  refine ⟨?_, (inv.seg i o hi hs).2 h0⟩
  rcases Nat.lt_trichotomy i ia with h | rfl | h
  · exact h
  · rw [hi] at hia; cases hia
    cases o <;> simp [isSegOf, isIssOf] at hs hio
  · have h1 := inv.iss ia oa hia hio
    have hm : segN a (f.history.take ia) ≤ segN a (f.history.take i) :=
      (List.take_prefix_take_left h.le).sublist.countP_le
    omega

end Alt

/-- Round 90. When every issued occurrence of a history has its program agent as actor, the issued
occurrences of `a`'s program are at most `a`'s trace entries. -/
theorem issN_le_own {h : History} (hact : ∀ b x, Occurrence.issued b x ∈ h → x.actor = b) (a : Agent) :
    issN a h ≤ (ownOf a (h.filterMap Occurrence.event?)).length := by
  induction h with
  | nil => simp [issN]
  | cons o h ih =>
    have ih' := ih (fun b x hx => hact b x (List.mem_cons_of_mem _ hx))
    cases o with
    | segment b rd wr => simpa [issN, isIssOf, Occurrence.event?] using ih'
    | delivered b t' st =>
      have : (ownOf a (h.filterMap Occurrence.event?)).length ≤
          (ownOf a ((Occurrence.delivered b t' st :: h).filterMap Occurrence.event?)).length := by
        simp only [List.filterMap_cons, Occurrence.event?, ownOf, List.filter_cons]
        split <;> simp
      simp only [issN, List.countP_cons, isIssOf] at ih' ⊢
      simp only [Bool.false_eq_true, if_false, Nat.add_zero]
      exact ih'.trans this
    | issued b x =>
      have hx := hact b x (List.mem_cons_self ..)
      simp only [issN, List.countP_cons, isIssOf, List.filterMap_cons, Occurrence.event?, ownOf,
        List.filter_cons, hx] at ih' ⊢
      by_cases e : b = a
      · subst e; simp only [decide_true, if_true, List.length_cons]; omega
      · simp only [e, decide_false, Bool.false_eq_true, if_false, Nat.add_zero]; exact ih'

/-- Round 90. A trace entry of a history prefix sits at a position before the prefix's end. -/
theorem mem_take_filterMap {h : History} {j : Nat} {y : Agent × Event}
    (hy : y ∈ (h.take j).filterMap Occurrence.event?) : ∃ n < j, (h[n]? >>= Occurrence.event?) = some y := by
  obtain ⟨o, ho, he⟩ := List.mem_filterMap.1 hy
  obtain ⟨n, hn⟩ := List.mem_iff_getElem?.1 ho
  rw [List.getElem?_take] at hn
  split at hn
  · exact ⟨n, by assumption, by rw [hn]; exact he⟩
  · cases hn

/-- CANDIDATE (round 90, item 2). **A segment of a CTA `bx ≥ 1` thread with two earlier segments of
that thread comes after its `DD:114` return**: in every run whose trace satisfies `K23LinkB`, if
position `j` holds a segment of thread `tx` of CTA `(r, bx)` and the history before `j` holds at
least two segments of that thread, some position `jr < j` holds the thread's `DD:114` return. -/
theorem genK23_ret_before (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} {σ : DistState} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) {r bx tx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1)
    (htx : tx < 128) {j : Nat} {o : Occurrence} (hj : f.history[j]? = some o)
    (hs : isSegOf (genAgent r bx tx) o = Bool.true) (h2 : 2 ≤ segN (genAgent r bx tx) (f.history.take j)) :
    ∃ jr < j, (f.history[jr]? >>= Occurrence.event?) = some (genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 1) := by
  have inv := Run.altInv run (genAgent r bx tx)
  have hle := (inv.seg j o hj hs).1
  have hown := issN_le_own (h := f.history.take j)
    (fun b x hx => genK23_issued_actor plan env σ₀ run b x (List.mem_of_mem_take hx)) (genAgent r bx tx)
  have hpre : ownOf (genAgent r bx tx) ((f.history.take j).filterMap Occurrence.event?) <+: k23SegB r bx tx := by
    have p1 : (f.history.take j).filterMap Occurrence.event? <+: f.trace :=
      (List.take_prefix j f.history).filterMap _
    exact (p1.filter _).trans (hlink r bx tx hr h1 hbx htx)
  have heq := hpre.eq_of_length (le_antisymm hpre.length_le (by simp [k23SegB]; omega))
  have hm : (genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 1) ∈
      (f.history.take j).filterMap Occurrence.event? := by
    have : (genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 1) ∈
        ownOf (genAgent r bx tx) ((f.history.take j).filterMap Occurrence.event?) := by
      rw [heq]; simp [k23SegB]
    exact (List.mem_filter.1 this).1
  exact mem_take_filterMap hm

/-- CANDIDATE (round 90, item 2). **The first segment of a CTA `bx ≥ 1` thread is its start
segment and precedes its `DD:114` arrival.** The start segment is the walk from the thread's start
to the `DD:114` leaf, so it holds the channel loop `DD:102`–`DD:113` and its `DD:113` store. -/
theorem genK23_first_before (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} {σ : DistState} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    {r bx t : Nat} {i ia : Nat} {o : Occurrence} (hi : f.history[i]? = some o)
    (hs : isSegOf (genAgent r bx t) o = Bool.true) (h0 : segN (genAgent r bx t) (f.history.take i) = 0)
    (hia : (f.history[ia]? >>= Occurrence.event?) = some (genAgent r bx t, SyncCut.half ⟨r, [bx]⟩ 128 0)) :
    i < ia ∧ ∃ pc m, (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx t) = some pc ∧
      o = .segment (genAgent r bx t)
        ((((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx t)).segment pc).reads m)
        ((((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx t)).segment pc).writes m) := by
  obtain ⟨oa, hoa, hea, hpa⟩ := genK23_prog_of_event plan env σ₀ run
    (by intro t' e; rw [half0_eq] at e; cases e) hia
  have hio : isIssOf (genAgent r bx t) oa = Bool.true := by
    cases oa with
    | segment => simp [Occurrence.event?] at hea
    | delivered => simp [Occurrence.program?] at hpa
    | issued b x => simp only [Occurrence.program?, Option.some.injEq] at hpa; simp [isIssOf, hpa]
  exact (Run.altInv run (genAgent r bx t)).first_lt hi hs h0 hoa hio

/-- CANDIDATE (round 90, item 2). **No `DataRace` pair between a thread's first segment and a later
segment of a thread of the same CTA `bx ≥ 1`**, with no positional premise: in every run from the
int32 range whose trace satisfies `K23LinkB`, if position `i` holds the first segment of thread
`t` (no segment of `t` before it) and position `j` holds a segment of thread `tx` with at least two
segments of `tx` before it, then `i` and `j` are not the two positions of a `DataRace`, at any
cell. The `DD:114` arrival of `t` and the `DD:114` return of `tx` are found in the history
(`genK23_ret_before`, `genK23_order114`), and `i` precedes the arrival (`genK23_first_before`).
With `t` the elected lane of warp `c % 4` and `tx = 0` this is the `DD:113` store of
`channel_prefix_matrix[bx - 1, c]` (in the start segment) against the `DD:116` tail (thread 0's
third segment). -/
theorem genK23_noRace114S (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) {r bx t tx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1)
    (ht : t < 128) (htx : tx < 128) {i j : Nat} {oi oj : Occurrence}
    (hoi : f.history[i]? = some oi) (hsi : isSegOf (genAgent r bx t) oi = Bool.true)
    (hi0 : segN (genAgent r bx t) (f.history.take i) = 0)
    (hoj : f.history[j]? = some oj) (hsj : isSegOf (genAgent r bx tx) oj = Bool.true)
    (hj2 : 2 ≤ segN (genAgent r bx tx) (f.history.take j)) :
    ¬ ∃ x y p k k' m m', f.history[i]? = some x ∧ f.history[j]? = some y ∧
      x.access p k m ∧ y.access p k' m' ∧ (k.writes = Bool.true ∨ k'.writes = Bool.true) ∧
      ¬ Mode.AtomicFor x.owner y.owner m m' ∧ ¬ HB (genK23Launch plan env σ₀ N E C A T) f.history p i j := by
  obtain ⟨jr, hjj, hjr⟩ := genK23_ret_before plan env σ₀ run hlink hr h1 hbx htx hoj hsj hj2
  obtain ⟨ob, hob, heb, -⟩ := genK23_prog_of_event plan env σ₀ run
    (by intro t' e; rw [half1_eq] at e; cases e) hjr
  have trB := trace_split_at hob
  rw [heb] at trB
  simp only [Option.toList_some, List.singleton_append] at trB
  have ord := genK23_order114 plan env σ₀ hN hS hP hNE hro hR run hlink hr h1 hbx trB t ht
  obtain ⟨ia, -, hia⟩ := mem_take_filterMap ord
  have hii := (genK23_first_before plan env σ₀ run hoi hsi hi0 hia).1
  have hpi : (f.history[i]? >>= Occurrence.program?) = some (genAgent r bx t) := by
    rw [hoi]; cases oi <;> simp_all [isSegOf, Occurrence.program?]
  have hpj : (f.history[j]? >>= Occurrence.program?) = some (genAgent r bx tx) := by
    rw [hoj]; cases oj <;> simp_all [isSegOf, Occurrence.program?]
  exact genK23_noRace114 plan env σ₀ hN hS hP hNE hro hR run hlink hr h1 hbx ht htx hia hjr hpi hii hpj hjj

/-! ## Round 90 B, item 1: where `K23CpmIn` comes from

`K23CpmIn C r (bx - 1) σ` asks that, at the tail's memory, row `bx - 1` of `channel_prefix_matrix`
holds int cells whose truncated partial sums stay in int32.

- **Typing.** The elected `DD:113` store writes `MemCell.of .int (nw (nw x))`, an int cell, where
  `x` is `cnt[0]` (`s113_step`). So a row whose cells are the four leaders' stores is int
  (`k23CpmIn_of_cells`).
- **Range.** `cnt[0]` at `DD:113` is the `DD:111` exchange read. The `DD:110` lane count is
  overwritten. So the stored value is the int32 truncation of the thread's exchange cell
  (`s111_s113`): *every* int32 value of an exchange cell reaches the row. No premise on sizes
  constrains the exchange cells. `hx` gives only their int typing, `K23Range` covers only the
  global `num_tokens_*` and column cells, and `hTC : T + C + 32 < 2^31` is a size bound. With
  exchange values `2^31 - 1` and `1` at two leaders, the tail errors (`tailB_run0_ovf`,
  `nw_ovf_witness`). So the range is a premise about the values that reach the row, not about
  sizes. Its only source is DL-158 (`WarpShuffle.Faithful`: the exchange cell is the warp sum of
  the 32 lane counts, so a token count). Under it the row cells are counts with total at most `T`,
  and the size bound `T < 2^31`, already implied by `hTC`, gives the range (`k23CpmIn_of_counts`).
- **Not proved: that the tail's memory holds the four stores.** This is visibility. The leaders'
  start segments precede thread 0's tail (`genK23_noRace114S`, `genK23_first_before`), but the
  memory at the tail needs, in addition, that no other occurrence writes row `bx - 1` in between
  (item 9 plus a run-level memory frame).
-/

theorem nw_nw (z : Int) : nw (nw z) = nw z := by simp [nw]

/-- CANDIDATE (round 90, item 1). **The elected `DD:113` store writes an int cell**: on a frame
naming `cnt` (one int cell at `A` holding `x`), `channel_prefix_matrix`, `dst_rank = d < N` and
`channel_id = c < C`, `DD:113` writes `MemCell.of .int (nw (nw x))` into
`channel_prefix_matrix[d, c]` and nothing else. -/
theorem s113_step {F : Expr.Frame} {N C r d c : Nat} {A : Addr} {x : Int}
    (hcnt : F.names.lookup `cnt = some (.region ⟨A, Expr.denseAxes [1], .int, Bool.false⟩))
    (hcp : F.names.lookup `channel_prefix_matrix = some (.region (view r "channel_prefix_matrix" [N, C])))
    (hd : F.names.lookup `dst_rank = some (.integer (d : Int)))
    (hc : F.names.lookup `channel_id = some (.integer (c : Int)))
    (hdN : d < N) (hcC : c < C) (hx : (F.memory.cell A).readAs .int = some x) :
    Expr.step F s113 = .ok {F with memory := F.memory.putCell (cpmA C r d c) (.of .int (nw (nw x)))} := by
  have e1 := eval_idx1 (g := F) (L := 1) (i := 0) (z := x) hcnt rfl rfl rfl (eval_int (n := 0) (by norm_num))
    (by norm_num) (by rw [show ({A with offset := A.offset + 0} : Addr) = A from rfl]; exact hx)
  have e3 := assign_idx2 (g := F) (R := N) (C := C) (i := d) (j := c) (x := nw x) hcp rfl rfl rfl
    (eval_ident hd) (eval_ident hc) hdN hcC
  simp only [s113, Expr.step, e1, ok_bind', e3]
  simp [view, cpmA]

/-- CANDIDATE (round 90, item 1). **The `DD:111` read followed by the `DD:113` store puts the
exchange value into the row**: whatever integer `z` the thread's exchange cell holds for the
current occurrence, `channel_prefix_matrix[d, c]` ends with its int32 truncation `nw z`. -/
theorem s111_s113 {F : Expr.Frame} {N C r bx tx d c o : Nat} {A : Addr} {z : Int}
    (hcnt : F.names.lookup `cnt = some (.region ⟨A, Expr.denseAxes [1], .int, Bool.false⟩))
    (hex : F.names.lookup WarpShuffle.exchangeName = some (.region (exR r bx tx)))
    (hoc : F.names.lookup WarpShuffle.occurrenceName = some (.region (ocR r bx tx)))
    (ho : F.memory.cell (occA r bx tx) = VeriTile.Triton.MemCell.of .int (o : Int)) (ho1 : o < 2^31)
    (hz : (F.memory.cell (exA r bx tx o)).readAs .int = some z)
    (hcp : F.names.lookup `channel_prefix_matrix = some (.region (view r "channel_prefix_matrix" [N, C])))
    (hd : F.names.lookup `dst_rank = some (.integer (d : Int)))
    (hc : F.names.lookup `channel_id = some (.integer (c : Int)))
    (hdN : d < N) (hcC : c < C) :
    (Expr.step F s111 >>= fun G => Expr.step G s113) =
      .ok {F with memory := (F.memory.putCell A (.of .int (nw z))).putCell (cpmA C r d c) (.of .int (nw z))} := by
  rw [s111_step hcnt hex hoc ho ho1 hz, ok_bind', nw_nw,
    s113_step (F := {F with memory := F.memory.putCell A (.of .int (nw z))}) (x := nw z) hcnt hcp hd hc hdN hcC
      (by simp [DistState.cell_putCell]), nw_nw, nw_nw]

/-- Round 90. Equal summands give equal partial sums. -/
theorem psum_congr {f g : Nat → Int} : ∀ {k : Nat}, (∀ j < k, f j = g j) → psum f k = psum g k
  | 0, _ => rfl
  | k + 1, h => by
    simp only [psum]
    rw [psum_congr (fun j hj => h j (by omega)), h k (by omega)]

theorem psum_nat_nonneg (v : Nat → Nat) : ∀ k, 0 ≤ psum (fun j => (v j : Int)) k
  | 0 => le_rfl
  | k + 1 => by simp only [psum]; have := psum_nat_nonneg v k; omega

theorem psum_nat_mono (v : Nat → Nat) {n : Nat} : ∀ {k}, k ≤ n →
    psum (fun j => (v j : Int)) k ≤ psum (fun j => (v j : Int)) n := by
  induction n with
  | zero => intro k hk; rw [Nat.le_zero.1 hk]
  | succ n ih =>
    intro k hk
    rcases Nat.lt_or_ge k (n + 1) with h | h
    · have := ih (Nat.le_of_lt_succ h); simp only [psum]; omega
    · rw [show k = n + 1 by omega]

/-- CANDIDATE (round 90, item 1). **Int-stored cells give the typing of `K23CpmIn`**: if every cell
of row `d` holds an int cell `MemCell.of .int (v j)`, `K23CpmIn` reduces to the int32 range of
the truncated partial sums. -/
theorem k23CpmIn_of_cells {C r d : Nat} {σ : DistState} {v : Nat → Int}
    (hc : ∀ j < C, σ.cell (cpmA C r d j) = .of .int (v j))
    (hs : ∀ k ≤ C, In32 (psum (fun j => nw (v j)) k)) : K23CpmIn C r d σ :=
  ⟨v, fun j hj => by rw [hc j hj]; simp, hs⟩

/-- CANDIDATE (round 90, item 1). **Token counts give `K23CpmIn` from a size bound**: if every cell
of row `d` holds a count `v j` (a natural number) and the counts total at most `T < 2^31`, then
`K23CpmIn C r d σ`. The size bound is the only arithmetic premise. -/
theorem k23CpmIn_of_counts {C r d T : Nat} {σ : DistState} {v : Nat → Nat}
    (hc : ∀ j < C, σ.cell (cpmA C r d j) = .of .int (v j : Int))
    (hT : psum (fun j => (v j : Int)) C ≤ T) (hT31 : T < 2^31) : K23CpmIn C r d σ := by
  have hv : ∀ j < C, nw (v j : Int) = (v j : Int) := fun j hj => by
    have h1 := psum_nat_mono v (Nat.succ_le_of_lt hj)
    have h2 := psum_nat_nonneg v j
    simp only [psum] at h1
    exact nw_of (by omega) (by omega)
  refine k23CpmIn_of_cells hc fun k hk => ?_
  rw [psum_congr (g := fun j => (v j : Int)) fun j hj => hv j (by omega)]
  have h1 := psum_nat_mono v hk
  have h2 := psum_nat_nonneg v k
  exact ⟨by omega, by omega⟩

/-! ## Round 90 B, item 2 by program state: which segment is the `DD:113` store and which is `DD:116`

A loop run keeps the frame's names (`iteration` restores them), so the channel loop of a CTA
`bx ≥ 1` start walk either fails or leaves `dstFrameB` with a new memory. Its next step is then
`.finish` or the `DD:114` arrival with continuation `qB114`, at *every* memory
(`genK23_startB_next_any`). So the program states of such a thread are its start, the arrival
group, `qB114`, the return group and `qB115`, in this order. `genK23_stageInv` records, in every
run, the state at which each of the thread's segments ran: its start segment (`DD:102`–`DD:113`),
the `qB114` segment, or the `qB115` segment (`DD:115`–`DD:117`), and a `qB115` segment comes after
the thread's `DD:114` return. -/

theorem bind_ok90 {α β : Type} {X : Except String α} {k : α → Except String β} {d : β}
    (h : X >>= k = .ok d) : ∃ a, X = .ok a ∧ k a = .ok d := by
  cases X with
  | error e => cases h
  | ok a => exact ⟨a, rfl, h⟩

theorem iter_scope_shape (body : Fx) : ∀ (xs : List (List (Name × Expr.Scalar))) (f g : Expr.Frame),
    (Fx.iter (fun b => Fx.scope b body) xs).run f = .ok g → ∃ m, g = {f with memory := m}
  | [], f, g, h => ⟨f.memory, by cases h; rfl⟩
  | x :: xs, f, g, h => by
    obtain ⟨g1, h1, h2⟩ := bind_ok90 h
    obtain ⟨a1, -, h3⟩ := bind_ok90 h1
    cases h3
    obtain ⟨m, rfl⟩ := iter_scope_shape body xs _ g h2
    exact ⟨m, rfl⟩

/-- Round 90. **The channel loop keeps the frame's names**: if its run succeeds, only the memory
changed. -/
theorem chanLoopW_shape {N E C T r bx tx : Nat} {lib : Ops.Library} {g g' : Expr.Frame}
    (h : (stmtFx (genArgs N E C T r bx tx).worker (chanLoopW tx) lib).run g = .ok g') :
    ∃ m, g' = {g with memory := m} := by
  rw [chanLoopW_eq] at h
  have e : (stmtFx (genArgs N E C T r bx tx).worker (.loop [`channel_id] `T.serial
      [.pos (.ident `warp_id), .pos (.ident `num_channels), .pos (.ident `num_warps)] (chanBody tx)) lib).run g =
      loopPlan g ⟨.serial, [⟨`channel_id, .ident `warp_id, .ident `num_channels, .ident `num_warps⟩], chanBody tx⟩ >>=
        fun plan => (Fx.iter (fun b => Fx.scope b (stmtsFx (genArgs N E C T r bx tx).worker (chanBody tx) lib)) plan).run g :=
    rfl
  rw [e] at h
  obtain ⟨plan, -, h2⟩ := bind_ok90 h
  exact iter_scope_shape _ plan g g' h2

/-- CANDIDATE (round 90, item 2). **The next step of a CTA `bx ≥ 1` start, at every memory**: it
is `.finish` (the walk fails) or the `DD:114` arrival `SyncCut.half ⟨r, [bx]⟩ 128 0` with
continuation `qB114`. No input premise. -/
theorem genK23_startB_next_any (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    {r bx tx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1) (htx : tx < 128) {pc : Except String Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some pc) (σ : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).next pc σ = .finish ∨
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).next pc σ =
      .emitGroup ⟨genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 0, .noValue⟩ []
        (fun _ => .ok (qB114 N E C A T r bx tx)) := by
  rcases pc with e | p
  · left
    rw [genK23_program plan env σ₀ hr hbx htx]
    rfl
  cases hl : (stmtFx (genArgs N E C T r bx tx).worker (chanLoopW tx) (genLib plan N E C T r bx tx)).run
      (dstFrameB N E C A T r bx tx σ none) with
  | error e =>
    left
    have hw := genK23_startB_walk plan env σ₀ hN hS hr h1 hbx htx hs σ
    rw [hl] at hw
    rw [genK23_program plan env σ₀ hr hbx htx]
    show ((Unroll.walk _ _ _ _).run _ >>= fun fr => Unroll.cutIn _ _ (Nested.resume _ fr.2) fr.1).toOption.getD .finish = _
    rw [hw]
    rfl
  | ok g' =>
    right
    obtain ⟨m', rfl⟩ := chanLoopW_shape hl
    have hw := genK23_startB_walk plan env σ₀ hN hS hr h1 hbx htx hs σ
    rw [hl, ok_bind'] at hw
    obtain ⟨fr, -, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx hs
    have hn : SyncCut.threadsOf (dstFrameB N E C A T r bx tx σ none).names = .ok 128 := rfl
    have hk : SyncCut.phaseOf (dstFrameB N E C A T r bx tx σ none).names = .ok 0 := rfl
    have hc : Unroll.cutIn (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (Nested.resume (Cursor.start (wFrame r bx tx fr)
          (((occ0 :: factsL N E C A T r) ++ [tidL tx]) ++ lanes :: [k23BrW tx]) [])
          (sync :: (bxRestW tx).drop 3 ++ ([] ++ [])))
        {dstFrameB N E C A T r bx tx σ none with memory := m'} =
        .ok (.emitGroup ⟨genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 0, .noValue⟩ []
          (fun _ => .ok (qB114 N E C A T r bx tx))) := by
      rw [Unroll.cutIn_resume _ _ _ _ (fun s ss h => by cases h; rfl)]
      show (Cursor.start {dstFrameB N E C A T r bx tx σ none with memory := m'} ((bxRestW tx).drop 3 ++ ([] ++ []))
        []).resolveCut sync (genArgs N E C T r bx tx).worker.agent (genArgs N E C T r bx tx).signalRegion = _
      rw [show sync = Cursor.syncThreads from rfl, Cursor.resolveCut_syncThreads, worker_agent, genAgent,
        Cursor.resolveBlockBarrier_thread (threads := 128) (k := 0) hn hk]
      rfl
    rw [genK23_program plan env σ₀ hr hbx htx]
    show ((Unroll.walk _ _ _ _).run _ >>= fun fr => Unroll.cutIn _ _ (Nested.resume _ fr.2) fr.1).toOption.getD .finish = _
    rw [hw]
    simp only [Walk.leaf, Unroll.check, hc]
    exact (congrArg (fun x => (Except.toOption x).getD Next.finish) hc).trans rfl

/-- Round 90. The segment occurrence agent `a` leaves at program state `pc` from memory `m`. -/
def segOcc {P : Type} (l : Launch P) (a : Agent) (pc : P) (m : DistState) : Occurrence :=
  .segment a (((l.program a).segment pc).reads m) (((l.program a).segment pc).writes m)

/-- Round 90. Some position before `n` of `h` holds the `DD:114` return of `a`. -/
def RetBefore (a : Agent) (r bx : Nat) (h : History) (n : Nat) : Prop :=
  ∃ jr < n, (h[jr]? >>= Occurrence.event?) = some (a, SyncCut.half ⟨r, [bx]⟩ 128 1)

theorem RetBefore.mono {a : Agent} {r bx : Nat} {H X : History} {n n' : Nat} (h : RetBefore a r bx H n)
    (hn : n ≤ H.length) (hn' : n ≤ n') : RetBefore a r bx (H ++ X) n' := by
  obtain ⟨jr, hj, e⟩ := h
  exact ⟨jr, by omega, by rw [List.getElem?_append_left (by omega)]; exact e⟩

/-- Round 90. **The program-state invariant of thread `genAgent r bx tx` of a CTA `bx ≥ 1`.**
`pc`: its state is the start (before any segment), the arrival group, `qB114`, the return group,
or `qB115` (after its return). `seg`: each of its segments ran at its start (as its first
segment), at `qB114`, or at `qB115` after its return. -/
structure StageInv (l : Launch (Except String Cursor)) (N E C A T r bx tx : Nat)
    (s : Config (Except String Cursor)) : Prop where
  pc : ∀ c, s.pc (genAgent r bx tx) = some c →
    (∃ pc, c = .ready pc ∧ l.start (genAgent r bx tx) = some pc ∧ segN (genAgent r bx tx) s.history = 0) ∨
    c = .waiting ⟨genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 0, .noValue⟩ [] (fun _ => .ok (qB114 N E C A T r bx tx)) ∨
    c = .ready (.ok (qB114 N E C A T r bx tx)) ∨
    c = .waiting ⟨genAgent r bx tx, SyncCut.half ⟨r, [bx]⟩ 128 1, .noValue⟩ [] (fun _ => .ok (qB115 N E C A T r bx tx)) ∨
    (c = .ready (.ok (qB115 N E C A T r bx tx)) ∧ RetBefore (genAgent r bx tx) r bx s.history s.history.length)
  seg : ∀ n o, s.history[n]? = some o → isSegOf (genAgent r bx tx) o = Bool.true →
    ∃ m, (∃ pc, l.start (genAgent r bx tx) = some pc ∧ segN (genAgent r bx tx) (s.history.take n) = 0 ∧
        o = segOcc l (genAgent r bx tx) pc m) ∨
      o = segOcc l (genAgent r bx tx) (.ok (qB114 N E C A T r bx tx)) m ∨
      (o = segOcc l (genAgent r bx tx) (.ok (qB115 N E C A T r bx tx)) m ∧
        RetBefore (genAgent r bx tx) r bx s.history n)

section Stage
variable (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)

/-- Round 90. A `seg` record at a position of `H` stays a record of `H ++ X`. -/
theorem stage_seg_lt {l : Launch (Except String Cursor)} {N E C A T r bx tx : Nat} {H X : History}
    (hseg : ∀ n o, H[n]? = some o → isSegOf (genAgent r bx tx) o = Bool.true →
      ∃ m, (∃ pc, l.start (genAgent r bx tx) = some pc ∧ segN (genAgent r bx tx) (H.take n) = 0 ∧
          o = segOcc l (genAgent r bx tx) pc m) ∨
        o = segOcc l (genAgent r bx tx) (.ok (qB114 N E C A T r bx tx)) m ∨
        (o = segOcc l (genAgent r bx tx) (.ok (qB115 N E C A T r bx tx)) m ∧
          RetBefore (genAgent r bx tx) r bx H n))
    {n : Nat} {o : Occurrence} (hlt : n < H.length) (hn : (H ++ X)[n]? = some o)
    (ho : isSegOf (genAgent r bx tx) o = Bool.true) :
      ∃ m, (∃ pc, l.start (genAgent r bx tx) = some pc ∧ segN (genAgent r bx tx) ((H ++ X).take n) = 0 ∧
          o = segOcc l (genAgent r bx tx) pc m) ∨
        o = segOcc l (genAgent r bx tx) (.ok (qB114 N E C A T r bx tx)) m ∨
        (o = segOcc l (genAgent r bx tx) (.ok (qB115 N E C A T r bx tx)) m ∧
          RetBefore (genAgent r bx tx) r bx (H ++ X) n) := by
  rw [List.getElem?_append_left hlt] at hn
  rw [List.take_append_of_le_length hlt.le]
  obtain ⟨m, h | h | ⟨h, hr⟩⟩ := hseg n o hn ho
  · exact ⟨m, .inl h⟩
  · exact ⟨m, .inr (.inl h)⟩
  · exact ⟨m, .inr (.inr ⟨h, hr.mono hlt.le le_rfl⟩)⟩

/-- Round 90. Appending occurrences that are not segments of `a` keeps the `seg` records. -/
theorem stage_seg_append {l : Launch (Except String Cursor)} {N E C A T r bx tx : Nat} {H X : History}
    (hseg : ∀ n o, H[n]? = some o → isSegOf (genAgent r bx tx) o = Bool.true →
      ∃ m, (∃ pc, l.start (genAgent r bx tx) = some pc ∧ segN (genAgent r bx tx) (H.take n) = 0 ∧
          o = segOcc l (genAgent r bx tx) pc m) ∨
        o = segOcc l (genAgent r bx tx) (.ok (qB114 N E C A T r bx tx)) m ∨
        (o = segOcc l (genAgent r bx tx) (.ok (qB115 N E C A T r bx tx)) m ∧
          RetBefore (genAgent r bx tx) r bx H n))
    (hX : ∀ o ∈ X, isSegOf (genAgent r bx tx) o = Bool.false) :
    ∀ n o, (H ++ X)[n]? = some o → isSegOf (genAgent r bx tx) o = Bool.true →
      ∃ m, (∃ pc, l.start (genAgent r bx tx) = some pc ∧ segN (genAgent r bx tx) ((H ++ X).take n) = 0 ∧
          o = segOcc l (genAgent r bx tx) pc m) ∨
        o = segOcc l (genAgent r bx tx) (.ok (qB114 N E C A T r bx tx)) m ∨
        (o = segOcc l (genAgent r bx tx) (.ok (qB115 N E C A T r bx tx)) m ∧
          RetBefore (genAgent r bx tx) r bx (H ++ X) n) := by
  intro n o hn ho
  rcases Nat.lt_or_ge n H.length with hlt | hge
  · exact stage_seg_lt hseg hlt hn ho
  · rw [List.getElem?_append_right hge] at hn
    rw [hX o (List.mem_of_getElem? hn)] at ho
    cases ho

theorem segN_append_nonseg {a : Agent} {H X : History} (hX : ∀ o ∈ X, isSegOf a o = Bool.false) :
    segN a (H ++ X) = segN a H := by
  have h0 : X.countP (isSegOf a) = 0 := List.countP_eq_zero.2 (fun o ho h => by rw [hX o ho] at h; cases h)
  rw [segN, List.countP_append, h0, Nat.add_zero]; rfl

/-- CANDIDATE (round 90, item 2). **One step keeps the program-state invariant.** -/
theorem StageInv.step {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    {r bx tx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1) (htx : tx < 128)
    {s u : Config (Except String Cursor)} {ch : Choice}
    (inv : StageInv (genK23Launch plan env σ₀ N E C A T) N E C A T r bx tx s)
    (move : step (genK23Launch plan env σ₀ N E C A T) s ch u) :
    StageInv (genK23Launch plan env σ₀ N E C A T) N E C A T r bx tx u := by
  cases move with
  | @segment b pc seg mem atPC code owner _ _ =>
    have hseg := stage_seg_append (X := [Occurrence.segment b (seg.reads s.mem) (seg.writes s.mem)]) inv.seg
    by_cases e : b = genAgent r bx tx
    · subst e
      have hlen : (s.history ++ [Occurrence.segment (genAgent r bx tx) (seg.reads s.mem) (seg.writes s.mem)]).take
          s.history.length = s.history := take_snoc_len _ _
      have hnew : ∀ n o, (s.history ++ [Occurrence.segment (genAgent r bx tx) (seg.reads s.mem) (seg.writes s.mem)])[n]? = some o →
          s.history.length ≤ n → n = s.history.length ∧ o = segOcc (genK23Launch plan env σ₀ N E C A T)
            (genAgent r bx tx) pc s.mem := fun n o hn hge => by
        obtain ⟨rfl, rfl⟩ := getElem?_snoc_ge hge hn
        subst code; exact ⟨rfl, rfl⟩
      rcases inv.pc _ atPC with ⟨pc0, e0, hs0, hz⟩ | e0 | e0 | e0 | ⟨e0, hret⟩
      · injection e0 with e0
        subst e0
        refine ⟨fun c hc => ?_, fun n o hn ho => ?_⟩
        · simp only [Function.update_self] at hc
          rcases genK23_startB_next_any plan env σ₀ hN hS hr h1 hbx htx hs0 s.mem with hf | hf <;>
            rw [hf] at hc <;> simp [Next.cursor] at hc
          exact .inr (.inl hc.symm)
        · rcases Nat.lt_or_ge n s.history.length with hlt | hge
          · exact stage_seg_lt inv.seg hlt hn ho
          · obtain ⟨rfl, rfl⟩ := hnew n o hn hge
            exact ⟨s.mem, .inl ⟨pc, hs0, by rw [hlen]; exact hz, rfl⟩⟩
      · cases e0
      · cases e0
        refine ⟨fun c hc => ?_, fun n o hn ho => ?_⟩
        · simp only [Function.update_self] at hc
          rw [genK23_syncB114_return plan env σ₀ hr hbx htx s.mem] at hc
          simp [Next.cursor] at hc
          exact .inr (.inr (.inr (.inl hc.symm)))
        · rcases Nat.lt_or_ge n s.history.length with hlt | hge
          · exact stage_seg_lt inv.seg hlt hn ho
          · obtain ⟨rfl, rfl⟩ := hnew n o hn hge
            exact ⟨s.mem, .inr (.inl rfl)⟩
      · cases e0
      · cases e0
        refine ⟨fun c hc => ?_, fun n o hn ho => ?_⟩
        · simp only [Function.update_self] at hc
          rw [genK23_finishB plan env σ₀ hr hbx htx s.mem] at hc
          simp [Next.cursor] at hc
        · rcases Nat.lt_or_ge n s.history.length with hlt | hge
          · exact stage_seg_lt inv.seg hlt hn ho
          · obtain ⟨rfl, rfl⟩ := hnew n o hn hge
            exact ⟨s.mem, .inr (.inr ⟨rfl, hret.mono le_rfl le_rfl⟩)⟩
    · have hab : genAgent r bx tx ≠ b := fun h => e h.symm
      have hX : ∀ o ∈ [Occurrence.segment b (seg.reads s.mem) (seg.writes s.mem)],
          isSegOf (genAgent r bx tx) o = Bool.false := fun o ho => by
        simp at ho; subst ho; simp [isSegOf, e]
      refine ⟨fun c hc => ?_, hseg hX⟩
      simp only [Function.update_of_ne hab] at hc
      rcases inv.pc c hc with ⟨pc0, e0, hs0, hz⟩ | h | h | h | ⟨h, hret⟩
      · exact .inl ⟨pc0, e0, hs0, by rw [segN_append_nonseg hX]; exact hz⟩
      · exact .inr (.inl h)
      · exact .inr (.inr (.inl h))
      · exact .inr (.inr (.inr (.inl h)))
      · exact .inr (.inr (.inr (.inr ⟨h, hret.mono le_rfl (by simp)⟩)))
  | @fire b h t k final values atPC owned events =>
    have hh : final.history = s.history ++ (h :: t).map (.issued b) := fireGroup_history events
    have hX : ∀ o ∈ (h :: t).map (Occurrence.issued b), isSegOf (genAgent r bx tx) o = Bool.false := fun o ho => by
      obtain ⟨x, -, rfl⟩ := List.mem_map.1 ho; rfl
    have hseg := stage_seg_append inv.seg hX
    refine ⟨fun c hc => ?_, fun n o hn ho => by simp only [hh] at hn ⊢; exact hseg n o hn ho⟩
    by_cases e : b = genAgent r bx tx
    · subst e
      simp only [Function.update_self, Option.some.injEq] at hc
      subst hc
      rcases inv.pc _ atPC with ⟨pc0, e0, -, -⟩ | e0 | e0 | e0 | ⟨e0, -⟩
      · cases e0
      · cases e0
        exact .inr (.inr (.inl rfl))
      · cases e0
      · cases e0
        refine .inr (.inr (.inr (.inr ⟨rfl, s.history.length, ?_, ?_⟩)))
        · show s.history.length < final.history.length
          rw [hh]; simp
        · show (final.history[s.history.length]? >>= Occurrence.event?) = _
          rw [hh, List.getElem?_append_right le_rfl]
          simp [Occurrence.event?]
      · cases e0
    · have hab : genAgent r bx tx ≠ b := fun h => e h.symm
      simp only [Function.update_of_ne hab] at hc
      show _ ∨ _
      rcases inv.pc c hc with ⟨pc0, e0, hs0, hz⟩ | h' | h' | h' | ⟨h', hret⟩
      · exact .inl ⟨pc0, e0, hs0, by show segN _ final.history = 0; rw [hh, segN_append_nonseg hX]; exact hz⟩
      · exact .inr (.inl h')
      · exact .inr (.inr (.inl h'))
      · exact .inr (.inr (.inr (.inl h')))
      · exact .inr (.inr (.inr (.inr ⟨h', by
          show RetBefore _ r bx final.history final.history.length
          rw [hh]; exact hret.mono le_rfl (by simp)⟩)))
  | deliver outstanding bound counter ordered disjointSignal access free =>
    rename_i pre post o b old
    have hX : ∀ o' ∈ [Occurrence.delivered o.owner o.transfer o.start], isSegOf (genAgent r bx tx) o' = Bool.false :=
      fun o' ho => by simp at ho; subst ho; rfl
    refine ⟨fun c hc => ?_, stage_seg_append inv.seg hX⟩
    rcases inv.pc c hc with ⟨pc0, e0, hs0, hz⟩ | h' | h' | h' | ⟨h', hret⟩
    · exact .inl ⟨pc0, e0, hs0, by show segN _ (s.history ++ _) = 0; rw [segN_append_nonseg hX]; exact hz⟩
    · exact .inr (.inl h')
    · exact .inr (.inr (.inl h'))
    · exact .inr (.inr (.inr (.inl h')))
    · exact .inr (.inr (.inr (.inr ⟨h', hret.mono le_rfl (by simp)⟩)))

/-- CANDIDATE (round 90, item 2). **The program-state invariant holds in every run.** -/
theorem genK23_stageInv {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    {r bx tx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1) (htx : tx < 128)
    {σ : DistState} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    StageInv (genK23Launch plan env σ₀ N E C A T) N E C A T r bx tx f := by
  suffices ∀ s, StageInv (genK23Launch plan env σ₀ N E C A T) N E C A T r bx tx s → ∀ {sched f},
      Run (genK23Launch plan env σ₀ N E C A T) s sched f →
        StageInv (genK23Launch plan env σ₀ N E C A T) N E C A T r bx tx f from
    this _ ⟨fun c hc => ?_, fun n o hn => by simp [Launch.initial] at hn⟩ run
  · simp only [Launch.initial, Option.map_eq_some_iff] at hc
    obtain ⟨pc, hpc, rfl⟩ := hc
    exact .inl ⟨pc, rfl, hpc, rfl⟩
  · intro s hs sched f run
    induction run with
    | nil => exact hs
    | cons st _ ih => exact ih (hs.step plan env σ₀ hN hS hr h1 hbx htx st)

end Stage

/-- CANDIDATE (round 90, item 2). **No `DataRace` pair between a thread's first segment and a segment
of a thread of the same CTA `bx ≥ 1` after that thread's `DD:114` return**: `genK23_noRace114S` with
the return found by `RetBefore`. -/
theorem genK23_noRace114R (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) {r bx t tx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1)
    (ht : t < 128) (htx : tx < 128) {i j : Nat} {oi : Occurrence}
    (hoi : f.history[i]? = some oi) (hsi : isSegOf (genAgent r bx t) oi = Bool.true)
    (hi0 : segN (genAgent r bx t) (f.history.take i) = 0)
    (hpj : (f.history[j]? >>= Occurrence.program?) = some (genAgent r bx tx))
    (hret : RetBefore (genAgent r bx tx) r bx f.history j) :
    ¬ ∃ x y p k k' m m', f.history[i]? = some x ∧ f.history[j]? = some y ∧
      x.access p k m ∧ y.access p k' m' ∧ (k.writes = Bool.true ∨ k'.writes = Bool.true) ∧
      ¬ Mode.AtomicFor x.owner y.owner m m' ∧ ¬ HB (genK23Launch plan env σ₀ N E C A T) f.history p i j := by
  obtain ⟨jr, hjj, hjr⟩ := hret
  obtain ⟨ob, hob, heb, -⟩ := genK23_prog_of_event plan env σ₀ run
    (by intro t' e; rw [half1_eq] at e; cases e) hjr
  have trB := trace_split_at hob
  rw [heb] at trB
  simp only [Option.toList_some, List.singleton_append] at trB
  have ord := genK23_order114 plan env σ₀ hN hS hP hNE hro hR run hlink hr h1 hbx trB t ht
  obtain ⟨ia, -, hia⟩ := mem_take_filterMap ord
  have hii := (genK23_first_before plan env σ₀ run hoi hsi hi0 hia).1
  have hpi : (f.history[i]? >>= Occurrence.program?) = some (genAgent r bx t) := by
    rw [hoi]; cases oi <;> simp_all [isSegOf, Occurrence.program?]
  exact genK23_noRace114 plan env σ₀ hN hS hP hNE hro hR run hlink hr h1 hbx ht htx hia hjr hpi hii hpj hjj

/-- CANDIDATE (round 90, item 2). **The `DD:114` barrier separates a thread's first segment from
every `qB115` segment of its CTA `bx ≥ 1`**, positional premises discharged. In every run from the
int32 range whose trace satisfies `K23LinkB`, let position `i` hold the first segment of thread `t`
(its start segment, `DD:102`–`DD:113`) and position `j` any segment of thread `tx` of the same CTA.
Then `j` ran at `tx`'s start (as its first segment) or at `qB114`, or `i` and `j` are not the two
positions of a `DataRace` at any cell. The `qB115` segment of `tx = 0` is the `DD:115`–`DD:117`
tail. The two other cases are item 9: two start segments, and the `qB114` segment. -/
theorem genK23_noRace114T (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) {r bx t tx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1)
    (ht : t < 128) (htx : tx < 128) {i j : Nat} {oi oj : Occurrence}
    (hoi : f.history[i]? = some oi) (hsi : isSegOf (genAgent r bx t) oi = Bool.true)
    (hi0 : segN (genAgent r bx t) (f.history.take i) = 0)
    (hoj : f.history[j]? = some oj) (hsj : isSegOf (genAgent r bx tx) oj = Bool.true) :
    (∃ m pc, (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some pc ∧
        segN (genAgent r bx tx) (f.history.take j) = 0 ∧
        oj = segOcc (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) pc m) ∨
      (∃ m, oj = segOcc (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) (.ok (qB114 N E C A T r bx tx)) m) ∨
      ¬ ∃ x y p k k' m m', f.history[i]? = some x ∧ f.history[j]? = some y ∧
        x.access p k m ∧ y.access p k' m' ∧ (k.writes = Bool.true ∨ k'.writes = Bool.true) ∧
        ¬ Mode.AtomicFor x.owner y.owner m m' ∧ ¬ HB (genK23Launch plan env σ₀ N E C A T) f.history p i j := by
  obtain ⟨m, ⟨pc, hs, hz, e⟩ | e | ⟨-, hret⟩⟩ :=
    (genK23_stageInv plan env σ₀ hN hS hr h1 hbx htx run).seg j oj hoj hsj
  · exact .inl ⟨m, pc, hs, hz, e⟩
  · exact .inr (.inl ⟨m, e⟩)
  · have hpj : (f.history[j]? >>= Occurrence.program?) = some (genAgent r bx tx) := by
      rw [hoj]; cases oj <;> simp_all [isSegOf, Occurrence.program?]
    exact .inr (.inr (genK23_noRace114R plan env σ₀ hN hS hP hNE hro hR run hlink hr h1 hbx ht htx hoi hsi hi0
      hpj hret))

/-! ## Round 90 B, item 9 (part): the `qB114` and `qB115` (`tx ≠ 0`) segments touch no cell -/

/-- CANDIDATE (round 90, item 9). **The `qB114` segment of a CTA `bx ≥ 1` thread has empty read and
write footprints** at every memory: between the two `DD:114` halves there is no statement. -/
theorem genK23_seg114_writes (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128) (m : DistState) :
    (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment
        (.ok (qB114 N E C A T r bx tx))).writes m = ∅ ∧
    (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment
        (.ok (qB114 N E C A T r bx tx))).reads m = ∅ := by
  rw [genK23_program plan env σ₀ hr hbx htx,
    (program_eq_hides _ _ _ (rfl : hidesL (qB114 N E C A T r bx tx).signals Bool.false
      (qB114 N E C A T r bx tx).todo = Bool.false)).1]
  have hn : Macro.anyNestedList (Cursor.site (qB114 N E C A T r bx tx).signals) (qB114 N E C A T r bx tx).code =
      Bool.false := rfl
  show (Nested.walk _ _ (qB114 N E C A T r bx tx) _).writes _ = ∅ ∧ (Nested.walk _ _ (qB114 N E C A T r bx tx) _).reads _ = ∅
  unfold Nested.walk
  rw [if_neg (by rw [hn]; decide)]
  simp only [Nested.flat, Cursor.checkedEffect, Cursor.effect, Cursor.localPrefix, hn, Bool.false_eq_true, if_false,
    LocalWord.writeback, Fx.seq, Fx.ok, Fx.cond]
  simp only [show (qB114 N E C A T r bx tx).pending = none from rfl, show (qB114 N E C A T r bx tx).code = [] from rfl]
  simp [stmtsFx, Fx.ok, bind, Except.bind]
  split <;> rfl

/-- CANDIDATE (round 90, item 9). **The `qB115` segment of a thread `tx ≠ 0` has empty read and write
footprints** at every memory: its `DD:115` guard `tx == 0` is false and reads no cell. -/
theorem genK23_seg115_ne (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128) (h0 : tx ≠ 0) (m : DistState) :
    (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment
        (.ok (qB115 N E C A T r bx tx))).writes m = ∅ ∧
    (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment
        (.ok (qB115 N E C A T r bx tx))).reads m = ∅ := by
  rw [genK23_program plan env σ₀ hr hbx htx,
    (program_eq_hides _ _ _ (rfl : hidesL (qB115 N E C A T r bx tx).signals Bool.false
      (qB115 N E C A T r bx tx).todo = Bool.false)).1]
  have hn : Macro.anyNestedList (Cursor.site (qB115 N E C A T r bx tx).signals) (qB115 N E C A T r bx tx).code =
      Bool.false := rfl
  show (Nested.walk _ _ (qB115 N E C A T r bx tx) _).writes _ = ∅ ∧ (Nested.walk _ _ (qB115 N E C A T r bx tx) _).reads _ = ∅
  unfold Nested.walk
  rw [if_neg (by rw [hn]; decide)]
  simp only [Nested.flat, Cursor.checkedEffect, Cursor.effect, Cursor.localPrefix, hn, Bool.false_eq_true, if_false,
    LocalWord.writeback, Fx.seq, Fx.ok, Fx.cond]
  simp only [show (qB115 N E C A T r bx tx).pending = none from rfl,
    show (qB115 N E C A T r bx tx).code = (bxRestW tx).drop 3 from rfl, tailB_eq]
  have hg := eval_tx0_false (f := {(qB115 N E C A T r bx tx).frame (DistState.single default) with memory := m}) h0 rfl
  simp [stmtsFx, stmtFx, Fx.ok, Fx.seq, Fx.cond, bind, Except.bind, hg]
  refine ⟨by split <;> rfl, ?_, by split <;> rfl⟩
  simp [Expr.evalReads]

theorem segOcc_noAccess {P : Type} {l : Launch P} {a : Agent} {pc : P} {m : DistState}
    (hw : ((l.program a).segment pc).writes m = ∅) (hr : ((l.program a).segment pc).reads m = ∅)
    (p : Addr) (k : AccessKind) (md : Dist.Mode) : ¬ (segOcc l a pc m).access p k md := by
  intro h
  cases k <;> cases md <;> simp_all [segOcc, Occurrence.access]

/-- CANDIDATE (round 90, items 2 and 9). **Only two start segments can race across the `DD:114`
barrier of a CTA `bx ≥ 1`.** Under the premises of `genK23_noRace114T`, let position `i` hold the
first segment of thread `t` and position `j` any segment of thread `tx`. Then either `j` is `tx`'s
first segment (its start segment, `DD:102`–`DD:113`), or `i` and `j` are not the two positions of a
`DataRace`: a `qB114` segment touches no cell (`genK23_seg114_writes`), and a `qB115` segment comes
after `tx`'s return. -/
theorem genK23_noRace114U (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) {r bx t tx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1)
    (ht : t < 128) (htx : tx < 128) {i j : Nat} {oi oj : Occurrence}
    (hoi : f.history[i]? = some oi) (hsi : isSegOf (genAgent r bx t) oi = Bool.true)
    (hi0 : segN (genAgent r bx t) (f.history.take i) = 0)
    (hoj : f.history[j]? = some oj) (hsj : isSegOf (genAgent r bx tx) oj = Bool.true) :
    segN (genAgent r bx tx) (f.history.take j) = 0 ∨
      ¬ ∃ x y p k k' m m', f.history[i]? = some x ∧ f.history[j]? = some y ∧
        x.access p k m ∧ y.access p k' m' ∧ (k.writes = Bool.true ∨ k'.writes = Bool.true) ∧
        ¬ Mode.AtomicFor x.owner y.owner m m' ∧ ¬ HB (genK23Launch plan env σ₀ N E C A T) f.history p i j := by
  rcases genK23_noRace114T plan env σ₀ hN hS hP hNE hro hR run hlink hr h1 hbx ht htx hoi hsi hi0 hoj hsj with
    ⟨_, _, _, hz, _⟩ | ⟨m, e⟩ | h
  · exact .inl hz
  · right
    rintro ⟨x, y, p, k, k', md, md', -, hy, -, hacc, -⟩
    rw [hoj, Option.some.injEq] at hy
    subst hy
    obtain ⟨hw, hrd⟩ := genK23_seg114_writes plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr hbx htx m
    rw [e] at hacc
    exact segOcc_noAccess hw hrd p k' md' hacc
  · exact .inr h

/-- CANDIDATE (round 90, items 2 and 9). **Inside a CTA `bx ≥ 1`, a `DataRace` pair of two segments
can only be two start segments.** In every run from the int32 range whose trace satisfies
`K23LinkB`, let positions `i < j` hold segments of threads `t` and `tx` of CTA `(r, bx)`. If they
are the two positions of a `DataRace` at some cell, both are their thread's first segment (start
segment, `DD:102`–`DD:113`). The other cases are excluded:
- a `qB114` segment touches no cell;
- a `qB115` segment of a thread `≠ 0` touches no cell;
- two `qB115` segments of thread 0 are ordered by program order;
- a start segment before a `qB115` segment is ordered by the `DD:114` barrier;
- a `qB115` segment of `t` before the start segment of `tx` is impossible, because `t`'s return
  comes after `tx`'s arrival, which comes after `tx`'s start segment. -/
theorem genK23_race_cta (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) {r bx t tx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1)
    (ht : t < 128) (htx : tx < 128) {i j : Nat} {oi oj : Occurrence} (hij : i < j)
    (hoi : f.history[i]? = some oi) (hsi : isSegOf (genAgent r bx t) oi = Bool.true)
    (hoj : f.history[j]? = some oj) (hsj : isSegOf (genAgent r bx tx) oj = Bool.true)
    (race : ∃ x y p k k' m m', f.history[i]? = some x ∧ f.history[j]? = some y ∧
      x.access p k m ∧ y.access p k' m' ∧ (k.writes = Bool.true ∨ k'.writes = Bool.true) ∧
      ¬ Mode.AtomicFor x.owner y.owner m m' ∧ ¬ HB (genK23Launch plan env σ₀ N E C A T) f.history p i j) :
    segN (genAgent r bx t) (f.history.take i) = 0 ∧ segN (genAgent r bx tx) (f.history.take j) = 0 := by
  obtain ⟨x, y, p, k, k', md, md', hx, hy, hax, hay, hwr, hat, nhb⟩ := race
  rw [hoi, Option.some.injEq] at hx
  rw [hoj, Option.some.injEq] at hy
  subst hx hy
  have hpi : (f.history[i]? >>= Occurrence.program?) = some (genAgent r bx t) := by
    rw [hoi]; cases oi <;> simp_all [isSegOf, Occurrence.program?]
  have hpj : (f.history[j]? >>= Occurrence.program?) = some (genAgent r bx tx) := by
    rw [hoj]; cases oj <;> simp_all [isSegOf, Occurrence.program?]
  have e1 : oi.program? = some (genAgent r bx t) := by rw [hoi] at hpi; simpa using hpi
  have e2 : oj.program? = some (genAgent r bx tx) := by rw [hoj] at hpj; simpa using hpj
  -- a segment that touches no cell is not in a race
  have quiet : ∀ {a : Nat} {o : Occurrence} {kk : AccessKind} {mm : Dist.Mode} {m : DistState} (_ : a < 128),
      o.access p kk mm → o = segOcc (genK23Launch plan env σ₀ N E C A T) (genAgent r bx a)
        (.ok (qB114 N E C A T r bx a)) m → False := fun ha hac e => by
    obtain ⟨hw, hrd⟩ := genK23_seg114_writes plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr hbx ha _
    rw [e] at hac; exact segOcc_noAccess hw hrd _ _ _ hac
  have quiet115 : ∀ {a : Nat} {o : Occurrence} {kk : AccessKind} {mm : Dist.Mode} {m : DistState} (_ : a < 128) (_ : a ≠ 0),
      o.access p kk mm → o = segOcc (genK23Launch plan env σ₀ N E C A T) (genAgent r bx a)
        (.ok (qB115 N E C A T r bx a)) m → False := fun ha h0 hac e => by
    obtain ⟨hw, hrd⟩ := genK23_seg115_ne plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr hbx ha h0 _
    rw [e] at hac; exact segOcc_noAccess hw hrd _ _ _ hac
  obtain ⟨mi, ⟨pci, -, hzi, -⟩ | ei | ⟨ei, hreti⟩⟩ :=
    (genK23_stageInv plan env σ₀ hN hS hr h1 hbx ht run).seg i oi hoi hsi
  · -- `i` is a start segment
    obtain ⟨mj, ⟨pcj, -, hzj, -⟩ | ej | ⟨-, hretj⟩⟩ :=
      (genK23_stageInv plan env σ₀ hN hS hr h1 hbx htx run).seg j oj hoj hsj
    · exact ⟨hzi, hzj⟩
    · exact (quiet htx hay ej).elim
    · exact (genK23_noRace114R plan env σ₀ hN hS hP hNE hro hR run hlink hr h1 hbx ht htx hoi hsi hzi hpj hretj
        ⟨_, _, p, k, k', md, md', hoi, hoj, hax, hay, hwr, hat, nhb⟩).elim
  · exact (quiet ht hax ei).elim
  · -- `i` is a `qB115` segment, after `t`'s return
    by_cases t0 : t = 0
    swap
    · exact (quiet115 ht t0 hax ei).elim
    obtain ⟨mj, ⟨pcj, -, hzj, -⟩ | ej | ⟨ej, -⟩⟩ :=
      (genK23_stageInv plan env σ₀ hN hS hr h1 hbx htx run).seg j oj hoj hsj
    · -- `tx`'s start segment `j` is before `tx`'s arrival, which is before `t`'s return, before `i`
      obtain ⟨jr, hjri, hjr⟩ := hreti
      obtain ⟨ob, hob, heb, -⟩ := genK23_prog_of_event plan env σ₀ run
        (by intro t' e; rw [half1_eq] at e; cases e) hjr
      have trB := trace_split_at hob
      rw [heb] at trB
      simp only [Option.toList_some, List.singleton_append] at trB
      have ord := genK23_order114 plan env σ₀ hN hS hP hNE hro hR run hlink hr h1 hbx trB tx htx
      obtain ⟨ia, hia_lt, hia⟩ := mem_take_filterMap ord
      have := (genK23_first_before plan env σ₀ run hoj hsj hzj hia).1
      omega
    · exact (quiet htx hay ej).elim
    · by_cases tx0 : tx = 0
      swap
      · exact (quiet115 htx tx0 hay ej).elim
      subst t0 tx0
      exact (nhb (Relation.TransGen.single ⟨oi, oj, hoi, hoj, hij, .inl ⟨_, e1, e2⟩⟩)).elim

#axiomsClean altInv_initial
#axiomsClean take_snoc_len
#axiomsClean getElem?_snoc_ge
#axiomsClean AltInv.step
#axiomsClean Run.altInv
#axiomsClean AltInv.first_lt
#axiomsClean issN_le_own
#axiomsClean mem_take_filterMap
#axiomsClean genK23_ret_before
#axiomsClean genK23_first_before
#axiomsClean genK23_noRace114S
#axiomsClean nw_nw
#axiomsClean s113_step
#axiomsClean s111_s113
#axiomsClean psum_congr
#axiomsClean psum_nat_nonneg
#axiomsClean psum_nat_mono
#axiomsClean k23CpmIn_of_cells
#axiomsClean k23CpmIn_of_counts
#axiomsClean bind_ok90
#axiomsClean iter_scope_shape
#axiomsClean chanLoopW_shape
#axiomsClean genK23_startB_next_any
#axiomsClean RetBefore.mono
#axiomsClean stage_seg_lt
#axiomsClean stage_seg_append
#axiomsClean segN_append_nonseg
#axiomsClean StageInv.step
#axiomsClean genK23_stageInv
#axiomsClean genK23_noRace114R
#axiomsClean genK23_noRace114T
#axiomsClean genK23_seg114_writes
#axiomsClean genK23_seg115_ne
#axiomsClean segOcc_noAccess
#axiomsClean genK23_noRace114U
#axiomsClean genK23_race_cta
#print axioms Run.altInv
#print axioms genK23_stageInv
#print axioms genK23_noRace114U
#print axioms genK23_race_cta
#print axioms genK23_startB_next_any
#print axioms s111_s113
#print axioms k23CpmIn_of_counts

end VeriTile.Bench.DeepEP.GeneratedK23
