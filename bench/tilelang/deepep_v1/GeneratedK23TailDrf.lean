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
leaves and its frame.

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

end VeriTile.Bench.DeepEP.GeneratedK23
