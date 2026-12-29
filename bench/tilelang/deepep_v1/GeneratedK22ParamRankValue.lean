import bench.tilelang.deepep_v1.GeneratedK22ParamDrf

/-!
# K22, value stored by the rank reduction (DL:147–152, #2597)

Unsigned. The final segment sees one completed column of the shared count
matrix. Its 256 additions and global int32 store are executed below. The
column premise is local to the post-barrier state. This file does not
derive it from a whole run or assert that a completed run exists.

The loop argument follows the nonfault proof of #3044, retaining the value
at DL:152 so that the write can be compared with specNumTokensPerRank.
-/

namespace VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.TileScaleDeepEPV1.Layout

open private assign lookupView from VeriTile.TileLang.DSL.Expr in
private theorem rank_output_value {f : Expr.Frame} {x : Value} {r : Expr.Region}
    {N a : Nat} {v : Int}
    (hl : f.names.lookup `num_tokens_per_rank = some (.region r))
    (hax : r.axes = Expr.denseAxes [N]) (hd : r.dtype = .int) (h64 : r.int64 = Bool.false)
    (hx : Expr.eval f x = .ok (.integer a)) (ha : a < N)
    (hy : Expr.eval f (sc `sum) = .ok (.integer v)) (hv : -2^31 ≤ v ∧ v < 2^31) :
    Expr.step f (.assign (.index `num_tokens_per_rank [.atIndex x]) (sc `sum)) =
      .ok { f with memory := f.memory.putCell (inCell r a) (.of .int v) } := by
  have hs : Expr.subscripts f [.atIndex x] = .ok [.point a] := by
    simp [Expr.subscripts, hx, bind, Except.bind, pure, Except.pure]
    unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.integer
    rfl
  have hn := narrow_self hv
  rw [Int32.toInt_ofInt] at hn
  simp only [Expr.step, hy, assign, lookupView, hl, hs, select_one r N a hax ha, bind, Except.bind]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.narrow
  simp [hd, h64, hn, pure, Except.pure, inCell]

open private intBound from VeriTile.TileLang.Exec.Stmt in
private theorem rank_reduce_value (ctx : Worker)
    (hctx : ctx.allocs = k22Allocs) (htid : ctx.tid.isSome = Bool.true) {f : Expr.Frame}
    {tx N : Nat} {bv ev : Int} {rsh rb rout : Expr.Region}
    (hltx : f.names.lookup `tx = some (.integer tx))
    (hth : f.names.lookup `threads = some (.integer 256)) (hfi : f.fixed.contains `i = Bool.false)
    (hsh : f.names.lookup `tokens_per_rank_per_thread = some (.region rsh))
    (hshax : rsh.axes = Expr.denseAxes [256, 8]) (hshd : rsh.dtype = .int)
    (hsh64 : rsh.int64 = Bool.false)
    (hshs : ∀ i, rowCell8 rsh i tx ∉ regionSet (k22Var ctx `sum))
    (hout : f.names.lookup `num_tokens_per_rank = some (.region rout))
    (hoax : rout.axes = Expr.denseAxes [N])
    (hlb : f.names.lookup `rank_begin_idx = some (.region rb))
    (hrbs : ∀ p ∈ regionSet rb, p ∉ regionSet (k22Var ctx `sum))
    (hvb : Expr.eval f (sc `rank_begin_idx) = .ok (.integer bv))
    (hve : Expr.eval f (sc `rank_end_idx) = .ok (.integer ev))
    (hbt : -2^31 ≤ bv + tx ∧ bv + tx < 2^31) (hbv0 : 0 ≤ bv) (hevN : ev ≤ N)
    (hG : bv + tx < ev) (htx8 : tx < 8) (hod : rout.dtype = .int)
    (ho64 : rout.int64 = Bool.false) {v : Nat → Int}
    (hcv : ∀ i < 256, f.memory.cell (rowCell8 rsh i tx) = .of .int (v i) ∧
      -2^31 ≤ v i ∧ v i < 2^31)
    (hsum : ∀ i ≤ 256, -2^31 ≤ ((List.range i).map v).sum ∧ ((List.range i).map v).sum < 2^31) :
    ∃ g, (stmtsFx ctx [.branch rankRedGuard [redAlloc, redInit, rankRedLoop, rankRedStore] []]
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run f = .ok g ∧
      g.memory.cell (inCell rout (bv + tx).toNat) = .of .int (((List.range 256).map v).sum) := by
  set lib := Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan
  have hloc : ∀ {g : Expr.Frame} {n : Name} {r : Expr.Region} {cs : List Index} {p : Addr},
      g.names.lookup n = some (.region r) → p ∈ Expr.indexCell g n cs → p ∈ regionSet r :=
    fun hl hp => by
    obtain ⟨r', hl', hp'⟩ := indexCell_region hp
    rw [hl] at hl'
    cases hl'
    exact hp'
  have hgv : Expr.eval f rankRedGuard = .ok (.boolean (decide (bv + tx < ev))) :=
    eval_lt_int (eval_add_int hvb (eval_ident hltx) hbt) hve
  have hfs : ctx.allocs.find? (·.name == `sum) = some ⟨`sum, .var (.string "int32") none⟩ := by
    rw [hctx]; rfl
  obtain ⟨f1, e1, hn1, hm1, hfl1⟩ := stmtFx_var_ok ctx lib htid `sum hfs f
  have hfx1 := stmtFx_var_fixed ctx lib htid `sum hfs e1
  have e1' : (stmtFx ctx redAlloc lib).run f = .ok f1 := e1
  have hs1 : f1.names.lookup `sum = some (.region (k22Var ctx `sum)) := by
    rw [hn1]; simp [List.lookup]
  have hl1 : ∀ n, (n == `sum) = Bool.false → f1.names.lookup n = f.names.lookup n := fun n h => by
    rw [hn1, lookup_cons_ne h]
  have h0 : Expr.eval f1 (.integer 0) = .ok (.integer 0) := by
    simp [Expr.eval, pure, Except.pure]
    rfl
  obtain ⟨f2, h2''⟩ := step_sc_store_ok (x := .integer 0) hs1 rfl rfl rfl h0
  have h2 : (stmtFx ctx redInit lib).run f1 = .ok f2 := by
    simpa only [redInit, stmtFx, stepFx] using h2''
  obtain ⟨hn2, hsum2⟩ := eval_sc_store hs1 rfl rfl rfl h0 (by norm_num) h2''
  have hfx2 : f2.fixed = f1.fixed := (step_fields h2'').1
  have hfl2 : f2.floats = f1.floats := (step_fields h2'').2
  have hfr2 : ∀ p, p ∉ regionSet (k22Var ctx `sum) → f2.memory.cell p = f.memory.cell p :=
    fun p hp => ((stepFx_sound ctx redInit).frame f1 f2 h2'' p fun h => hp (hloc hs1 h)).trans
      (by rw [hm1])
  have hl2 : ∀ n, (n == `sum) = Bool.false → f2.names.lookup n = f.names.lookup n := fun n h => by
    rw [hn2]; exact hl1 n h
  have hs2 : f2.names.lookup `sum = some (.region (k22Var ctx `sum)) := by rw [hn2]; exact hs1
  have hif : f2.fixed.contains `i = Bool.false := by
    rw [hfx2, hfx1]; simpa using hfi
  have hth2 : f2.names.lookup `threads = some (.integer 256) := (hl2 _ (by decide)).trans hth
  have hz : intBound f2 (.integer 0) = .ok 0 := by
    simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
  have hTb : intBound f2 (.ident `threads) = .ok 256 := by
    simp [intBound, eval_ident hth2, bind, Except.bind, pure, Except.pure]
  have h1b : intBound f2 (.integer 1) = .ok 1 := by
    simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
  have hplan : loopPlan f2 ⟨.serial, [⟨`i, .integer 0, .ident `threads, .integer 1⟩], [rankRedAdd]⟩ =
      .ok ((List.range 256).map fun (k : Nat) => [(`i, Expr.Scalar.integer ((0 : Int) + k))]) := by
    unfold loopPlan
    rw [serialPlan_unit _ _ _ _ _ _ _ hif hz hTb h1b [rankRedAdd]]
    have key : ∀ l : List Nat, List.flatMap (fun (a : Nat) => [((a : Nat) : Int)]) l =
        List.map (fun (a : Nat) => ((a : Nat) : Int)) l := fun l => by induction l <;> simp_all
    simp [key]
  have hrun3 := stmtFx_loop_run ctx lib (args := [.pos (.ident `threads)]) (bs := [`i])
    (it := `T.serial) (code := [rankRedAdd])
    (l := ⟨.serial, [⟨`i, .integer 0, .ident `threads, .integer 1⟩], [rankRedAdd]⟩) rfl f2
  rw [hplan] at hrun3
  set gI : Nat → List (Name × Expr.Scalar) :=
    fun (k : Nat) => [(`i, Expr.Scalar.integer ((0 : Int) + k))] with hgI
  set kI : List (Name × Expr.Scalar) → Fx := fun b => Fx.scope b (stmtsFx ctx [rankRedAdd] lib)
    with hkI
  set S : Nat → Int := fun m => ((List.range m).map v).sum with hSdef
  let I : Nat → Expr.Frame → Prop := fun m F => ∃ σ, F = expFrame f2 σ [] ∧
    Expr.eval F (sc `sum) = .ok (.integer (S m)) ∧
    ∀ p, p ∉ regionSet (k22Var ctx `sum) → σ.cell p = f.memory.cell p
  have hk : ∀ m F, m < 256 → I m F →
      ∃ F', (kI (gI m)).run F = .ok F' ∧ I (m + 1) F' := by
    rintro m F hm ⟨σ, rfl, hsS, hσ⟩
    set F' := expFrame f2 σ (gI m ++ []) with hF'
    have hFn : ∀ n, (n == `i) = Bool.false → F'.names.lookup n = f2.names.lookup n := fun n h => by
      show ((`i, _) :: f2.names).lookup n = _
      rw [lookup_cons_ne h]
    have hshF : F'.names.lookup `tokens_per_rank_per_thread = some (.region rsh) := by
      rw [hFn _ (by decide), hl2 _ (by decide)]; exact hsh
    have hiF : Expr.eval F' (.ident `i) = .ok (.integer (m : Nat)) := by
      apply eval_ident; show ((`i, _) :: f2.names).lookup `i = _; simp [List.lookup]
    have htxF : Expr.eval F' (.ident `tx) = .ok (.integer tx) := by
      apply eval_ident; rw [hFn _ (by decide), hl2 _ (by decide)]; exact hltx
    have hsF : F'.names.lookup `sum = some (.region (k22Var ctx `sum)) := by
      rw [hFn _ (by decide)]; exact hs2
    have hsS' : Expr.eval F' (sc `sum) = .ok (.integer (S m)) := by
      rw [eval_sc_congr (f := expFrame f2 σ []) (hFn _ (by decide)) rfl rfl]; exact hsS
    have hcF : F'.memory.cell { rsh.base with offset := rsh.base.offset + m * 8 + tx } =
        .of .int (v m) := (hσ _ (hshs m)).trans (hcv m hm).1
    have hxF := eval_index2 hshF hshax hshd hsh64 hiF htxF hm htx8 hcF (hcv m hm).2
    have hSm : S (m + 1) = S m + v m := by
      simp only [hSdef, List.range_succ, List.map_append, List.sum_append, List.map_cons,
        List.map_nil, List.sum_cons, List.sum_nil, add_zero]
    obtain ⟨g, hg, hgn, hgf, hgs⟩ := step_add_sc_ok hsF rfl rfl rfl hsS' hxF
      (by rw [← hSm]; exact hsum (m + 1) (by omega))
    have hg' : (stmtFx ctx rankRedAdd lib).run F' = .ok g := by
      simpa only [rankRedAdd, stmtFx, stepFx] using hg
    refine ⟨expFrame f2 g.memory [], ?_, g.memory, rfl, ?_, fun p hp => ?_⟩
    · show (Fx.scope (gI m) (stmtsFx ctx [rankRedAdd] lib)).run (expFrame f2 σ []) = _
      rw [scope_expFrame]
      simp only [stmtsFx, Fx.seq, Fx.ok]
      rw [show (stmtFx ctx rankRedAdd lib).run (expFrame f2 σ (gI m ++ [])) = .ok g from hg']
      rfl
    · rw [hSm, ← hgs]
      refine eval_sc_congr ?_ rfl hgf.symm
      show f2.names.lookup `sum = g.names.lookup `sum
      rw [hgn, hsF, hs2]
    · refine ((stepFx_sound ctx rankRedAdd).frame F' g hg p fun h => hp ?_).trans (hσ p hp)
      exact hloc hsF (by simpa only [rankRedAdd, stepFx, Expr.stepWrites] using h)
  have hI0 : I 0 f2 := ⟨f2.memory, rfl, by simpa [hSdef] using hsum2, hfr2⟩
  obtain ⟨f3, e3, σ3, rfl, hs3, hσ3⟩ := Fx.iter_range'_ok gI kI I 256
    (fun m F hm hF => hk m F hm hF) 256 0 f2 (by omega) hI0
  have h3 : (stmtFx ctx rankRedLoop lib).run f2 = .ok (expFrame f2 σ3 []) := by
    show (stmtFx ctx (.loop [`i] `T.serial [.pos (.ident `threads)] [rankRedAdd]) lib).run f2 = _
    rw [hrun3]
    simp only [bind, Except.bind]
    rw [List.range_eq_range']
    exact e3
  have hl3 : ∀ n, (n == `sum) = Bool.false →
      (expFrame f2 σ3 []).names.lookup n = f.names.lookup n := fun n h => hl2 n h
  have heb3 : Expr.eval (expFrame f2 σ3 []) (sc `rank_begin_idx) = .ok (.integer bv) := by
    rw [eval_sc_stable hlb hrbs (hl3 _ (by decide))
      (by show f2.floats = _; rw [hfl2, hfl1]) hσ3]
    exact hvb
  have hix : Expr.eval (expFrame f2 σ3 []) (.binary .add (sc `rank_begin_idx) (.ident `tx)) =
      .ok (.integer (((bv + tx).toNat : Nat) : Int)) := by
    rw [Int.toNat_of_nonneg (by omega)]
    exact eval_add_int heb3 (eval_ident ((hl3 _ (by decide)).trans hltx)) hbt
  have e := rank_output_value ((hl3 _ (by decide)).trans hout) hoax hod ho64 hix
    (by omega) hs3 (hsum 256 le_rfl)
  let g := { expFrame f2 σ3 [] with
    memory := σ3.putCell (inCell rout (bv + tx).toNat) (.of .int (S 256)) }
  have h4 : (stmtFx ctx rankRedStore lib).run (expFrame f2 σ3 []) = .ok g := by
    simpa only [rankRedStore, stmtFx, stepFx] using e
  refine ⟨g, ?_, DistState.cell_putCell _ _ _⟩
  simp only [stmtsFx, Fx.seq, stmtFx_branch_run ctx lib hgv, decide_eq_true hG, if_true,
    e1', h2, h3, h4, Fx.ok, bind, Except.bind]


/-- A valid output lane identifies its destination even on the short last CTA. -/
theorem k22P_rank_column_sum {L : LayoutParams} (h : K22PShape L)
    {bx tx : Nat} (hs : L.smBegin ≤ bx) (ht : tx < L.rankCount bx) :
    ((List.range 256).map fun i => (L.threadRankCount bx i tx : Int)).sum =
      (L.specNumTokensPerRank ⟨L.rankBegin bx + tx, L.rankBegin_add_lt_numRanks ht⟩ : Int) := by
  have hcast : ((List.range 256).map fun i => (L.threadRankCount bx i tx : Int)).sum =
      (((List.range 256).map fun i => L.threadRankCount bx i tx).sum : Int) := by
    rw [Nat.cast_list_sum, List.map_map]; rfl
  rw [hcast, ← h.h256, range_map_sum_eq]
  let r : Fin L.numRanks := ⟨L.rankBegin bx + tx, L.rankBegin_add_lt_numRanks ht⟩
  have u := L.rank_unique hs (L.rank_bx_bounds r).1 ht (L.rank_col_lt_count r) (L.rank_decomp r).symm
  change _ = (L.specNumTokensPerRank r : Int)
  rw [u.1, u.2]
  exact congrArg Nat.cast (L.sum_threadRankCount_eq_spec r)

/-- DL:152 writes the pure per-rank token count, including when top-k has
multiple expert hits for that rank. The input is the matrix of thread-local
counts, with no assumed sum, bound on partial sums or prior output value. -/
theorem k22P_rank_tail_value {L : LayoutParams} (h : K22PShape L)
    {rank : Rank} {bx tx : Nat} (hs : L.smBegin ≤ bx) (hb : bx < L.numSMs)
    (ht : tx < L.rankCount bx) (ctx : Worker) (hctx : ctx.allocs = k22Allocs)
    (htid : ctx.tid.isSome = Bool.true)
    (layout : Addr → Option Frontend.SignalRegion.Reading) {p : Cursor}
    (hTC : K22TailCur k22WCfg k22WClear p) (σ : DistState)
    (hT : K22TailInv L rank bx tx ctx (p.frame σ))
    (hshd : ∀ r, p.names.lookup `tokens_per_rank_per_thread = some (.region r) →
      r.dtype = .int ∧ r.int64 = Bool.false)
    (hout : ∀ r, p.names.lookup `num_tokens_per_rank = some (.region r) →
      r.dtype = .int ∧ r.int64 = Bool.false)
    (hc : ∀ i < 256, σ.cell (k22φ L (Layout.shRankAddr rank bx i tx)) =
      .of .int (L.threadRankCount bx i tx)) :
    ∃ g, (Nested.walk ctx layout p
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run (p.frame σ) =
        .ok (g, []) ∧
      g.memory.cell (Layout.numTokensPerRankAddr rank (L.rankBegin bx + tx)) =
        .of .int (L.specNumTokensPerRank ⟨L.rankBegin bx + tx, L.rankBegin_add_lt_numRanks ht⟩) := by
  have hh : RankClearBarrier k22WClear := ⟨rfl⟩
  obtain ⟨hcode, hrest, hfree⟩ := k22TailCur_code hh rfl hTC
  obtain ⟨hb31, hc8, hcN⟩ := h.hLb bx hs hb
  obtain ⟨hltx, hth, hfi, ⟨rsh, hsh, hshb, hshax⟩, ⟨rb, hlb, -, hrbs, hvb⟩,
    ⟨re, _, -, hve⟩, ⟨rout, ho, hob, hoax⟩⟩ := hT
  have hshs : ∀ i, rowCell8 rsh i tx ∉ regionSet (k22Var ctx `sum) := fun i hq => by
    obtain ⟨cta, t, hsp⟩ := k22Var_local ctx _ hq
    simp [rowCell8, hshb] at hsp
  have hm : ∀ i < 256, σ.cell (rowCell8 rsh i tx) =
      .of .int (L.threadRankCount bx i tx) := by
    intro i hi
    rw [rowCell8_shRank hshb L]
    exact hc i hi
  obtain ⟨v, hcv, hsum⟩ := K22RankRedSums_of_counts L h.hT h.h256 hm
  have heq : (List.range 256).map v =
      (List.range 256).map fun i => (L.threadRankCount bx i tx : Int) := by
    apply List.map_congr_left
    intro i hi
    have hvi := (hcv i (List.mem_range.mp hi)).1.symm.trans (hm i (List.mem_range.mp hi))
    simpa only [VeriTile.Triton.MemCell.of, Sigma.mk.injEq, heq_eq_eq, true_and] using hvi
  obtain ⟨g, hg, hv⟩ := rank_reduce_value ctx hctx htid hltx hth hfi hsh hshax
    (hshd rsh hsh).1 (hshd rsh hsh).2 hshs ho hoax hlb hrbs hvb hve
    ⟨by omega, by omega⟩ (by omega) (by omega) (by omega) (by omega)
    (hout rout ho).1 (hout rout ho).2 hcv hsum
  refine ⟨g, ?_, ?_⟩
  · have r : (stmtsFx ctx p.code (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run
        (p.frame σ) = .ok g := by
      rw [hcode, dl118C_tail k22WCfg k22WClear hh rfl]; exact hg
    simp [Nested.walk, hfree, Nested.flat, Cursor.checkedEffect, Fx.cond, Cursor.effect,
      Cursor.localPrefix, hTC.2.2.1, LocalWord.writeback, Fx.seq, Fx.ok, bind, Except.bind,
      r, Cursor.cutAfter, hTC.2.2.2.1, hrest,
      Functor.map, Except.map]
  · rw [heq, k22P_rank_column_sum h hs ht] at hv
    simpa [inCell, hob, Layout.numTokensPerRankAddr] using hv

#axiomsClean k22P_rank_column_sum
#axiomsClean k22P_rank_tail_value

/-- Read back the count from an actual generated segment step. The simulation
relation supplies the post-wait cursor pin. Shared values, dtypes and rank
bounds at that cursor are explicit premises, not output hypotheses. -/
theorem k22P_rank_step_value {L : LayoutParams} (h : K22PShape L)
    {rank : Rank} {bx tx : Nat} (hs : L.smBegin ≤ bx) (hb : bx < L.numSMs)
    (ht : tx < L.rankCount bx) {env : Dist.Launch Unit} {initH : DistState}
    {s t : Config (Except String Cursor)} {u : Config K22PC}
    (hR : K22SimRel k22WCfg k22WClear L rank initH s u)
    {p : Cursor}
    (hp : s.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = some (.ready (.ok p)))
    (hu : u.pc (.thread (Layout.layoutCta rank bx) 0 tx) = some (.ready (afterWaitPC L bx tx)))
    (hvb : Expr.eval (p.frame s.mem) (sc `rank_begin_idx) = .ok (.integer (L.rankBegin bx)))
    (hve : Expr.eval (p.frame s.mem) (sc `rank_end_idx) =
      .ok (.integer (L.rankBegin bx + L.rankCount bx)))
    (hshd : ∀ r, p.names.lookup `tokens_per_rank_per_thread = some (.region r) →
      r.dtype = .int ∧ r.int64 = Bool.false)
    (hout : ∀ r, p.names.lookup `num_tokens_per_rank = some (.region r) →
      r.dtype = .int ∧ r.int64 = Bool.false)
    (hc : ∀ i < 256, s.mem.cell (k22φ L (Layout.shRankAddr rank bx i tx)) =
      .of .int (L.threadRankCount bx i tx))
    (st : step (k22PLaunch L rank env) s
      (.agent (.thread (Layout.layoutCta rank bx) (tx / 32) tx)) t) :
    t.mem.cell (Layout.numTokensPerRankAddr rank (L.rankBegin bx + tx)) =
      .of .int (L.specNumTokensPerRank ⟨L.rankBegin bx + tx, L.rankBegin_add_lt_numRanks ht⟩) := by
  let a := k22PArgs L L.numRanks rank bx tx
  have hagt := k22PArgs_agent L L.numRanks rank bx tx
  have hpin := k22Seen_rankPostPin hR hs hp hu
  have hTC : K22TailCur k22WCfg k22WClear p := k22RankPostPin_fields hpin
  have hT := k22TailInv_of_rankPostPin L rank s.mem hagt hpin hvb hve
  have hth : k22PFull L rank a.threadAgent = some a :=
    k22PThreads_self rfl hb (lt_of_lt_of_le ht ((h.hLb bx hs hb).2.1.trans (by decide)))
  obtain ⟨g, hw, hv⟩ := k22P_rank_tail_value h hs hb ht a.worker rfl (k22Worker_tid a)
    a.signalRegion hTC s.mem hT hshd hout hc
  have hnf := (k22TailCur_code (show RankClearBarrier k22WClear from ⟨rfl⟩) rfl hTC).2.2
  rw [← hagt] at hp st
  cases st with
  | fire pc => rw [hp] at pc; cases pc
  | segment pc code _ _ success =>
    rw [hp] at pc
    cases pc
    subst code
    unfold k22PLaunch at success
    rw [(genLaunchC_program_nested hth (.inr hnf)).1] at success
    simp only [Nested.program, Fx.segment, Walk.fx] at success
    change (Prod.fst <$> (Nested.walk a.worker a.signalRegion p _).run (p.frame s.mem)).toOption.map
      (·.memory) = _ at success
    rw [hw] at success
    cases Option.some.inj success
    exact hv

#axiomsClean k22P_rank_step_value

/-! Local witness for the final (three-column) CTA. The cursor is built at
the tail, and does not claim that a barrier fired. In particular the matrix
is explicitly initialized here. -/
namespace RankValueExample

abbrev worker := (k22PArgs k22PTail 11 10 10 2).worker

def state : DistState :=
  { k22PMem k22PTail 11 10 with
    cell := fun q =>
      if q.region = ⟨"tokens_per_rank_per_thread"⟩ then
        .of .int (k22PTail.threadRankCount 10 (q.offset / 8) (q.offset % 8))
      else if q.region = (k22Var worker `rank_begin_idx).base.region then .of .int 8
      else if q.region = (k22Var worker `rank_end_idx).base.region then .of .int 11
      else .of .int 0 }

def tailCursor : Cursor where
  names := [(SyncCut.phaseName, .integer 4), (SyncCut.threadsName, .integer 256),
    (`threads, .integer 256), (`tx, .integer 2),
    (`tokens_per_rank_per_thread, .region
      ⟨⟨.shared (Layout.layoutCta 10 10), "tokens_per_rank_per_thread", 0⟩,
        Expr.denseAxes [256, 8], .int, Bool.false⟩),
    (`rank_begin_idx, .region (k22Var worker `rank_begin_idx)),
    (`rank_end_idx, .region (k22Var worker `rank_end_idx))] ++ k22PTens k22PTail 10
  fixed := []
  floats := none
  todo := (armOf (dl118C k22WCfg k22WClear)).drop 9 ++ (genBodyC k22WCfg k22WClear).drop 16

/-- Lane 2 of the last CTA writes a nonzero value to a formerly zero
cell, with 257 tokens, 33 experts, 11 ranks and top-k 3. -/
private theorem tailChanged :
    let addr := Layout.numTokensPerRankAddr 10 10
    ∃ g, (Nested.walk worker (k22PArgs k22PTail 11 10 10 2).signalRegion tailCursor
      (Ops.threadLibraryAt worker.mode worker.support worker.rounding k22Plan)).run
        (tailCursor.frame state) = .ok (g, []) ∧
      g.memory.cell addr = .of .int (k22PTail.specNumTokensPerRank ⟨10, by decide⟩) ∧
      g.memory.cell addr ≠ state.cell addr := by
  intro addr
  have hTC : K22TailCur k22WCfg k22WClear tailCursor := ⟨rfl,rfl,rfl,rfl,rfl,rfl⟩
  have hT : K22TailInv k22PTail 10 10 2 worker (tailCursor.frame state) := by
    refine ⟨rfl, rfl, rfl, ⟨_, rfl, rfl, rfl⟩, ⟨_, rfl, k22Var_ownLocal _ _,
      k22Var_disj _ (by decide), ?_⟩, ⟨_, rfl, k22Var_ownLocal _ _, ?_⟩, ⟨_, rfl, rfl, rfl⟩⟩
    · change Expr.eval _ _ = .ok (.integer 8)
      exact eval_index1 (f := tailCursor.frame state) (n := `rank_begin_idx) (x := .integer 0)
        (r := k22Var worker `rank_begin_idx) (N := 1) (a := 0) rfl rfl rfl rfl
        (by simp [Expr.eval, pure, Except.pure]; rfl) (by decide) rfl (by decide)
    change Expr.eval _ _ = .ok (.integer 11)
    exact eval_index1 (f := tailCursor.frame state) (n := `rank_end_idx) (x := .integer 0)
      (r := k22Var worker `rank_end_idx) (N := 1) (a := 0) rfl rfl rfl rfl
      (by simp [Expr.eval, pure, Except.pure]; rfl) (by decide) rfl (by decide)
  have hc : ∀ i < 256, state.cell (k22φ k22PTail (Layout.shRankAddr 10 10 i 2)) =
      .of .int (k22PTail.threadRankCount 10 i 2) := by
    intro i _
    rw [k22φ_shRank, φSh_rank]
    simp [state, show (i * 8 + 2) / 8 = i by omega, show (i * 8 + 2) % 8 = 2 by omega]
  obtain ⟨g, hg, hv⟩ := k22P_rank_tail_value k22PTail_shape (by decide : k22PTail.smBegin ≤ 10)
    (by decide) (by decide : 2 < k22PTail.rankCount 10) worker rfl rfl
    (k22PArgs k22PTail 11 10 10 2).signalRegion hTC state hT
    (by intro r hr; cases hr; exact ⟨rfl, rfl⟩) (by intro r hr; cases hr; exact ⟨rfl, rfl⟩) hc
  refine ⟨g, hg, hv, ?_⟩
  have hpos : 0 < k22PTail.specNumTokensPerRank ⟨10, by decide⟩ := by
    apply Finset.sum_pos'
    · intro t _; exact Nat.zero_le _
    · exact ⟨⟨30, by decide⟩, Finset.mem_univ _, by decide⟩
  change g.memory.cell (Layout.numTokensPerRankAddr 10 (k22PTail.rankBegin 10 + 2)) ≠
    .of .int 0
  rw [hv]
  change VeriTile.Triton.MemCell.of .int (k22PTail.specNumTokensPerRank ⟨10, by decide⟩) ≠ _
  intro he
  have hzero := congrArg (fun x => x.readAs .int) he
  change some (k22PTail.specNumTokensPerRank ⟨10, by decide⟩ : Int) = some (0 : Int) at hzero
  have := Option.some.inj hzero
  omega

/-- The program segment selected by the generated launch executes this
tail cursor. Its old output is zero and the resulting count is positive. -/
theorem changed (env : Dist.Launch Unit) :
    let a := Agent.thread (Layout.layoutCta 10 10) 0 2
    let addr := Layout.numTokensPerRankAddr 10 10
    ∃ m, (((k22PLaunch k22PTail 10 env).program a).segment (.ok tailCursor)).run state = some m ∧
      m.cell addr = .of .int (k22PTail.specNumTokensPerRank ⟨10, by decide⟩) ∧
      m.cell addr ≠ state.cell addr := by
  intro a addr
  let b := k22PArgs k22PTail 11 10 10 2
  have ht : k22PFull k22PTail 10 b.threadAgent = some b :=
    k22PThreads_self rfl (by decide) (by decide)
  have tc : K22TailCur k22WCfg k22WClear tailCursor := ⟨rfl,rfl,rfl,rfl,rfl,rfl⟩
  have hnf := (k22TailCur_code (show RankClearBarrier k22WClear from ⟨rfl⟩) rfl tc).2.2
  obtain ⟨g, hg, hv, hd⟩ := tailChanged
  refine ⟨g.memory, ?_, hv, hd⟩
  unfold k22PLaunch
  rw [show a = b.threadAgent from (k22PArgs_agent k22PTail 11 10 10 2).symm,
    (genLaunchC_program_nested ht (.inr hnf)).1]
  simp only [Nested.program, Fx.segment, Walk.fx]
  change (Prod.fst <$> (Nested.walk b.worker b.signalRegion tailCursor _).run
    (tailCursor.frame state)).toOption.map (·.memory) = _
  rw [hg]
  rfl

#axiomsClean changed

end RankValueExample

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
