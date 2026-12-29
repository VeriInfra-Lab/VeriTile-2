import bench.tilelang.deepep_v1.GeneratedK22Drf

/-! # K22 wrapper: execution of the rank tail (DL:147–152, #2597)

UNSIGNED. The earlier `genK22C_rankRed_hits` establishes the reads and writes.
Here the same induction retains the computed sum and executes the final store.
The hypotheses are the tail invariant, guarded rank-column bounds and the dtype
of the output. This result is local to a ready cursor after the second barrier.
-/

namespace VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.TileScaleDeepEPV1.Layout

open private assign lookupView from VeriTile.TileLang.DSL.Expr in
private theorem rank_output_ok {f : Expr.Frame} {x : Value} {r : Expr.Region}
    {N a : Nat} {v : Int}
    (hl : f.names.lookup `num_tokens_per_rank = some (.region r))
    (hax : r.axes = Expr.denseAxes [N]) (hd : r.dtype = .int) (h64 : r.int64 = Bool.false)
    (hx : Expr.eval f x = .ok (.integer a)) (ha : a < N)
    (hy : Expr.eval f (sc `sum) = .ok (.integer v)) (hv : -2^31 ≤ v ∧ v < 2^31) :
    ∃ g, Expr.step f (.assign (.index `num_tokens_per_rank [.atIndex x]) (sc `sum)) = .ok g := by
  have hs : Expr.subscripts f [.atIndex x] = .ok [.point a] := by
    simp [Expr.subscripts, hx, bind, Except.bind, pure, Except.pure]
    unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.integer
    rfl
  have hn := narrow_self hv
  rw [Int32.toInt_ofInt] at hn
  simp only [Expr.step, hy, assign, lookupView, hl, hs, select_one r N a hax ha, bind, Except.bind]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.narrow
  simp [hd, h64, hn, pure, Except.pure]

open private intBound from VeriTile.TileLang.Exec.Stmt in
private theorem rank_reduce_run (ctx : Worker)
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
    (ho64 : rout.int64 = Bool.false) (hin : K22RankRedSums rsh tx f.memory) :
    ∃ g, (stmtsFx ctx [.branch rankRedGuard [redAlloc, redInit, rankRedLoop, rankRedStore] []]
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run f = .ok g := by
  set lib := Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan
  obtain ⟨v, hcv, hsum⟩ := hin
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
  obtain ⟨g, e⟩ := rank_output_ok ((hl3 _ (by decide)).trans hout) hoax hod ho64 hix
    (by omega) hs3 (hsum 256 le_rfl)
  have h4 : (stmtFx ctx rankRedStore lib).run (expFrame f2 σ3 []) = .ok g := by
    simpa only [rankRedStore, stmtFx, stepFx] using e
  refine ⟨g, ?_⟩
  simp only [stmtsFx, Fx.seq, stmtFx_branch_run ctx lib hgv, decide_eq_true hG, if_true,
    e1', h2, h3, h4, Fx.ok, bind, Except.bind]

/-- The rank tail walks to the end. Threads outside the column range skip the
reduction and need no information about the initialized values of its input. -/
theorem genK22C_rankPost_run (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) {bx tx : Nat} (ctx : Worker) (hctx : ctx.allocs = k22Allocs)
    (htid : ctx.tid.isSome = Bool.true) (_ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (_h256 : L.threads = 256)
    (hb31 : L.rankBegin bx + 256 < 2^31) (hc8 : L.rankCount bx ≤ 8)
    (hcN : L.rankBegin bx + L.rankCount bx ≤ L.numRanks) (htx : tx < 256) {p : Cursor}
    (hTC : K22TailCur cfg clearCfg p) (σ : DistState)
    (hT : K22TailInv L rank bx tx ctx (p.frame σ))
    (hsums : tx < L.rankCount bx → ∀ rsh, (p.frame σ).names.lookup `tokens_per_rank_per_thread = some (.region rsh) →
      rsh.dtype = .int ∧ rsh.int64 = Bool.false ∧ K22RankRedSums rsh tx (p.frame σ).memory)
    (hout : ∀ r, (p.frame σ).names.lookup `num_tokens_per_rank = some (.region r) →
      r.dtype = .int ∧ r.int64 = Bool.false) :
    ∃ g rest, (Nested.walk ctx layout p
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run (p.frame σ) =
      .ok (g, rest) := by
  obtain ⟨hcode, hrest, hfree⟩ := k22TailCur_code h hr hTC
  obtain ⟨hltx, hth, hfi, ⟨rsh, hsh, hshb, hshax⟩, ⟨rb, hlb, -, hrbs, hvb⟩,
    ⟨re, _, -, hve⟩, ⟨rout, ho, _, hoax⟩⟩ := hT
  let lib := Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan
  have success : ∃ g, (stmtsFx ctx p.code lib).run (p.frame σ) = .ok g := by
    rw [hcode, dl118C_tail cfg clearCfg h hr]
    by_cases ht : tx < L.rankCount bx
    · obtain ⟨hd, h64, hin⟩ := hsums ht rsh hsh
      have hshs : ∀ i, rowCell8 rsh i tx ∉ regionSet (k22Var ctx `sum) := fun i hq => by
        obtain ⟨cta, t, hsp⟩ := k22Var_local ctx _ hq
        simp [rowCell8, hshb] at hsp
      exact rank_reduce_run ctx hctx htid hltx hth hfi hsh hshax hd h64 hshs ho hoax hlb
        hrbs hvb hve ⟨by omega, by omega⟩ (by omega) (by omega) (by omega) (by omega)
        (hout rout ho).1 (hout rout ho).2 hin
    · have hgv : Expr.eval (p.frame σ) rankRedGuard = .ok (.boolean Bool.false) := by
        have he := eval_lt_int (eval_add_int hvb (eval_ident hltx) ⟨by omega, by omega⟩) hve
        rw [decide_eq_false (by omega)] at he
        exact he
      refine ⟨p.frame σ, ?_⟩
      simp [stmtsFx, Fx.seq, stmtFx_branch_run ctx lib hgv, Fx.ok, bind, Except.bind]
  obtain ⟨g, hg⟩ := success
  refine ⟨g, [], ?_⟩
  change (Nested.walk ctx layout p lib).run (p.frame σ) = _
  simp [Nested.walk, hfree, Nested.flat, Cursor.checkedEffect, Fx.cond, Cursor.effect, Cursor.localPrefix,
    hTC.2.2.1, LocalWord.writeback, Fx.seq, Fx.ok, bind, Except.bind, hg, Cursor.cutAfter,
    hTC.2.2.2.1, hrest, Functor.map, Except.map]

#print axioms genK22C_rankPost_run

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
