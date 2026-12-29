import bench.tilelang.deepep_v1.GeneratedK22ParamFinish

/-! # The K22 expert reduction value on the generated DL:106–108 arm (#2597)

UNSIGNED. The result consumes the post-barrier shared column of strided counts.
It identifies the exact global store with the specification, including for a
partial expert CTA. The generated prefix simulation supplies the column.
The last-writer argument lifts this result to every completed launch. -/
namespace VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open Layout (LayoutParams)
open private expert_reduce from bench.tilelang.deepep_v1.GeneratedK22Correct
namespace ParamExpert

theorem expert_sum (L : LayoutParams) {bx tx : Nat} (ht : tx < L.expertCount bx)
    (h256 : L.threads = 256) :
    ((List.range 256).map (fun i => (L.threadExpertCount bx i tx : Int))).sum =
      (L.specNumTokensPerExpert ⟨L.expertBegin bx + tx, L.expertBegin_add_lt_numExperts ht⟩ : Int) := by
  let e : Fin L.numExperts := ⟨L.expertBegin bx + tx, L.expertBegin_add_lt_numExperts ht⟩
  have hU := L.expert_unique ht (L.expert_col_lt_count e) (L.expert_decomp e).symm
  change _ = (L.specNumTokensPerExpert e : Int)
  rw [← L.sum_threadExpertCount_eq_spec e, ← hU.1, ← hU.2, ← range_map_sum_eq (fun i => L.threadExpertCount bx i tx), h256,
    Nat.cast_list_sum, List.map_map]
  rfl

/-- The writer's actual generated reduction and store, for any selected
expert column. The destination starts at offset zero on the executing rank. -/
theorem expert_store (L : LayoutParams) (r : Rank) {bx tx : Nat}
    (ht : tx < L.expertCount bx) (h256 : L.threads = 256) (h4 : L.expertsPerSM = 4)
    (hB : K22ExpertCountBound L) (hne : L.numExperts < 2^31)
    (ctx : Worker) (hctx : ctx.allocs = k22Allocs) (htid : ctx.tid.isSome = Bool.true)
    {f : Expr.Frame} {rsh rb rout : Expr.Region}
    (hltx : f.names.lookup `tx = some (.integer tx))
    (hth : f.names.lookup `threads = some (.integer 256)) (hfi : f.fixed.contains `i = Bool.false)
    (hsh : f.names.lookup `tokens_per_expert_per_thread = some (.region rsh))
    (hshax : rsh.axes = Expr.denseAxes [256, 4]) (hshd : rsh.dtype = .int)
    (hsh64 : rsh.int64 = Bool.false)
    (hshs : ∀ i, rowCell rsh i tx ∉ regionSet (k22Var ctx `sum))
    (hout : f.names.lookup `num_tokens_per_expert = some (.region rout))
    (hbase : rout.base = Layout.numTokensPerExpertAddr r 0)
    (hoax : rout.axes = Expr.denseAxes [L.numExperts])
    (hod : rout.dtype = .int) (ho64 : rout.int64 = Bool.false)
    (hlb : f.names.lookup `expert_begin_idx = some (.region rb))
    (hrbs : ∀ p ∈ regionSet rb, p ∉ regionSet (k22Var ctx `sum))
    (hvb : Expr.eval f (sc `expert_begin_idx) = .ok (.integer (L.expertBegin bx)))
    (hve : Expr.eval f (sc `expert_end_idx) = .ok (.integer (L.expertEnd bx)))
    (hc : ∀ i < 256, f.memory.cell (rowCell rsh i tx) = .of .int (L.threadExpertCount bx i tx)) :
    ∃ g, (stmtsFx ctx ((armOf (dl95C k22WCfg k22WClear)).drop 2)
          (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run f = .ok g ∧
      g.memory.cell (Layout.numTokensPerExpertAddr r (L.expertBegin bx + tx)) =
        .of .int (L.specNumTokensPerExpert ⟨L.expertBegin bx + tx, L.expertBegin_add_lt_numExperts ht⟩) ∧
      (∀ n, (n == `sum) = Bool.false → g.names.lookup n = f.names.lookup n) ∧
      ∀ p : Addr, (∀ c t, p.space ≠ .local c t) →
        p ≠ Layout.numTokensPerExpertAddr r (L.expertBegin bx + tx) →
          g.memory.cell p = f.memory.cell p := by
  obtain ⟨v, hv, hs⟩ := K22RedSums_of_counts L hB h256 hc
  have htx := L.expertCount_le_expertsPerSM bx
  have he : L.expertEnd bx ≤ L.numExperts := min_le_right _ _
  have hg : L.expertBegin bx + tx < L.expertEnd bx := by
    unfold LayoutParams.expertCount at ht
    omega
  obtain ⟨g, run, val, names, frame⟩ := expert_reduce ctx hctx htid hltx hth hfi hsh hshax hshd
    hsh64 hshs hout hoax hlb hrbs hvb hve (by omega) (by omega) (by omega)
    (by omega) (by omega) hod ho64 v hv hs
  have hd : inCell rout ((L.expertBegin bx : Int) + tx).toNat =
      Layout.numTokensPerExpertAddr r (L.expertBegin bx + tx) := by
    simp [inCell, hbase, Layout.numTokensPerExpertAddr]
  rw [hd] at val frame
  have hv' : (List.range 256).map v =
      (List.range 256).map (fun i => (L.threadExpertCount bx i tx : Int)) := by
    refine List.map_congr_left fun i hi => ?_
    have hi' := List.mem_range.mp hi
    have eq := (hv i hi').1.symm.trans (hc i hi')
    have read := congrArg (fun c : Triton.MemCell => c.readAs .int) eq
    exact Option.some.inj read
  rw [hv', expert_sum L ht h256] at val
  refine ⟨g, run, val, names, fun p hl hn => frame p (fun h => ?_) hn⟩
  exact hl _ _ h.1

private theorem expert_tail_frame (ctx : Worker) (hctx : ctx.allocs = k22Allocs)
    (htid : ctx.tid.isSome = Bool.true)
    (hst : ctx.storage `rank_begin_idx ≠ ctx.storage `rank_end_idx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (lib : Ops.Library) {p : Scale.Cursor}
    (htodo : p.todo = k22ExpPost k22WCfg k22WClear) (hsig : p.signals = [])
    (hpend : p.pending = none) (hterm : p.terminal = none) (σ : DistState)
    {g : Expr.Frame}
    (hgr : (stmtFx ctx (.branch redGuard [redAlloc, redInit, redLoop, redStore] []) lib).run
      (p.frame σ) = .ok g) {bx ne nr : Int} (hg : K22RankHeadIn g bx ne nr) :
    ∃ f, (Nested.walk ctx layout p lib).run (p.frame σ) = .ok (f, []) ∧
      ∀ q : Addr, (∀ c t, q.space ≠ .local c t) → f.memory.cell q = g.memory.cell q := by
  have hnest : Macro.anyNestedList (Scale.Cursor.site p.signals) p.code = Bool.true := by
    rw [Scale.Cursor.code, htodo, hsig]
    exact k22ExpPost_nested k22WCfg k22WClear ⟨rfl⟩ rfl
  obtain ⟨hbx, heps, hne, hrps, hnr, hner, hnrr, hrb, hexp⟩ := hg
  obtain ⟨g', e', hrb', hre', -⟩ := genK22_rankHead6_ok ctx lib hctx htid hst g hbx heps hne hrps
    hnr hner hnrr hrb
  obtain ⟨-, -, -, -, -, -, hb118, -, hs118, -⟩ :=
    genK22C_body_split k22WCfg k22WClear ⟨rfl⟩ rfl rfl
  have hneg : ¬ ((bx - (ne + 3) / 4) * 8 ≥ 0) := by omega
  refine ⟨g', ?_, fun q hq => genK22_rankHead6_memL ctx lib hctx htid e' q (hq _ _)⟩
  unfold Nested.walk
  rw [if_pos hnest, hpend, hsig, htodo, k22ExpPost_eq k22WCfg k22WClear rfl, Nested.walkL,
    walkS_plain ctx [] _ lib (by decide +kernel)]
  simp only [Walk.seq, LocalWord.writeback, Fx.ok, hgr, bind, Except.bind]
  rw [genBodyC_drop9 k22WCfg k22WClear ⟨rfl⟩, walkL_append,
    walkL_plain ctx [] _ lib _ _ _ (by decide +kernel), e']
  rw [Nested.walkL, Nested.walkS, if_neg (by rw [hs118]; decide), if_pos hb118]
  simp only [Walk.cond, eval_rankGuard hrb' hre', decide_eq_false hneg, Bool.false_and,
    bind, Except.bind, genBodyC_drop16 k22WCfg k22WClear ⟨rfl⟩, Nested.walkL]
  simp [Walk.leaf, Nested.check, Scale.Cursor.cutAfter, Nested.resume, Scale.Cursor.rest, hterm]


/-- The reduction, global store and entire post-barrier walk, including
the following local rank-head allocations and skipped rank branch. -/
theorem expert_walk (L : LayoutParams) (r : Rank) {bx tx : Nat} (a : ScaleArgs)
    (hctx : a.worker.allocs = k22Allocs) (ht : tx < L.expertCount bx)
    (h256 : L.threads = 256) (h4 : L.expertsPerSM = 4) (hB : K22ExpertCountBound L)
    {p : Scale.Cursor} (σ : DistState)
    (pin : K22PostPin k22WCfg k22WClear L (Layout.layoutCta r bx) bx tx p)
    (hvb : Expr.eval (p.frame σ) (sc `expert_begin_idx) = .ok (.integer (L.expertBegin bx)))
    (hve : Expr.eval (p.frame σ) (sc `expert_end_idx) = .ok (.integer (L.expertEnd bx)))
    (dtype : ∀ out, (p.frame σ).names.lookup `num_tokens_per_expert = some (.region out) →
      out.dtype = .int ∧ out.int64 = Bool.false)
    (counts : ∀ i < 256, σ.cell (k22φ L (Layout.shExpertAddr r bx i tx)) =
      .of .int (L.threadExpertCount bx i tx)) :
    ∃ g, (Nested.walk a.worker a.signalRegion p
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run
        (p.frame σ) = .ok (g, []) ∧
      g.memory.cell (Layout.numTokensPerExpertAddr r (L.expertBegin bx + tx)) =
        .of .int (L.specNumTokensPerExpert ⟨L.expertBegin bx + tx, L.expertBegin_add_lt_numExperts ht⟩) ∧
      ∀ q : Addr, (∀ c t, q.space ≠ .local c t) →
        q ≠ Layout.numTokensPerExpertAddr r (L.expertBegin bx + tx) →
          g.memory.cell q = σ.cell q := by
  obtain ⟨htodo, hsig, hpend, hterm, ns, hns, htx, hth, hfi,
    ⟨rsh, hsh, hshax, hshd, hsh64, hbase⟩, ⟨rout, hout, hoax, hbaseO⟩,
    ⟨rb, _, hlb, -, -, -, hrbS, -, -⟩,
    ⟨ne, nr, hbx, heps, hne, hrps, hnr, hner, hnrr, hrb, hexp, hNE, -⟩, -⟩ := pin
  let lib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan
  have hF : ∀ n, (n == SyncCut.phaseName) = Bool.false →
      (p.frame σ).names.lookup n = ns.lookup n := fun n hn => by
    show p.names.lookup n = _
    rw [hns, lookup_cons_ne hn, lookup_cons_ne hn]
  have hcnt : ∀ i < 256, (p.frame σ).memory.cell (rowCell rsh i tx) =
      .of .int (L.threadExpertCount bx i tx) := by
    intro i hi
    rw [rowCell_shExp hbase L]
    exact counts i hi
  have hrbs : ∀ q ∈ regionSet rb, q ∉ regionSet (k22Var a.worker `sum) :=
    fun q hq hq' => hrbS (hq.2.symm.trans hq'.2)
  have hshs : ∀ i, rowCell rsh i tx ∉ regionSet (k22Var a.worker `sum) := fun i h => by
    obtain ⟨c, t, hsp⟩ := k22Var_local a.worker _ h
    simp [rowCell, hbase] at hsp
  have hout' := (hF `num_tokens_per_expert (by decide)).trans hout
  obtain ⟨hd, h64⟩ := dtype _ hout'
  obtain ⟨g, run, val, names, frame⟩ := expert_store L r ht h256 h4 hB (by omega)
    a.worker hctx (k22Worker_tid a) ((hF `tx (by decide)).trans htx)
    ((hF `threads (by decide)).trans hth) hfi
    ((hF `tokens_per_expert_per_thread (by decide)).trans hsh) hshax hshd hsh64 hshs
    hout' hbaseO hoax hd h64 ((hF `expert_begin_idx (by decide)).trans hlb) hrbs hvb hve hcnt
  rw [dl95C_drop2 k22WCfg k22WClear rfl] at run
  obtain ⟨g', hg', he⟩ := stmtsFx_cons_inv _ _ run
  have eq : g' = g := Except.ok.inj he
  subst g'
  have hG : ∀ n, (n == `sum) = Bool.false → (n == SyncCut.phaseName) = Bool.false →
      g.names.lookup n = ns.lookup n := fun n hn hn' => (names n hn).trans (hF n hn')
  have head : K22RankHeadIn g bx ne nr :=
    ⟨(hG `bx (by decide) (by decide)).trans hbx,
      (hG `experts_per_sm (by decide) (by decide)).trans heps,
      (hG `num_experts (by decide) (by decide)).trans hne,
      (hG `ranks_per_sm (by decide) (by decide)).trans hrps,
      (hG `num_ranks (by decide) (by decide)).trans hnr, hner, hnrr, hrb, hexp⟩
  have hst : a.worker.storage `rank_begin_idx ≠ a.worker.storage `rank_end_idx := by
    show (`rank_begin_idx : Name).toString (escape := Bool.false) ≠
      (`rank_end_idx : Name).toString (escape := Bool.false)
    decide
  obtain ⟨z, hw, hf⟩ := expert_tail_frame a.worker hctx (k22Worker_tid a) hst a.signalRegion lib
    htodo hsig hpend hterm σ hg' head
  exact ⟨z, hw, (hf _ (fun _ _ => by simp [Layout.numTokensPerExpertAddr])).trans val,
    fun q hq hn => (hf q hq).trans (frame q hq hn)⟩

#axiomsClean expert_walk
open GeneratedK22ParamCorrect (Input)
open GeneratedK22ParamRankTransfer (launch reach)
open GeneratedK22DrfTransfer (k22WCfg_loweredAllocs)
open private ready_step output_dtype expert_counts from bench.tilelang.deepep_v1.GeneratedK22ParamCorrect
open private run_cut from bench.tilelang.deepep_v1.GeneratedK22Correct

private theorem step_mem {P : Type} {l : Launch P} {s y : Config P} {a : Agent} {p : P}
    (hp : s.pc a = some (.ready p)) {m : DistState}
    (hs : ((l.program a).segment p).run s.mem = some m)
    (st : step l s (.agent a) y) : y.mem = m := by
  cases st with
  | segment atPC code _ _ success =>
    rw [hp] at atPC
    cases atPC
    subst code
    exact Option.some.inj (success.symm.trans hs)
  | fire atPC => rw [hp] at atPC; cases atPC

/-- At an active expert reader after the barrier return, there is a generated
step. Every such step stores the full expert count on the executing rank.
Its other nonlocal cells are unchanged. -/
theorem expert_step_value {tk : Input} {env : Launch Unit} {initH : DistState}
    {s : Config (Except String Scale.Cursor)} {u : Config Layout.K22PC}
    (hr : reach tk.L tk.rank env initH
      ((Layout.k22Launch tk.L tk.rank {}).initial initH) s u)
    {bx tx : Nat} {p : Scale.Cursor} (hsm : bx < tk.L.smBegin) (ht : tx < tk.L.expertCount bx)
    (hp : s.pc (.thread (Layout.layoutCta tk.rank bx) (tx / 32) tx) = some (.ready (.ok p)))
    (hu : u.pc (.thread (Layout.layoutCta tk.rank bx) 0 tx) = some (.ready (afterWaitPC tk.L bx tx))) :
    let addr := Layout.numTokensPerExpertAddr tk.rank (tk.L.expertBegin bx + tx)
    let actor := Agent.thread (Layout.layoutCta tk.rank bx) (tx / 32) tx
    let l := launch tk.L tk.rank env
    (∃ y, step l s (.agent actor) y) ∧
    ∀ y, step l s (.agent actor) y →
      y.mem.cell addr = .of .int (tk.L.specNumTokensPerExpert
        ⟨tk.L.expertBegin bx + tx, tk.L.expertBegin_add_lt_numExperts ht⟩) ∧
      ∀ q : Addr, (∀ c t, q.space ≠ .local c t) → q ≠ addr → y.mem.cell q = s.mem.cell q := by
  dsimp only
  obtain ⟨h256, hB, hEPS, -, -, hP⟩ := (k22P_localStep_pairs tk.h tk.hr tk.hrng env initH
    (u0 := (Layout.k22Launch tk.L tk.rank {}).initial initH)).2
  obtain ⟨a, q, ha, hagt, he, hctx, hpin, hvb, hve⟩ := hP hr hsm hp hu
  cases he
  obtain ⟨g, hw, val, frame⟩ := expert_walk tk.L tk.rank a hctx ht h256 hEPS hB s.mem hpin
    (by simpa [LayoutParams.expertBegin, hEPS] using hvb)
    (by simpa [LayoutParams.expertEnd, LayoutParams.expertBegin, hEPS] using hve)
    (fun _ hl => output_dtype (tk := tk) hr k22WCfg_loweredAllocs hp (.inl rfl) hl)
    (fun i hi => by rw [k22φ_shExp_φSh]; exact expert_counts (tk := tk) hr hsm hu ht i hi)
  rw [hagt] at hp ⊢
  have h := run_cut _ _ _ _ _ (simReach_runs hr).1.choose_spec a.threadAgent
  rw [hp] at h
  have hs : (((launch tk.L tk.rank env).program a.threadAgent).segment (.ok p)).run s.mem =
      some g.memory := by
    rw [(genLaunchC_program_nested ha (.inl (k22WalkG_noLoopHide _ _ p h.1))).1]
    change (Prod.fst <$> (Nested.walk a.worker a.signalRegion p _).run
      (p.frame s.mem)).toOption.map (·.memory) = _
    rw [hw]
    rfl
  refine ⟨ready_step (tk := tk) hr hp hs, fun y st => ?_⟩
  rw [step_mem hp hs st]
  exact ⟨val, frame⟩

#axiomsClean expert_step_value
#print axioms expert_step_value

open GeneratedK22DrfTransfer (K22AccCls)
open GeneratedK22ParamRankTransfer (initial)

private theorem only_expert {L : LayoutParams} {r bx tx : Nat} (ht : tx < L.expertCount bx)
    (b t j : Nat) (h : K22AccCls L r b t .store
      (Layout.numTokensPerExpertAddr r (L.expertBegin bx + tx)) j) : b = bx ∧ t = tx := by
  rcases h with ⟨h, -⟩ | ⟨-, -, ⟨col, h | h⟩ | ⟨_, _, _, _, _, h⟩⟩ |
    ⟨-, -, ⟨_, ht', h⟩ | ⟨_, _, h⟩⟩
  · cases h
  · cases h
  · cases h
  · exact False.elim ((by decide : ("num_tokens_per_expert" : Triton.RegionName) ≠
      "is_token_in_rank") (congrArg Addr.region h))
  · exact L.expert_unique ht' ht (congrArg Addr.offset h.symm)
  · exact False.elim ((by decide : ("num_tokens_per_expert" : Triton.RegionName) ≠
      "num_tokens_per_rank") (congrArg Addr.region h))

/-- After an active expert's unique writer is finished its generated
int32 output is exactly the number of matching top-k choices. -/
theorem expert_finished (tk : Input) (env : Launch Unit)
    {sched : Schedule} {s : Config (Except String Scale.Cursor)}
    (run : Run (launch tk.L tk.rank env) (initial tk.L tk.rank env) sched s)
    {bx tx : Nat} (hb : bx < tk.L.smBegin) (ht : tx < tk.L.expertCount bx)
    (hdone : s.pc (ParamFinal.writer tk bx tx) = none) :
    s.mem.cell (Layout.numTokensPerExpertAddr tk.rank (tk.L.expertBegin bx + tx)) =
      .of .int (tk.L.specNumTokensPerExpert
        ⟨tk.L.expertBegin bx + tx, tk.L.expertBegin_add_lt_numExperts ht⟩) := by
  have hb' : bx < tk.L.numSMs := by unfold LayoutParams.numSMs; omega
  have ht' : tx < 256 := by
    have := tk.L.expertCount_le_threads bx
    have := tk.h.h256
    omega
  refine ParamFinal.finish_value tk env (k22PMem tk.L tk.L.numRanks tk.rank) hb' ht'
    (.inr (.inr (.inl ⟨_, tk.L.expertBegin_add_lt_numExperts ht, rfl⟩))) rfl rfl
    (only_expert ht) _ ?_ run hdone
  intro x u p reach hp hu y st
  exact ((expert_step_value (tk := tk) reach hb ht hp hu).2 y st).1

/-- On every complete generated run the executing rank's entire
num_tokens_per_expert array agrees with the mathematical count. -/
theorem expert_complete (tk : Input) (env : Launch Unit)
    {sched : Schedule} {s : Config (Except String Scale.Cursor)}
    (run : Run (launch tk.L tk.rank env) (initial tk.L tk.rank env) sched s)
    (hc : Complete s) (e : Fin tk.L.numExperts) :
    s.mem.cell (Layout.numTokensPerExpertAddr tk.rank e.val) =
      .of .int (tk.L.specNumTokensPerExpert e) := by
  have h := expert_finished tk env run (tk.L.expert_bx_lt_smBegin e)
    (tk.L.expert_col_lt_count e) (hc.1 _)
  simpa only [tk.L.expert_decomp e, Fin.eta] using h

/-- Nonempty partial expert block on a nonzero executor. Token 32's first
choice contributes, and on the same completed run the writer returns. -/
theorem expert_tail_complete (env : Launch Unit) :
    ∃ sched s, Run (launch k22PTail 10 env) (initial k22PTail 10 env) sched s ∧
      Complete s ∧ s.mem.cell (Layout.numTokensPerExpertAddr 10 32) =
        .of .int (k22PTail.specNumTokensPerExpert ⟨32, by decide⟩) ∧
      0 < k22PTail.specNumTokensPerExpert ⟨32, by decide⟩ ∧
      s.mem.cell (Layout.numTokensPerExpertAddr 10 32) ≠
        (initial k22PTail 10 env).mem.cell (Layout.numTokensPerExpertAddr 10 32) ∧
      ∀ bx tx : Nat, bx < 11 → tx < 256 →
        ∃ (w : Nat) (e : Emission),
          s.history[w]? = some (.issued (.thread (Layout.layoutCta 10 bx) (tx / 32) tx) e) ∧
          e.event = SyncCut.half (Layout.layoutCta 10 bx) 256 (2 * k22J k22PTail bx + 1) := by
  let tk : Input := ⟨k22PTail, 10, k22PTail_shape, by decide, by
    intro t j
    simp only [k22PTail]
    omega⟩
  obtain ⟨sched, s, run, hc, fired⟩ := GeneratedK22ParamCorrect.k22P_tail_returns env
  have v := expert_complete tk env run hc ⟨32, by decide⟩
  refine ⟨sched, s, run, hc, v, ?_, ?_, fired⟩
  · unfold Layout.LayoutParams.specNumTokensPerExpert
    refine Finset.sum_pos' (fun _ _ => Nat.zero_le _) ⟨⟨32, by decide⟩, Finset.mem_univ _, ?_⟩
    refine Finset.sum_pos' (fun _ _ => Nat.zero_le _) ⟨⟨0, by decide⟩, Finset.mem_univ _, ?_⟩
    decide
  · change s.mem.cell (Layout.numTokensPerExpertAddr tk.rank (⟨32, by decide⟩ : Fin tk.L.numExperts).val) ≠ .real 0
    rw [v]
    intro h
    cases h

#axiomsClean expert_tail_complete
#print axioms expert_tail_complete

#axiomsClean expert_finished
#axiomsClean expert_complete
#print axioms expert_complete

#axiomsClean expert_sum
#axiomsClean expert_store
#print axioms expert_store
end ParamExpert
end VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
