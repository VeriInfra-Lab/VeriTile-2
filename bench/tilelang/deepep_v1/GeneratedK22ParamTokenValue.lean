import bench.tilelang.deepep_v1.GeneratedK22ParamDrf

/-!
# K22 symbolic token flags (#2597)

Unsigned. Follow the generated DL:127–145 loops. Each visited cell receives a
Boolean even when the incoming value already equals the specification.
-/

namespace VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.TileScaleDeepEPV1.Layout

namespace TokenFlags

/-- The dense global address and the specification at the same destination. -/
def Value (L : LayoutParams) (rank : Rank) (bx : Nat) (t : Fin L.numTokens)
    (σ : DistState) (k : Nat) (hk : k < L.rankCount bx) : Prop :=
  σ.cell (k22φ L (Layout.isTokenInRankAddr rank t.val (L.rankBegin bx + k))) =
    .of .bool (L.specIsTokenInRank t ⟨_, L.rankBegin_add_lt_numRanks hk⟩)

/-- Both branches execute a Boolean store. DL:143 touches only the shared count.
No initial value of the flag is assumed. -/
theorem column (L : LayoutParams) (rank : Rank) (bx tx : Nat) (t : Fin L.numTokens) (k : Nat) (W : Set Addr)
    (c : Worker) (lib : Ops.Library) (h8 : L.ranksPerSM ≤ 8)
    (hk : k < L.rankCount bx)
    (hV : k22TokW L rank bx t.val ∪ k22ShW L rank bx tx ⊆ W) {f0 : Expr.Frame}
    (hB : K22Base L rank bx tx W f0) (hi : f0.names.lookup `i = some (.integer t.val))
    {rin : Expr.Region} (hrl : f0.names.lookup `is_in_rank = some (.region rin))
    (hrW : ∀ p ∈ regionSet rin, p ∉ k22TokW L rank bx t.val ∪ k22ShW L rank bx tx) {v : Int}
    (hv : Expr.eval f0 (.index `is_in_rank [.atIndex (.integer k)]) = .ok (.integer v))
    (hiff : 0 < v ↔ 0 < L.localIsInRank bx t k)
    (hbool : ∀ r, f0.names.lookup `is_token_in_rank = some (.region r) → r.dtype = .bool)
    {σ : DistState}
    (hσ : ∀ p, p ∉ k22TokW L rank bx t.val ∪ k22ShW L rank bx tx → σ.cell p = f0.memory.cell p)
    {G : Expr.Frame}
    (hrun : (stmtsFx c [.branch guard141 [dl142Stmt Bool.true, dl143Stmt] [dl142Stmt Bool.false]]
      lib).run (expFrame f0 σ [(`j, .integer ((L.rankBegin bx + k : Nat) : Int))]) = .ok G) :
    Value L rank bx t G.memory k hk := by
  set F := expFrame f0 σ [(`j, .integer ((L.rankBegin bx + k : Nat) : Int))] with hF
  have hFn : ∀ n, (n == `j) = Bool.false → F.names.lookup n = f0.names.lookup n :=
    fun n hn => lookup_cons_ne hn
  have hmF : ∀ p, p ∉ W → F.memory.cell p = f0.memory.cell p := fun p hp => hσ p (fun h => hp (hV h))
  have hCI : K22ColInv L rank bx tx t.val k W F := by
    refine ⟨hB.stable (fun n hn => hFn n ?_) rfl hmF, (hFn _ (by decide)).trans hi, ?_⟩
    · simp only [k22BaseNames, List.mem_cons, List.not_mem_nil, or_false] at hn
      rcases hn with rfl | rfl | rfl | rfl | rfl <;> decide
    · show ((`j, _) :: f0.names).lookup `j = _
      simp [List.lookup]
  have hc8 : k < 8 := lt_of_lt_of_le hk ((L.rankCount_le_ranksPerSM bx).trans h8)
  have hcolF := k22ColInv_colEval hCI hc8
  have hvF : Expr.eval F (.index `is_in_rank [.atIndex (.integer k)]) = .ok (.integer v) := by
    rw [eval_idx_stable (by omega) hrl hrW (hFn _ (by decide)) rfl hσ]; exact hv
  have hgd := eval_guard141 hcolF (by omega) hvF
  obtain ⟨G1, h1, h1'⟩ := k22_seq_ok hrun
  simp only [stmtsFx, Fx.ok, Except.ok.injEq] at h1'
  subst h1'
  rw [stmtFx_branch_run c lib hgd] at h1
  obtain ⟨rt, hrt, hbt, haxt⟩ := hCI.1.tok
  have hne := k22φ_tok_ne_shRank L rank t.val (L.rankBegin bx + k) bx tx k
  have store : ∀ b : Bool, (stmtFx c (dl142Stmt b) lib).run F =
      .ok { F with memory := σ.putCell (k22φ L (Layout.isTokenInRankAddr rank t.val (L.rankBegin bx + k))) (.of .bool b) } := by
    intro b
    have e := step_bool_store2_ok (f := F) hrt haxt
      (hbool rt ((hFn _ (by decide)).symm.trans hrt)) (eval_ident hCI.2.1)
      (eval_ident hCI.2.2) t.isLt (L.rankBegin_add_lt_numRanks hk) b
    rw [hbt] at e
    simp only [stmtFx, stepFx, dl142Stmt, k22φ_tok]
    simpa using e
  have hs := hiff.trans (L.localIsInRank_pos_iff hk t)
  unfold Value
  by_cases hpos : 0 < v
  · rw [decide_eq_true hpos, if_pos rfl, stmtsFx_cons_ok c lib (store Bool.true)] at h1
    obtain ⟨F2, e2, e2'⟩ := k22_seq_ok h1
    simp only [stmtsFx, Fx.ok, Except.ok.injEq] at e2'
    subst e2'
    obtain ⟨rs, hrs, hbs, _⟩ := hCI.1.sh
    rw [(stepFx_sound c dl143Stmt).frame _ _ e2 _ (by
      show _ ∉ Expr.stepWrites _ dl143Stmt
      intro hw
      obtain ⟨rs', hl', he, -⟩ := indexCell_region (n := `tokens_per_rank_per_thread)
        (coords := [.atIndex (.ident `tx), .atIndex (.binary .sub (.ident `j) (sc `rank_begin_idx))]) hw
      change F.names.lookup _ = _ at hl'
      rw [hrs] at hl'
      cases hl'
      rw [k22φ_tok, hbs] at he
      cases he), hs.mp hpos]
    simp
  · rw [decide_eq_false hpos, if_neg (by decide), stmtsFx_cons_ok c lib (store Bool.false)] at h1
    simp only [stmtsFx, Fx.ok, Except.ok.injEq] at h1
    subst h1
    have hfalse := Bool.eq_false_iff.mpr (mt hs.mpr hpos)
    simp [hfalse]

/-- The column sweep retains the flags already written in this row. -/
theorem columns (L : LayoutParams) (rank : Rank) (bx tx : Nat) (t : Fin L.numTokens) (W : Set Addr)
    (c : Worker) (lib : Ops.Library) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8)
    (hV : k22TokW L rank bx t.val ∪ k22ShW L rank bx tx ⊆ W) {f0 : Expr.Frame}
    (hB : K22Base L rank bx tx W f0) (hi : f0.names.lookup `i = some (.integer t.val))
    (hjf : f0.fixed.contains `j = Bool.false)
    {rin : Expr.Region} (hrl : f0.names.lookup `is_in_rank = some (.region rin))
    (hrW : ∀ p ∈ regionSet rin, p ∉ k22TokW L rank bx t.val ∪ k22ShW L rank bx tx)
    (hin : ∀ col, col < L.rankCount bx → ∃ v : Int,
      Expr.eval f0 (.index `is_in_rank [.atIndex (.integer col)]) = .ok (.integer v) ∧
      (0 < v ↔ 0 < L.localIsInRank bx t col))
    (hdt : ∀ rsh, f0.names.lookup `tokens_per_rank_per_thread = some (.region rsh) →
      rsh.dtype = .int ∧ rsh.int64 = Bool.false)
    (hbool : ∀ r, f0.names.lookup `is_token_in_rank = some (.region r) → r.dtype = .bool)
    {g : Expr.Frame} (hrun : (stmtFx c dl140Stmt lib).run f0 = .ok g) :
    (∀ p, p ∉ k22TokW L rank bx t.val ∪ k22ShW L rank bx tx → g.memory.cell p = f0.memory.cell p) ∧
    ∀ col, ∀ hc : col < L.rankCount bx, Value L rank bx t g.memory col hc := by
  obtain ⟨r4, h4, -, h4e⟩ := hB.rb
  obtain ⟨r5, h5, -, h5e⟩ := hB.re
  unfold dl140Stmt at hrun
  rw [stmtFx_loop_run c lib dl140_loopForm f0, genK22_dl140_plan hjf h4e h5e, bind_ok_eq,
    List.range_eq_range'] at hrun
  let I : Nat → DistState → Prop := fun m σ =>
    (∀ p, p ∉ k22TokW L rank bx t.val ∪ k22ShW L rank bx tx → σ.cell p = f0.memory.cell p) ∧
    ∀ col, ∀ hc : col < L.rankCount bx, col < m → Value L rank bx t σ col hc
  have hk : ∀ m σ G, m < L.rankCount bx → I m σ →
      (stmtsFx c [.branch guard141 [dl142Stmt Bool.true, dl143Stmt] [dl142Stmt Bool.false]] lib).run
        (expFrame f0 σ [(`j, .integer ((L.rankBegin bx + m : Nat) : Int))]) = .ok G →
      I (m + 1) G.memory := by
    intro m σ G hm hI hG
    obtain ⟨v, hv, hiff⟩ := hin m hm
    obtain ⟨ha, -⟩ := genK22_dl141_val L rank bx tx t m W c lib htx h8 hm hV hB hi hrl hrW hv
      hiff hdt hI.1 hG
    have htokV : k22φ L (Layout.isTokenInRankAddr rank t.val (L.rankBegin bx + m)) ∈
        k22TokW L rank bx t.val ∪ k22ShW L rank bx tx :=
      .inl ⟨m, hm, rfl⟩
    have hshV : k22φ L (Layout.shRankAddr rank bx tx m) ∈
        k22TokW L rank bx t.val ∪ k22ShW L rank bx tx := .inr ⟨m, hm, rfl⟩
    refine ⟨fun p hp => ?_, fun col hc hlt => ?_⟩
    · rw [ha p (fun h => hp (h ▸ htokV)) (fun h => hp (h ▸ hshV))]
      exact hI.1 p hp
    · by_cases hcm : col = m
      · subst col
        exact column L rank bx tx t m W c lib h8 hm hV hB hi hrl hrW hv hiff hbool hI.1 hG
      · have hne : k22φ L (Layout.isTokenInRankAddr rank t.val (L.rankBegin bx + col)) ≠
            k22φ L (Layout.isTokenInRankAddr rank t.val (L.rankBegin bx + m)) :=
          fun he => hcm (Nat.add_left_cancel (k22φ_tok_inj
            (L.rankBegin_add_lt_numRanks hc) (L.rankBegin_add_lt_numRanks hm) he).2)
        unfold Value
        rw [ha _ hne (k22φ_tok_ne_shRank L rank _ _ bx tx m)]
        exact hI.2 col hc (by omega)
  obtain ⟨σ', hg, hI⟩ := k22_iterScope_range'_post _ f0 _ I (L.rankCount bx) hk (L.rankCount bx) 0
    f0.memory g (by omega) ⟨fun _ _ => rfl, fun _ _ hlt => absurd hlt (by omega)⟩ hrun
  subst hg
  exact ⟨hI.1, fun col hc => hI.2 col hc (by omega)⟩

/-- DL:128–145, one token. The guard is derived from the generated top-k scan. -/
theorem oneToken (L : LayoutParams) (rank : Rank) (bx tx : Nat) (t : Fin L.numTokens)
    (c : Worker) {g0 t0 : Nat} (hag : c.agent = .thread c.cta g0 t0)
    (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (hk8 : c.consts.lookup `ranks_per_sm = some (.integer 8))
    (hst : c.storage `is_in_rank ≠ c.storage `expert_idx ∧ c.storage `is_in_rank ≠ c.storage `rank_idx)
    (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8) (ht : t ∈ L.stridedTokens tx) {F : Expr.Frame}
    (hF : K22BodyInvT L rank bx tx t.val (k22TokLoopW2 L rank bx tx c.storage) F)
    (hdt : ∀ rsh, F.names.lookup `tokens_per_rank_per_thread = some (.region rsh) →
      rsh.dtype = .int ∧ rsh.int64 = Bool.false)
    (hbool : ∀ r, F.names.lookup `is_token_in_rank = some (.region r) → r.dtype = .bool)
    {G : Expr.Frame}
    (hrun : (stmtsFx c (tokA ++ [dl140Stmt])
      (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run F = .ok G) :
    (∀ p, p ∉ k22TokLocalW c.storage → p ∉ k22TokW L rank bx t.val ∪ k22ShW L rank bx tx →
      G.memory.cell p = F.memory.cell p) ∧
    ∀ col, ∀ hc : col < L.rankCount bx, Value L rank bx t G.memory col hc := by
  set lib := Ops.threadLibraryAt c.mode c.support c.rounding k22Plan
  set W := k22TokLoopW2 L rank bx tx c.storage
  have hW : k22TokLocalW c.storage ⊆ W := fun p hp => .inl (.inl hp)
  have hV : k22TokW L rank bx t.val ∪ k22ShW L rank bx tx ⊆ W :=
    Set.union_subset (fun p hp => .inl (.inr ⟨t, ht, hp⟩)) fun p hp => .inr hp
  rw [stmtsFx_append_run] at hrun
  cases hA : (stmtsFx c tokA lib).run F with
  | error e => rw [hA] at hrun; simp [bind, Except.bind] at hrun
  | ok G1 =>
    rw [hA, bind_ok_eq] at hrun
    obtain ⟨G1', hA', hnames, hmem, rin, hrl, hrloc, hin⟩ :=
      genK22_tokA_inRankIff L rank bx tx t W c hag hctx hk8 hst h8 hW F hF
    rw [hA] at hA'
    cases hA'
    have hE : ∀ s ∈ tokA, Fx.Framed (K22BodyInvT L rank bx tx t.val W) W Set.univ
        (stmtFx c s lib) := fun s hs =>
      genK22_tokBody_framedEachT L rank bx tx t.val W c k22Plan hctx ha t.isLt htx h8
        (fun n hn _ hp hr => hW ⟨hp, n, hn, hr⟩) hV s (List.mem_append_left _ hs)
    obtain ⟨⟨⟨hB1, hi1, hj1⟩, -⟩, -⟩ := ((Fx.framed_stmts c _ tokA hE F hF).2.2 G1 hA).1
    obtain ⟨G2, h140, h140'⟩ := k22_seq_ok hrun
    simp only [stmtsFx, Fx.ok, Except.ok.injEq] at h140'
    subst h140'
    obtain ⟨hfr, hval⟩ := columns L rank bx tx t W c lib htx h8 hV hB1 hi1 hj1
      hrl (fun p hp hp' => k22TokLocalW_not_V (hrloc p hp) hp') hin
      (fun rsh h => hdt rsh (by rw [← hnames _ (by decide)]; exact h))
      (fun r h => hbool r (by rw [← hnames _ (by decide)]; exact h)) h140
    exact ⟨fun p hp1 hp2 => (hfr p hp2).trans (hmem p hp1), hval⟩

open private intBound from VeriTile.TileLang.Exec.Stmt in
/-- DL:127, all the thread's strided tokens and every active destination. -/
theorem allTokens (L : LayoutParams) (rank : Rank) (bx tx : Nat) (c : Worker)
    {g0 t0 : Nat} (hag : c.agent = .thread c.cta g0 t0)
    (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (hk8 : c.consts.lookup `ranks_per_sm = some (.integer 8))
    (hst : c.storage `is_in_rank ≠ c.storage `expert_idx ∧ c.storage `is_in_rank ≠ c.storage `rank_idx)
    (h256 : L.threads = 256) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8)
    {f : Expr.Frame} (hf : K22LoopInvT L rank bx tx (k22TokLoopW2 L rank bx tx c.storage) f)
    (hdt : ∀ rsh, f.names.lookup `tokens_per_rank_per_thread = some (.region rsh) →
      rsh.dtype = .int ∧ rsh.int64 = Bool.false)
    (hbool : ∀ r, f.names.lookup `is_token_in_rank = some (.region r) → r.dtype = .bool)
    {g : Expr.Frame}
    (hrun : (stmtFx c tokLoop (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f =
      .ok g) :
    ∀ t ∈ L.stridedTokens tx, ∀ k, ∀ hk : k < L.rankCount bx, Value L rank bx t g.memory k hk := by
  set lib := Ops.threadLibraryAt c.mode c.support c.rounding k22Plan
  set W := k22TokLoopW2 L rank bx tx c.storage
  obtain ⟨⟨h0, -, hi, -, hN, hT⟩, -⟩ := id hf
  have htxv : intBound f (.ident `tx) = .ok (tx : Int) := by
    simp [intBound, Expr.eval, h0.tx, bind, Except.bind, pure, Except.pure]
  have hNv : intBound f (.ident `num_tokens) = .ok (L.numTokens : Int) := by
    simp [intBound, Expr.eval, hN, bind, Except.bind, pure, Except.pure]
  have hTv : intBound f (.ident `threads) = .ok 256 := by
    simp [intBound, Expr.eval, hT, bind, Except.bind, pure, Except.pure]
  have hp : loopPlan f ⟨.serial, [tokenRange], tokA ++ [dl140Stmt]⟩ = _ :=
    genK22_tokenLoop_plan L h256 htx (intBound f) f.fixed hi htxv hNv hTv (tokA ++ [dl140Stmt])
  rw [tokLoop_eq, stmtFx_loop_run (l := ⟨.serial, [tokenRange], tokA ++ [dl140Stmt]⟩) c lib rfl f,
    hp, bind_ok_eq] at hrun
  let I : List (Fin L.numTokens) → DistState → Prop := fun pre σ =>
    (∀ p, p ∉ W → σ.cell p = f.memory.cell p) ∧
    ∀ t ∈ pre, ∀ k, ∀ hk : k < L.rankCount bx, Value L rank bx t σ k hk
  have hk : ∀ pre x rest σ G, pre ++ x :: rest = L.stridedTokens tx → I pre σ →
      (stmtsFx c (tokA ++ [dl140Stmt]) lib).run (expFrame f σ [(`i, .integer x.val)]) = .ok G →
      I (pre ++ [x]) G.memory := by
    intro pre x rest σ G he hI hG
    have hx : x ∈ L.stridedTokens tx := by rw [← he]; simp
    have hfσ : K22LoopInvT L rank bx tx W { f with memory := σ } := by
      obtain ⟨⟨h0, h1, h2, h3, h4, h5⟩, hx⟩ := hf
      exact ⟨⟨h0.stable (fun _ _ => rfl) rfl hI.1, h1, h2, h3, h4, h5⟩,
        hx.stable (fun _ _ => rfl) rfl hI.1⟩
    have hF : K22BodyInvT L rank bx tx x.val W (expFrame f σ [(`i, .integer x.val)]) := by
      obtain ⟨⟨h0', hj', hi', hR', -, -⟩, hx'⟩ := hfσ
      refine ⟨⟨⟨h0'.stable (fun n hn => ?_) rfl (fun _ _ => rfl), ?_, ?_⟩,
        regionsIn_ints (by simp) hR'⟩, hx'.stable (fun n hn => ?_) rfl (fun _ _ => rfl)⟩
      · simp only [k22BaseNames, List.mem_cons, List.not_mem_nil, or_false] at hn
        rcases hn with rfl | rfl | rfl | rfl | rfl <;> exact lookup_cons_ne (by decide)
      · show ((`i, _) :: f.names).lookup `i = _
        simp [List.lookup]
      · simpa [expFrame, List.contains_cons] using hj'
      · simp only [k22ExtraNames, List.mem_cons, List.not_mem_nil, or_false] at hn
        rcases hn with rfl | rfl | rfl | rfl | rfl <;> exact lookup_cons_ne (by decide)
    obtain ⟨hfr, hval⟩ := oneToken L rank bx tx x c hag hctx ha hk8 hst htx h8 hx hF
      (fun rsh h => hdt rsh ((lookup_cons_ne (by decide)).symm.trans h))
      (fun r h => hbool r ((lookup_cons_ne (by decide)).symm.trans h)) hG
    refine ⟨fun p hp => ?_, fun t ht col hc => ?_⟩
    · rw [hfr p (fun h => hp (.inl (.inl h)))
        (fun h => hp ((Set.union_subset (fun q hq => .inl (.inr ⟨x, hx, hq⟩)) fun q hq => .inr hq) h))]
      exact hI.1 p hp
    · by_cases heq : t = x
      · subst t
        exact hval col hc
      · have hpre : t ∈ pre := by simpa [heq] using ht
        have hnl : k22φ L (Layout.isTokenInRankAddr rank t.val (L.rankBegin bx + col)) ∉
            k22TokLocalW c.storage :=
          fun h => k22TokLocalW_not_V (tx := tx) h (.inl ⟨col, hc, rfl⟩)
        unfold Value
        rw [hfr _ hnl]
        · exact hI.2 t hpre col hc
        · rintro (⟨j, hj, hj'⟩ | ⟨j, _, hj'⟩)
          · exact heq (Fin.ext (k22φ_tok_inj (L.rankBegin_add_lt_numRanks hc)
              (L.rankBegin_add_lt_numRanks hj) hj').1)
          · exact k22φ_tok_ne_shRank L rank _ _ bx tx j hj'
  obtain ⟨σ', hg, hI⟩ := k22_iterScope_post _ f _ I (L.stridedTokens tx) hk (L.stridedTokens tx) []
    f.memory g rfl ⟨fun _ _ => rfl, fun _ ht => absurd ht List.not_mem_nil⟩ hrun
  subst hg
  exact hI.2

/-- DL:122–145, dense token flags after the generated rank segment. -/
theorem segment (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (bx tx : Nat) (c : Worker) {g0 t0 : Nat}
    (hag : c.agent = .thread c.cta g0 t0) (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (hk8 : c.consts.lookup `ranks_per_sm = some (.integer 8))
    (hst : c.storage `is_in_rank ≠ c.storage `expert_idx ∧ c.storage `is_in_rank ≠ c.storage `rank_idx)
    (hsb : ∀ n ∈ k22TokNames, c.storage `expert_begin ≠ c.storage n)
    (hse : ∀ n ∈ k22TokNames, c.storage `expert_end ≠ c.storage n)
    (hbe : c.storage `expert_begin ≠ c.storage `expert_end)
    (h256 : L.threads = 256) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8)
    {f : Expr.Frame} (hf : K22SegInv L rank bx tx (k22TokLoopW L rank bx tx c.storage) f)
    (hX : K22SegExtra L rank bx tx c.storage f)
    (hdt : ∀ rsh, f.names.lookup `tokens_per_rank_per_thread = some (.region rsh) →
      rsh.dtype = .int ∧ rsh.int64 = Bool.false)
    (hbool : ∀ r, f.names.lookup `is_token_in_rank = some (.region r) → r.dtype = .bool)
    {g : Expr.Frame}
    (hrun : (stmtsFx c (rankSeg cfg clearCfg)
      (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f = .ok g) :
    ∀ t ∈ L.stridedTokens tx, ∀ k, ∀ hk : k < L.rankCount bx, Value L rank bx t g.memory k hk := by
  rw [genK22C_rankSeg_eq cfg clearCfg h hr, stmtsFx_append_run] at hrun
  cases hH : (stmtsFx c rankHead (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f with
  | error e => rw [hH] at hrun; simp [bind, Except.bind] at hrun
  | ok g1 =>
    rw [hH, bind_ok_eq] at hrun
    obtain ⟨g', he, hn, -⟩ := genK22_rankHead_ok L rank bx tx c hctx
      (by rw [worker_tid_of_agent hag]; rfl) _ f hf hX
    rw [hH] at he
    cases he
    have hI := genK22_rankHead_post L rank bx tx c hctx (by rw [worker_tid_of_agent hag]; rfl) hsb hse
      hbe _ f hf hX g1 hH
    obtain ⟨g2, h2, h2'⟩ := k22_seq_ok hrun
    simp only [stmtsFx, Fx.ok, Except.ok.injEq] at h2'
    subst h2'
    exact allTokens L rank bx tx c hag hctx ha hk8 hst h256 htx h8 hI
      (fun r hl => hdt r (by rw [hn] at hl; exact hl))
      (fun r hl => hbool r (by rw [hn] at hl; exact hl)) h2

/-! ## Mandatory stores

The address is a member of the effect's writes even when the old flag
has the correct value. The branch is total in the sense that either arm
starts with an assignment to exactly that cell. -/

theorem storeWrites (L : LayoutParams) (rank : Rank) (bx tx t col : Nat) (W : Set Addr)
    (ht : t < L.numTokens) (hcol : col < L.rankCount bx) (b : Bool) :
    Fx.Must (K22ColInv L rank bx tx t col W)
      {k22φ L (Layout.isTokenInRankAddr rank t (L.rankBegin bx + col))}
      (stepFx (dl142Stmt b)) := by
  intro f hf _ _
  obtain ⟨⟨⟨r, hn, hbase, hax⟩, -, -, -, -⟩, hi, hj⟩ := hf
  show _ ⊆ Expr.stepWrites f (dl142Stmt b)
  rw [genK22_dl142_k22φ L f rank t (L.rankBegin bx + col) L.numTokens r hn hbase hax
    (eval_ident hi) (eval_ident hj) ht (L.rankBegin_add_lt_numRanks hcol) b]

theorem branchWrites (L : LayoutParams) (rank : Rank) (bx tx t col : Nat) (W : Set Addr)
    (c : Worker) (lib : Ops.Library) (ht : t < L.numTokens) (hcol : col < L.rankCount bx) :
    Fx.Must (K22ColInv L rank bx tx t col W)
      {k22φ L (Layout.isTokenInRankAddr rank t (L.rankBegin bx + col))}
      (stmtFx c (.branch guard141 [dl142Stmt Bool.true, dl143Stmt] [dl142Stmt Bool.false]) lib) := by
  simp only [stmtFx]
  refine Fx.must_cond fun f x hf hx => ?_
  cases x with
  | boolean b =>
    cases b <;> simp only [Bool.false_eq_true, ↓reduceIte, stmtsFx]
    · exact Fx.must_seq_left (storeWrites L rank bx tx t col W ht hcol Bool.false)
    · exact Fx.must_seq_left (storeWrites L rank bx tx t col W ht hcol Bool.true)
  | _ => intro _ _ _ hrun; cases hrun

theorem columnsWrite (L : LayoutParams) (rank : Rank) (bx tx t : Nat) (W : Set Addr)
    (c : Worker) (lib : Ops.Library) (ht : t < L.numTokens) (htx : tx < 256)
    (h8 : L.ranksPerSM ≤ 8) (hV : k22TokW L rank bx t ∪ k22ShW L rank bx tx ⊆ W) :
    Fx.Must (fun f => K22Base L rank bx tx W f ∧ f.names.lookup `i = some (.integer t) ∧
        f.fixed.contains `j = Bool.false)
      (k22TokW L rank bx t) (stmtFx c dl140Stmt lib) := by
  refine Fx.must_loop (Q := fun b f => ∃ col, (col < L.rankCount bx ∧
      b = [(`j, Expr.Scalar.integer ((L.rankBegin bx + col : Nat) : Int))]) ∧
        K22ColInv L rank bx tx t col W f)
    (W := k22TokW L rank bx t ∪ k22ShW L rank bx tx)
    (N := fun b => {p | ∃ col, b = [(`j, Expr.Scalar.integer ((L.rankBegin bx + col : Nat) : Int))] ∧
      p = k22φ L (Layout.isTokenInRankAddr rank t (L.rankBegin bx + col))})
    c lib dl140_loopForm (fun f σ hf hm => ?_) (fun f plan hf hp b hb f' hf' => ?_) (fun b => ?_)
    (fun b => ?_) (fun f plan hf hp => ?_)
  · obtain ⟨hb, hi, hj⟩ := hf
    exact ⟨hb.stable (fun _ _ => rfl) rfl (fun p hp => hm p fun h => hp (hV h)), hi, hj⟩
  · obtain ⟨⟨_, _, _, ⟨r4, h4, -, h4e⟩, ⟨r5, h5, -, h5e⟩⟩, -, hjf⟩ := hf
    rw [genK22_dl140_plan hjf h4e h5e] at hp
    cases hp
    obtain ⟨k, hk, rfl⟩ := List.mem_map.1 hb
    rw [List.mem_range] at hk
    obtain ⟨hb', hi', -⟩ := hf'
    refine ⟨k, ⟨hk, rfl⟩, hb'.stable (fun n hn => ?_) rfl (fun _ _ => rfl), ?_, ?_⟩
    · simp only [k22BaseNames, List.mem_cons, List.not_mem_nil, or_false] at hn
      rcases hn with rfl | rfl | rfl | rfl | rfl <;> exact lookup_cons_ne (by decide)
    · exact (lookup_cons_ne (by decide)).trans hi'
    · simp
  · simp only [stmtsFx]
    refine Fx.framed_seq (Fx.framed_exists fun col hc => ?_) (Fx.framed_ok _ _ _)
    exact genK22_dl141_framed L rank bx tx t col W c lib ht htx h8 hc.1 hV
  · rintro f ⟨col, ⟨hc, rfl⟩, hf⟩ g hg p ⟨col', hb', rfl⟩
    have : col' = col := by simp at hb'; omega
    subst this
    simp only [stmtsFx] at hg ⊢
    exact Fx.must_seq_left (branchWrites L rank bx tx t col' W c lib ht hc) f hf g hg rfl
  · obtain ⟨⟨_, _, _, ⟨r4, _, _, h4e⟩, ⟨r5, _, _, h5e⟩⟩, _, hj⟩ := hf
    rw [genK22_dl140_plan hj h4e h5e] at hp
    cases hp
    rintro p ⟨col, hc, rfl⟩
    exact ⟨_, List.mem_map.2 ⟨col, List.mem_range.2 hc, rfl⟩, col, rfl, rfl⟩

theorem tokenWrites (L : LayoutParams) (rank : Rank) (bx tx : Nat) (t : Fin L.numTokens)
    (W : Set Addr) (c : Worker) (plan : Ops.FillPlan) (hctx : c.allocs = k22Allocs)
    (ha : AllocsScoped c) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8)
    (hWL : k22LocalW c.storage ⊆ W) (hV : k22TokW L rank bx t.val ∪ k22ShW L rank bx tx ⊆ W) :
    Fx.Must (K22BodyInv L rank bx tx t.val W)
      (k22TokW L rank bx t.val)
      (stmtsFx c (tokA ++ [dl140Stmt]) (Ops.threadLibraryAt c.mode c.support c.rounding plan)) := by
  have hE : ∀ s ∈ tokA, Fx.Framed (K22BodyInv L rank bx tx t.val W) W Set.univ
      (stmtFx c s (Ops.threadLibraryAt c.mode c.support c.rounding plan)) := fun s hs =>
    genK22_tokBody_framedEach L rank bx tx t.val W c plan hctx ha t.isLt htx h8 hWL hV s
      (List.mem_append_left _ hs)
  exact Fx.must_stmts_last c _ tokA dl140Stmt hE
    (Fx.must_pre (fun _ hf => hf.1) (columnsWrite L rank bx tx t.val W c _ t.isLt htx h8 hV))

open private intBound from VeriTile.TileLang.Exec.Stmt in
theorem loopWrites (L : LayoutParams) (rank : Rank) (bx tx : Nat) (c : Worker)
    (plan : Ops.FillPlan) (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (h256 : L.threads = 256) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8) :
    Fx.Must (K22LoopInv L rank bx tx (k22TokLoopW L rank bx tx c.storage))
      {p | ∃ t ∈ L.stridedTokens tx, ∃ col, col < L.rankCount bx ∧
        p = k22φ L (Layout.isTokenInRankAddr rank t.val (L.rankBegin bx + col))}
      (stmtFx c tokLoop (Ops.threadLibraryAt c.mode c.support c.rounding plan)) := by
  rw [tokLoop_eq]
  refine Fx.must_loop (Q := fun b f => ∃ t : Fin L.numTokens,
      (t ∈ L.stridedTokens tx ∧ b = [(`i, Expr.Scalar.integer (t.val : Int))]) ∧
        K22BodyInv L rank bx tx t.val (k22TokLoopW L rank bx tx c.storage) f)
    (W := k22TokLoopW L rank bx tx c.storage)
    (N := fun b => {p | ∃ t : Fin L.numTokens, b = [(`i, Expr.Scalar.integer (t.val : Int))] ∧
      t ∈ L.stridedTokens tx ∧ ∃ col, col < L.rankCount bx ∧
        p = k22φ L (Layout.isTokenInRankAddr rank t.val (L.rankBegin bx + col))})
    (l := ⟨.serial, [tokenRange], tokA ++ [dl140Stmt]⟩)
    c _ rfl (fun f σ hf hm => ?_) (fun f pl hf hp b hb f' hf' => ?_) (fun b => ?_) (fun b => ?_)
    (fun f pl hf hp => ?_)
  · obtain ⟨h0, h1, h2, h3, h4, h5⟩ := hf
    exact ⟨h0.stable (fun _ _ => rfl) rfl hm, h1, h2, h3, h4, h5⟩
  · obtain ⟨h0, -, hi, -, hN, hT⟩ := hf
    have htxv : intBound f (.ident `tx) = .ok (tx : Int) := by
      simp [intBound, Expr.eval, h0.tx, bind, Except.bind, pure, Except.pure]
    have hNv : intBound f (.ident `num_tokens) = .ok (L.numTokens : Int) := by
      simp [intBound, Expr.eval, hN, bind, Except.bind, pure, Except.pure]
    have hTv : intBound f (.ident `threads) = .ok 256 := by
      simp [intBound, Expr.eval, hT, bind, Except.bind, pure, Except.pure]
    unfold loopPlan at hp
    rw [genK22_tokenLoop_plan L h256 htx (intBound f) f.fixed hi htxv hNv hTv] at hp
    cases hp
    obtain ⟨t, htm, rfl⟩ := List.mem_map.1 hb
    obtain ⟨h0', hj', hi', hR', -, -⟩ := hf'
    refine ⟨t, ⟨htm, rfl⟩, ⟨h0'.stable (fun n hn => ?_) rfl (fun _ _ => rfl), ?_, ?_⟩,
      regionsIn_ints (by simp) hR'⟩
    · simp only [k22BaseNames, List.mem_cons, List.not_mem_nil, or_false] at hn
      rcases hn with rfl | rfl | rfl | rfl | rfl <;> exact lookup_cons_ne (by decide)
    · simp
    · simpa [List.contains_cons] using hj'
  · refine Fx.framed_exists fun t ht => ?_
    exact genK22_tokBody_framed L rank bx tx t.val _ c plan hctx ha t.isLt htx h8
      (fun p hp => .inl (.inl hp))
      (Set.union_subset (fun p hp => .inl (.inr ⟨t, ht.1, hp⟩)) fun p hp => .inr hp)
  · rintro f ⟨t, ⟨ht, rfl⟩, hf⟩ g hg p ⟨t', hb', -, hp⟩
    have : t' = t := by
      simp only [List.cons.injEq, Prod.mk.injEq, Expr.Scalar.integer.injEq, Nat.cast_inj,
        true_and, and_true] at hb'
      exact Fin.ext hb'.symm
    subst this
    exact tokenWrites L rank bx tx t' _ c plan hctx ha htx h8
      (fun p hp => .inl (.inl hp))
      (Set.union_subset (fun p hp => .inl (.inr ⟨t', ht, hp⟩)) fun p hp => .inr hp)
      f hf g hg hp
  · obtain ⟨h0, -, hi, -, hN, hT⟩ := hf
    have htxv : intBound f (.ident `tx) = .ok (tx : Int) := by
      simp [intBound, Expr.eval, h0.tx, bind, Except.bind, pure, Except.pure]
    have hNv : intBound f (.ident `num_tokens) = .ok (L.numTokens : Int) := by
      simp [intBound, Expr.eval, hN, bind, Except.bind, pure, Except.pure]
    have hTv : intBound f (.ident `threads) = .ok 256 := by
      simp [intBound, Expr.eval, hT, bind, Except.bind, pure, Except.pure]
    unfold loopPlan at hp
    rw [genK22_tokenLoop_plan L h256 htx (intBound f) f.fixed hi htxv hNv hTv] at hp
    cases hp
    rintro p ⟨t, ht, hp⟩
    exact ⟨_, List.mem_map.2 ⟨t, ht, rfl⟩, t, rfl, ht, hp⟩

theorem segmentWrites (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (bx tx : Nat) (c : Worker)
    (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (h256 : L.threads = 256) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8) :
    Fx.Must (K22SegInv L rank bx tx (k22TokLoopW L rank bx tx c.storage))
      {p | ∃ t ∈ L.stridedTokens tx, ∃ col, col < L.rankCount bx ∧
        p = k22φ L (Layout.isTokenInRankAddr rank t.val (L.rankBegin bx + col))}
      (stmtsFx c (rankSeg cfg clearCfg) (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)) := by
  rw [genK22C_rankSeg_eq cfg clearCfg h hr]
  exact Fx.must_stmts_last c _ rankHead tokLoop
    (fun s hs => genK22C_rankSeg_framedEach L rank bx tx c hctx ha h256 htx h8 s
      (List.mem_append_left _ hs))
    (Fx.must_pre (fun _ hf => hf.1) (loopWrites L rank bx tx c _ hctx ha h256 htx h8))

end TokenFlags

/-- From the ready rank-segment cursor and its two frame invariants, the
generated step writes all assigned flags and leaves their specification values
in global memory. The premises concern the pre-step cursor, not the old flags.
This is a local step result, without a whole-run preservation claim. -/
theorem k22P_token_step_value {L : LayoutParams} (h : K22PShape L)
    (rank bx tx : Nat) (hb : bx < L.numSMs) (ht : tx < 256) (env : Dist.Launch Unit)
    {a : ScaleArgs} (ha : a = k22PArgs L L.numRanks rank bx tx)
    {s u : Config (Except String Cursor)} {p : Cursor}
    (hpc : s.pc a.threadAgent = some (.ready (.ok p)))
    (htodo : p.todo = k22RankRest k22WCfg k22WClear) (hsig : p.signals = []) (hpend : p.pending = none)
    (hf : K22SegInv L rank bx tx (k22TokLoopW L rank bx tx a.worker.storage) (p.frame s.mem))
    (hX : K22SegExtra L rank bx tx a.worker.storage (p.frame s.mem))
    (hdt : ∀ rsh, (p.frame s.mem).names.lookup `tokens_per_rank_per_thread = some (.region rsh) →
      rsh.dtype = .int ∧ rsh.int64 = Bool.false)
    (hbool : ∀ r, (p.frame s.mem).names.lookup `is_token_in_rank = some (.region r) → r.dtype = .bool)
    (hst : step (k22PLaunch L rank env) s (.agent a.threadAgent) u) :
    ∀ t ∈ L.stridedTokens tx, ∀ k, ∀ hk : k < L.rankCount bx,
      let d : Fin L.numRanks := ⟨L.rankBegin bx + k, L.rankBegin_add_lt_numRanks hk⟩
      let addr : Addr := ⟨.global rank, "is_token_in_rank", t.val * L.numRanks + d.val⟩
      addr ∈ (((k22PLaunch L rank env).program a.threadAgent).segment (.ok p)).writes s.mem ∧
      u.mem.cell addr = .of .bool (L.specIsTokenInRank t d) := by
  have hth : k22PFull L rank a.threadAgent = some a := by
    subst a
    exact k22PThreads_self rfl hb ht
  have hag : a.worker.agent = .thread a.worker.cta (tx / 32) tx := by
    rw [ScaleArgs.worker_agent, ha, k22PArgs_agent]
    rfl
  have hctx : a.worker.allocs = k22Allocs := by subst a; rfl
  have hk8 : a.worker.consts.lookup `ranks_per_sm = some (.integer 8) := by subst a; rfl
  obtain ⟨hsb, hse, hbe⟩ := k22Worker_storage_head a
  obtain ⟨g, hrun, hu⟩ := genK22C_rankSeg_segMemW (k22WEnv env) (k22PMem L L.numRanks rank)
    (k22PFull L rank) (vals := k22PVals L) k22WCfg k22WClear ⟨rfl⟩ rfl hth hpc htodo hsig hpend hst
  have hw := TokenFlags.segmentWrites k22WCfg k22WClear ⟨rfl⟩ rfl L rank bx tx a.worker
    hctx (k22Worker_allocsScoped a) h.h256 ht h.h8.le _ hf g hrun
  have hv := TokenFlags.segment k22WCfg k22WClear ⟨rfl⟩ rfl L rank bx tx a.worker
    hag hctx (k22Worker_allocsScoped a) hk8 (k22Worker_storage_inRank a) hsb hse
    hbe h.h256 ht h.h8.le hf hX hdt hbool hrun
  intro t htm k hk
  have hmem := hv t htm k hk
  have hwr := @hw _ ⟨t, htm, k, hk, rfl⟩
  unfold TokenFlags.Value at hmem
  rw [k22φ_tok] at hwr hmem
  obtain ⟨_, hnf⟩ := genK22C_rankRest_code k22WCfg k22WClear ⟨rfl⟩ rfl htodo hsig
  dsimp only
  rw [hu, k22PLaunch, (genLaunchC_program_nested hth (.inr hnf)).1,
    (genK22C_rankSeg_segFp k22WCfg k22WClear ⟨rfl⟩ rfl a.worker _ _ htodo hsig hpend s.mem).2]
  exact ⟨hwr, hmem⟩

/-- On a matched prefix from the generated initial state, the count-two
cursor pins down the view shapes and dtypes. Given the input cells at this
point, no frame invariant, rank-local accumulator or flag value is assumed. -/
theorem k22P_token_reach_value {L : LayoutParams} (h : K22PShape L) {rank : Rank}
    (hr : rank < L.numRanks) (env : Dist.Launch Unit) (initH : DistState)
    {s y : Config (Except String Cursor)} {u0 u : Config K22PC} {bx tx : Nat} {p : Cursor}
    (hreach : K22Reach (k22WEnv env) (k22PMem L L.numRanks rank) (k22PFull L rank) (k22PVals L)
      k22WCfg k22WClear L rank initH (k22PInitial L rank env) u0 s u)
    (htk : K22TopkCells L rank s.mem) (hsm : L.smBegin ≤ bx)
    (hgc : s.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = some (.ready (.ok p)))
    (hhc : u.pc (.thread (Layout.layoutCta rank bx) 0 tx) = some (.ready (k22StartPC L bx tx)))
    (hseen : seenOf s.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = 2)
    (hst : step (k22PLaunch L rank env) s (.agent (.thread (Layout.layoutCta rank bx) (tx / 32) tx)) y) :
    ∀ t ∈ L.stridedTokens tx, ∀ d : Fin L.numRanks,
      L.rankBegin bx ≤ d.val → d.val < L.rankEnd bx →
      let addr : Addr := ⟨.global rank, "is_token_in_rank", t.val * L.numRanks + d.val⟩
      addr ∈ (((k22PLaunch L rank env).program
        (.thread (Layout.layoutCta rank bx) (tx / 32) tx)).segment (.ok p)).writes s.mem ∧
      y.mem.cell addr = .of .bool (L.specIsTokenInRank t d) := by
  let σ := k22PMem L L.numRanks rank
  let a := k22PArgs L L.numRanks rank bx tx
  have hw : L.numRanks < int32Limit := by have := h.hnr; unfold int32Limit; omega
  have hR := simReach_rel hreach
  obtain ⟨hb, htx⟩ := k22Hand_range hR.handRun.choose_spec (by rw [hhc]; rfl)
  have ht : tx < 256 := h.h256 ▸ htx
  have hth : k22PFull L rank a.threadAgent = some a := k22PThreads_self rfl hb ht
  have hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx :=
    k22PArgs_agent _ _ _ _ _
  obtain ⟨-, hstartR⟩ := k22P_startTables hr hw h.hg h.hT h.h4 h.hsm8 h.h8 h.hn
    (by have := h.hnr; omega) (fun _ => Bool.true) (k22WEnv env) (σ := σ) rfl σ k22WCfg k22WClear
  obtain ⟨f0, hp0, hL⟩ := hstartR hsm hth hagt
  have hV := k22P_hviews h.hT hth hL
  have hS2 := genK22C_rankSegStartT2 k22WCfg k22WClear ⟨rfl⟩ L rank a bx tx f0 hth hagt ht hsm
    h.h4 h.h8 h.hTK (h.hREb bx hsm hb) hL hV
  obtain ⟨x0, x0h, w0, w0h, g1, g2, g3, hx0, hpc0, st0, hw0s, h1, hg1, h2, hg2, h3, hn, hk0, hns,
    hfx, hfl, -, hsig, hpend, -⟩ :=
    genK22C_rankSeg2_frame (k22WEnv env) σ (k22PFull L rank) k22WCfg k22WClear ⟨rfl⟩ rfl rfl
      L rank initH hreach hsm ht hth hagt hp0 hL rfl hgc hseen
  have hagw : a.worker.agent = .thread (Layout.layoutCta rank bx) (tx / 32) tx := by
    rw [ScaleArgs.worker_agent, hagt]
  have hmem0 := genK22C_clearBarrier_segMem (k22WEnv env) σ (k22PFull L rank) k22WCfg k22WClear
    ⟨rfl⟩ rfl rfl hth hpc0 rfl rfl rfl rfl hagw (k22LowBody_noLoopHide _ _ tx) h1 hg1 h2 hg2 h3 hn hk0 st0
  have hpcs0 : x0.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) =
      (k22PInitial L rank env).pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) := by
    rw [← hagt, hpc0, hp0]
  rw [hagt] at st0
  have hloc := genK22C_rankSegMemLocR (k22WEnv env) σ (k22PFull L rank) k22WCfg k22WClear
    L rank initH hx0 hsm hth hagt hpcs0 st0 hw0s hseen hgc
  obtain ⟨_, _, _, _, hframe, -⟩ := hL
  have htkx : K22TopkInput L rank ((Cursor.start f0 (k22LowBody k22WCfg k22WClear tx) []).frame s.mem) :=
    K22TopkInput.of_parts (k22P_topkNames (f := f0) (cfg := k22WCfg) h.hT hth hframe) htk
  obtain ⟨hf, hX, _, hdt, hsd, -⟩ := hS2 x0.mem g1 g2 g3 h1 h2 h3 p s.mem hns hfx hfl
    (fun q hq => (hloc q hq).trans (by rw [hmem0])) htkx
  have htodo := ((k22Seen_of_rel hR (bx := bx) (tx := tx) (by rw [hgc]; rfl)).1 p hgc hhc).2
    hseen (by simp [k22J, Nat.not_lt.mpr hsm])
  have hout := k22P_token_step_value h rank bx tx hb ht env (a := a) rfl (s := s) (u := y)
    (by rw [hagt]; exact hgc) htodo hsig hpend hf hX hsd hdt (by rw [hagt]; exact hst)
  rw [hagt] at hout
  intro t htm d hd he
  have hk : d.val - L.rankBegin bx < L.rankCount bx := by unfold LayoutParams.rankCount; omega
  have hd' : (⟨L.rankBegin bx + (d.val - L.rankBegin bx), L.rankBegin_add_lt_numRanks hk⟩ :
      Fin L.numRanks) = d := Fin.ext (Nat.add_sub_of_le hd)
  simpa only [hd', Nat.add_sub_of_le hd] using hout t htm _ hk

#axiomsClean k22P_token_step_value
#axiomsClean k22P_token_reach_value

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
