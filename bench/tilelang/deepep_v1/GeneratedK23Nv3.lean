import bench.tilelang.deepep_v1.GeneratedK23Nv2

/-! # #2597 K23, round 92 C: the `.ok` start at `N = 2`, and the `DD:61` phases of CTA 0

UNSIGNED, CANDIDATE, NO CLAIM. It states no ledger result, changes no signed statement and no
frozen definition, and changes no earlier statement: every declaration here is new.

- **The launch state.** `k23Mem2` is `sigNat (itrBool oneMem)` with two ranks.
  `toExecFrame` refuses a launch state whose rank count is not `N`, so the one-rank memories
  built on `DistState.single` cannot be used as the launch state at `N = 2`.
- **`check_indep_of_ok` does not apply** (`genBodyP_not_threadIndep`): the body fails
  `threadIndepL` because of the `DD:112` `T.shuffle_elect` branch. The check is proved directly
  instead, by the two values of the elect condition. That proof is a copy of round 89 A's
  (`GeneratedK23Frame.lean`, `k23_check_okC`), with a `C` suffix on every name and restricted to
  `N = 2`. Round 89 A's module cannot be imported here: it declares `k23_step_trace`, as
  `GeneratedK23Nv.lean` does.
- **The start** (`genK23_N2_start_okC`, `genK23_N2_hs`): at the launch state `k23Mem2`, the start
  of every thread of every CTA is `.ok`.
- **Phase A** (`genK23_N2_phaseA`): from any initial memory, a run takes every thread in a list
  of distinct CTA 0 threads through its start segment and its `DD:61` arrival. The trace is then
  exactly those arrivals, and every other thread is still at its start.
- **Phase B** (`genK23_N2_phaseB`): after all 256 arrivals, the run takes every CTA 0 thread
  through its `DD:61` return. The rendezvous counter has reached `256` from the arrivals in
  the trace, and the returns do not change it.
-/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap

/-! ## The launch state with two ranks -/

/-- Round 92 C. **The two-rank launch state**: `sigNat (itrBool oneMem)` with `numRanks = 2`. -/
def k23Mem2 : DistState := {sigNat (itrBool oneMem) with numRanks := 2}

theorem k23Mem2_ranks : k23Mem2.numRanks = 2 := rfl

theorem k23Mem2_cell : k23Mem2.cell = (sigNat (itrBool oneMem)).cell := rfl

/-- CANDIDATE (round 92 C). **`check_indep_of_ok` does not apply to the K23 body**: its premise
`threadIndepL` fails, because the `DD:112` branch condition is a `T.shuffle_elect` call. -/
theorem genBodyP_not_threadIndep : WarpShuffle.threadIndepL (genBodyP 2 2 1 1 1) = Bool.false := by
  decide +kernel

/-! ## The check, by the two values of the elect condition (copy of round 89 A, `N = 2`) -/

mutual

def K23IndSC (ℓ₁ ℓ₂ : Nat) (th₁ th₂ : List Nat) (t₁ t₂ : Nat) : Statement → Prop
  | .assign p v => WarpShuffle.threadIndepS (.assign p v) = Bool.true
  | .branch c y n => WarpShuffle.decided ℓ₁ th₁ t₁ c = WarpShuffle.decided ℓ₂ th₂ t₂ c ∧
      K23IndLC ℓ₁ ℓ₂ th₁ th₂ t₁ t₂ y ∧ K23IndLC ℓ₁ ℓ₂ th₁ th₂ t₁ t₂ n
  | .loop _ _ _ body | .whileLoop _ body | .kernel _ _ body | .role _ body => K23IndLC ℓ₁ ℓ₂ th₁ th₂ t₁ t₂ body
  | _ => True

def K23IndLC (ℓ₁ ℓ₂ : Nat) (th₁ th₂ : List Nat) (t₁ t₂ : Nat) : List Statement → Prop
  | [] => True
  | s :: ss => K23IndSC ℓ₁ ℓ₂ th₁ th₂ t₁ t₂ s ∧ K23IndLC ℓ₁ ℓ₂ th₁ th₂ t₁ t₂ ss
end

open private m_bind_indep walkAssignVar_indep walkAssignIdx_indep walkSFuel_loop_indep walkSFuel_while_indep
  from VeriTile.TileLang.Scale.WarpShuffle in
theorem k23_walkFuel_indepC {ℓ₁ ℓ₂ t₁ t₂ : Nat} {th₁ th₂ : List Nat} :
    ∀ (fuel : Nat),
      (∀ (s : Statement) (cx : WarpShuffle.Ctx) (st : WarpShuffle.St) (r : Unit × WarpShuffle.St),
        K23IndSC ℓ₁ ℓ₂ th₁ th₂ t₁ t₂ s →
        WarpShuffle.walkSFuel fuel ℓ₁ th₁ t₁ cx s st = .ok r →
        WarpShuffle.walkSFuel fuel ℓ₂ th₂ t₂ cx s st = .ok r) ∧
      (∀ (ss : List Statement) (cx : WarpShuffle.Ctx) (st : WarpShuffle.St) (r : Unit × WarpShuffle.St),
        K23IndLC ℓ₁ ℓ₂ th₁ th₂ t₁ t₂ ss →
        WarpShuffle.walkLFuel fuel ℓ₁ th₁ t₁ cx ss st = .ok r →
        WarpShuffle.walkLFuel fuel ℓ₂ th₂ t₂ cx ss st = .ok r)
  | 0 => ⟨fun _ _ _ _ _ h => h, fun _ _ _ _ _ h => h⟩
  | fuel + 1 =>
    let ih := k23_walkFuel_indepC fuel
    ⟨fun s cx st r hi h => by
      cases s with
      | assign p v =>
        simp only [K23IndSC] at hi
        cases p with
        | «variable» _ => exact walkAssignVar_indep hi h
        | index _ _ => exact walkAssignIdx_indep hi h
        | unpack _ => exact h
      | branch c y no =>
        simp only [K23IndSC] at hi
        obtain ⟨hd, hiy, hin⟩ := hi
        dsimp only [WarpShuffle.walkSFuel] at h ⊢
        refine m_bind_indep (fun _ h0 => h0) (fun _ _ h1 => ?_) h
        refine m_bind_indep (fun _ h0 => h0) (fun _ _ h2 => ?_) h1
        refine m_bind_indep (fun _ h0 => h0) (fun _ _ h3 => ?_) h2
        refine m_bind_indep (fun r3 hy0 => ih.2 y _ _ r3 hiy hy0) (fun _ _ h4 => ?_) h3
        refine m_bind_indep (fun _ h0 => h0) (fun _ _ h5 => ?_) h4
        refine m_bind_indep (fun _ h0 => h0) (fun _ _ h6 => ?_) h5
        refine m_bind_indep (fun r6 hn0 => ih.2 no _ _ r6 hin hn0) (fun _ _ h7 => ?_) h6
        refine m_bind_indep (fun _ h0 => h0) (fun _ _ h8 => ?_) h7
        rw [hd] at h8
        exact h8
      | loop _ _ _ body =>
        simp only [K23IndSC] at hi
        exact walkSFuel_loop_indep (fun cx' s' r' h0 => ih.2 body cx' s' r' hi h0) h
      | whileLoop _ body =>
        simp only [K23IndSC] at hi
        exact walkSFuel_while_indep (fun cx' s' r' h0 => ih.2 body cx' s' r' hi h0) h
      | kernel _ _ body =>
        simp only [K23IndSC] at hi
        dsimp only [WarpShuffle.walkSFuel] at h ⊢
        exact m_bind_indep (fun _ h0 => h0) (fun _ _ h1 => ih.2 body cx _ r hi h1) h
      | role _ body =>
        simp only [K23IndSC] at hi
        exact ih.2 body cx st r hi h
      | annotate _ _ _ => exact h
      | update _ _ _ => exact h
      | invoke _ _ => exact h
      | ret _ => exact h
      | assertStatic _ _ => exact h
      | continueLoop => exact h
      | breakLoop => exact h,
     fun ss cx st r hi h => by
      cases ss with
      | nil => exact h
      | cons s ss' =>
        simp only [K23IndLC] at hi
        dsimp only [WarpShuffle.walkLFuel] at h ⊢
        exact m_bind_indep (fun r1 hs => ih.1 s cx st r1 hi.1 hs)
          (fun _ s1 hss => ih.2 ss' cx s1 r hi.2 hss) h⟩

theorem k23_check_indepC {ℓ₁ ℓ₂ t₁ t₂ : Nat} {threads : List Nat} {body : List Statement}
    {r : Nat × List Value} (hi : K23IndLC ℓ₁ ℓ₂ threads threads t₁ t₂ body)
    (hok : WarpShuffle.check ℓ₁ threads t₁ body = .ok r) :
    WarpShuffle.check ℓ₂ threads t₂ body = .ok r := by
  simp only [WarpShuffle.check, WarpShuffle.walkL, StateT.run, bind, Except.bind] at hok ⊢
  cases hw : WarpShuffle.walkLFuel (WarpShuffle.listDepth body) ℓ₁ threads t₁ (some []) body {} with
  | error e => simp [hw] at hok
  | ok p =>
    rw [hw] at hok
    rw [(k23_walkFuel_indepC (WarpShuffle.listDepth body)).2 body (some []) {} p hi hw]
    exact hok

theorem k23_decided_electC (t : Nat) :
    WarpShuffle.decided 0 [128, 1, 1] t elect32 = some (WarpOps.elected 32 0 t) := by
  simp [WarpShuffle.decided, elect32, WarpOps.lowerV, WarpOps.electExtent?, WarpShuffle.mentions, bind, Except.bind, pure, Except.pure]

theorem k23_body_indepC {t₁ t₂ : Nat} (he : WarpOps.elected 32 0 t₁ = WarpOps.elected 32 0 t₂) :
    K23IndLC 0 0 [128, 1, 1] [128, 1, 1] t₁ t₂ (genBodyP 2 2 1 1 1) := by
  simp only [genBodyP, facts, factoryFacts, k23CodeP, tid, lanes, bxRestP, chanLoopP, bx0, sync, dd110P,
    if65, p1Prime, SyncCut.declareThreads, MemCut.declareRanks, MemCut.declareDeepEP, BlocksCut.declare,
    List.cons_append, List.nil_append, K23IndLC, K23IndSC]
  repeat' constructor
  all_goals first | rfl | decide | exact (k23_decided_electC t₁).trans ((congrArg some he).trans (k23_decided_electC t₂).symm)

def k23ChkBC (t : Nat) : Bool :=
  match WarpShuffle.check 0 [128, 1, 1] t (genBodyP 2 2 1 1 1) with
  | .ok (_, []) => Bool.true
  | _ => Bool.false

theorem k23ChkBC_0 : k23ChkBC 0 = Bool.true := by decide +kernel
theorem k23ChkBC_1 : k23ChkBC 1 = Bool.true := by decide +kernel

theorem k23_check_ok_ofC (t : Nat) (h : k23ChkBC t = Bool.true) :
    ∃ n, WarpShuffle.check 0 [128, 1, 1] t (genBodyP 2 2 1 1 1) = .ok (n, []) := by
  unfold k23ChkBC at h
  split at h
  · rename_i n heq; exact ⟨_, heq⟩
  · cases h

/-- CANDIDATE (round 92 C, copy of round 89 A). The warp-exchange check passes at every thread `t`, by the two classes
of `elected 32 0 t`. -/
theorem k23_check_okC (t : Nat) : ∃ n, WarpShuffle.check 0 [128, 1, 1] t (genBodyP 2 2 1 1 1) = .ok (n, []) := by
  by_cases h0 : WarpOps.elected 32 0 t = WarpOps.elected 32 0 0
  · obtain ⟨n, hn⟩ := k23_check_ok_ofC 0 k23ChkBC_0
    exact ⟨n, k23_check_indepC (k23_body_indepC h0.symm) hn⟩
  · have h1 : WarpOps.elected 32 0 1 = WarpOps.elected 32 0 t := by
      revert h0; unfold WarpOps.elected; cases (t / 32 % (32 / 32) == 0) <;> cases (t % 32 == 0) <;> simp
    obtain ⟨n, hn⟩ := k23_check_ok_ofC 1 k23ChkBC_1
    exact ⟨n, k23_check_indepC (k23_body_indepC h1) hn⟩
theorem genK23_args_validC {N E C T r bx tx : Nat} (h128 : 128 * N < 2^31) (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) : (genArgs N E C T r bx tx).valid = Bool.true := by
  have h1 : N < int32Limit := by unfold int32Limit; omega
  have h2 : N + 1 < int32Limit := by unfold int32Limit; omega
  simp only [ScaleArgs.valid, genArgs, Bool.and_eq_true, decide_eq_true_eq]
  refine ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hr, h1⟩, by simp⟩, by simp⟩, rfl⟩, rfl⟩, ?_⟩, ?_⟩, rfl⟩, rfl⟩, by decide⟩, by decide⟩, ?_⟩, ?_⟩, rfl⟩, by decide⟩, by decide⟩
  · simp [h2]
  · simp [Expr.inBounds, hbx]
  · simp [Expr.inBounds, htx]
  · simp only [tensors, List.map_cons, List.map_nil, List.cons_append, List.nil_append]; decide

theorem genK23_args_frameC {N E C T r bx tx : Nat} {σ₀ : DistState} (h128 : 128 * N < 2^31) (hr : r < N)
    (hbx : bx < N + 1) (htx : tx < 128) (hσ : σ₀.numRanks = N) :
    (genArgs N E C T r bx tx).toExecFrame σ₀ none =
      .ok ⟨σ₀, [(`bx, .integer (Int.ofNat bx))] ++ tensors N E C T r, (tensors N E C T r).map Prod.fst ++ [`bx], none⟩ := by
  unfold ScaleArgs.toExecFrame
  rw [genK23_args_validC h128 hr hbx htx]
  simp [genArgs, hσ]


open private lowerBody lowerStmt lowerPlace from VeriTile.TileLang.Scale.ThreadLaunch in
open private checkedNat from VeriTile.TileLang.Scale.Args in
theorem genK23_lowerW_okC {N E C A T r bx tx : Nat} (hr : r < N) (hr32 : r < int32Limit) (htx : tx < 128) :
    lowerBody (genArgs N E C T r bx tx) ([occ0] ++ (facts N E C A T ++ [tid, lanes, k23BrWE])) =
      .ok (occ0 :: (factsL N E C A T r ++ tidL tx :: lanes :: [k23BrWE])) := by
  have h32 : tx < int32Limit := by unfold int32Limit; omega
  have hb := lower_k23BrW (genArgs N E C T r bx tx)
  have ho := lower_occ0 (genArgs N E C T r bx tx)
  simp only [genArgs] at hb ho
  simp [facts, factoryFacts, p1Prime, SyncCut.declareThreads, MemCut.declareRanks,
    MemCut.declareDeepEP, BlocksCut.declare, List.cons_append, List.nil_append, tid, lanes,
    lowerBody, lowerStmt, lowerPlace, lowerScaleQueries, lowerScaleQueriesValues,
    isScaleScalarQuery, evalQueryNat, checkedNat, genArgs, hr, hr32, h32, htx,
    bind, Except.bind, pure, Except.pure, hb, ho]
  rfl

open private lowerBody from VeriTile.TileLang.Scale.ThreadLaunch in
/-- CANDIDATE (round 92 C; the proof of round 89 A's `genK23_start_ok` at `N = 2`). **The start
is `.ok` at `N = 2`** for every thread `(r, bx, tx)`, `r < 2`, `bx ≤ 2`, `tx < 128`, at every
launch state with two ranks. -/
theorem genK23_N2_start_okC (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    (hσ : σ₀.numRanks = 2) {r bx tx : Nat} (hr : r < 2) (hbx : bx < 2 + 1) (htx : tx < 128) :
    ∃ p, (genK23Launch plan env σ₀ 2 2 1 1 1).start (genAgent r bx tx) = some (.ok p) := by
  have h128 : 128 * 2 < 2^31 := by norm_num
  have hr32 : r < int32Limit := by unfold int32Limit; omega
  rw [genK23_start_sym plan env σ₀ hr hbx htx]
  obtain ⟨n, hc⟩ := k23_check_okC tx
  have hlook : ([(`bx, Expr.Scalar.integer (Int.ofNat bx))] ++ tensors 2 2 1 1 r).lookup Expr.electLaneName = none := by
    rfl
  have hl := genK23_lowerW_okC (E := 2) (C := 1) (A := 1) (T := 1) (bx := bx) hr hr32 htx
  have he := elect_todo 2 2 1 1 1 r tx
  unfold ShuffleElect.generatedStartAt WarpShuffle.generatedStart
  rw [ThreadReturn.elim_of_not_hasReturn _ [] (genBodyP_noReturn 2 2 1 1 1), k23P_hasElect]
  simp only [List.append_nil, rewrite_genBody, bind, Except.bind, genK23_args_frameC h128 hr hbx htx hσ, hlook]
  have hth : (genArgs 2 2 1 1 r bx tx).threads = [128, 1, 1] := rfl
  simp only [hth, genArgs_lin, hc, List.isEmpty_nil, if_true, occStart_eq, ScaleArgs.initialCursor,
    genK23_args_frameC h128 hr hbx htx hσ, bind, Except.bind, pure, Except.pure, hl, Cursor.start, he, one_ne_zero, if_false]
  exact ⟨_, rfl⟩

/-- Round 92 C. The `N = 2` launch on the two-rank launch state. -/
noncomputable abbrev k23L2 (e : Dist.Launch Unit) : Dist.Launch (Except String Cursor) :=
  genK23Launch k23N2Plan (k23N2Env e) k23Mem2 2 2 1 1 1

/-- CANDIDATE (round 92 C). **`hs` of `genK23_N2_cta0_arrive61` holds** for every CTA 0 thread
of `k23L2`. -/
theorem genK23_N2_hs (e : Dist.Launch Unit) {r tx : Nat} (hr : r < 2) (htx : tx < 128) :
    ∃ p, (k23L2 e).start (genAgent r 0 tx) = some (.ok p) :=
  genK23_N2_start_okC _ _ _ k23Mem2_ranks hr (by omega) htx

/-! ## Counting the trace -/

theorem k23_val_snoc_none (init : Counter → Nat) (tr : Trace) (x : Agent × Event) (c : Counter)
    (hx : x.2.bump? = none) : Counter.value init (tr ++ [x]) c = Counter.value init tr c := by
  simp [Counter.value, List.foldl_append, hx]

theorem k23_val_snoc_arr (init : Counter → Nat) (tr : Trace) (a : Agent) :
    Counter.value init (tr ++ [(a, BlocksCut.half Bool.false 0 (128 * 2) 0)]) (BlocksCut.counter 0) =
      Counter.value init tr (BlocksCut.counter 0) + 1 := by
  simp [Counter.value, List.foldl_append, BlocksCut.half, Event.bump?, BlocksCut.arrivalMode]
  rfl

/-- Round 92 C. The `DD:61` arrival and return of CTA 0 thread `(r, tx)` at `N = 2`. -/
def k23Arr61 (x : Nat × Nat) : Agent × Event := (genAgent x.1 0 x.2, BlocksCut.half Bool.false 0 (128 * 2) 0)
def k23Ret61 (x : Nat × Nat) : Agent × Event := (genAgent x.1 0 x.2, BlocksCut.half Bool.false 0 (128 * 2) 1)

theorem k23_val_arrs (init : Counter → Nat) : ∀ xs : List (Nat × Nat),
    Counter.value init (xs.map k23Arr61).reverse (BlocksCut.counter 0) = init (BlocksCut.counter 0) + xs.length
  | [] => rfl
  | x :: xs => by
    rw [List.map_cons, List.reverse_cons]
    refine (k23_val_snoc_arr init _ _).trans ?_
    rw [k23_val_arrs init xs, List.length_cons, Nat.add_assoc]

theorem k23_val_rets (init : Counter → Nat) (tr : Trace) : ∀ ys : List (Nat × Nat),
    Counter.value init (tr ++ (ys.map k23Ret61).reverse) (BlocksCut.counter 0) =
      Counter.value init tr (BlocksCut.counter 0)
  | [] => by rw [List.map_nil, List.reverse_nil, List.append_nil]
  | y :: ys => by
    rw [List.map_cons, List.reverse_cons, ← List.append_assoc, k23_val_snoc_none _ _ _ _ rfl,
      k23_val_rets init tr ys]

/-- Round 92 C. The 256 CTA 0 threads `(r, tx)`, `r < 2`, `tx < 128`. -/
def k23All : List (Nat × Nat) := (List.range 2) ×ˢ (List.range 128)

theorem k23All_nodup : k23All.Nodup := (List.nodup_range).product List.nodup_range

theorem mem_k23All {x : Nat × Nat} : x ∈ k23All ↔ x.1 < 2 ∧ x.2 < 128 := by
  obtain ⟨a, b⟩ := x
  simp [k23All]

theorem k23All_length : k23All.length = 256 := by
  rw [k23All, List.length_product, List.length_range, List.length_range]

theorem k23_initial_trace {P : Type} (l : Launch P) (σ : DistState) : (l.initial σ).trace = [] := rfl

/-! ## Phase A: the 256 `DD:61` arrivals -/

/-- CANDIDATE (round 92 C). **Phase A.** From every initial memory `σ`, for every list `xs` of
distinct CTA 0 threads, a run of `k23L2` takes each thread of `xs` through its start segment and
its `DD:61` arrival. Its trace is exactly those arrivals, each thread of `xs` is ready at its
`DD:61` return cursor `q61`, and every other thread is still at its start. -/
theorem genK23_N2_phaseA (e : Dist.Launch Unit) (σ : DistState) : ∀ xs : List (Nat × Nat), xs.Nodup →
    (∀ x ∈ xs, x.1 < 2 ∧ x.2 < 128) →
    ∃ sched c, Run (k23L2 e) ((k23L2 e).initial σ) sched c ∧ c.trace = (xs.map k23Arr61).reverse ∧
      (∀ x ∈ xs, ∃ σ', c.pc (genAgent x.1 0 x.2) = some (.ready (.ok (q61 (factFrame 2 2 1 1 1 x.1 x.2 σ' none))))) ∧
      ∀ b, (∀ x ∈ xs, b ≠ genAgent x.1 0 x.2) → c.pc b = ((k23L2 e).initial σ).pc b
  | [], _, _ => ⟨[], _, .nil _, rfl, fun _ h => absurd h List.not_mem_nil, fun _ _ => rfl⟩
  | x :: xs, hd, hb => by
    obtain ⟨hx, hd'⟩ := List.nodup_cons.1 hd
    obtain ⟨sched, c, run, htr, hq, ho⟩ := genK23_N2_phaseA e σ xs hd' (fun y hy => hb y (List.mem_cons_of_mem _ hy))
    obtain ⟨hr, htx⟩ := hb x List.mem_cons_self
    obtain ⟨p, hs⟩ := genK23_N2_hs e hr htx
    have hpc : c.pc (genAgent x.1 0 x.2) = some (.ready (.ok p)) := by
      rw [ho _ (fun y hy he => by
        obtain ⟨e1, -, e3⟩ := genAgent_inj he
        exact hx (by rw [show x = y from Prod.ext e1 e3]; exact hy))]
      show Option.map Cursor.ready ((k23L2 e).start _) = _
      rw [hs]; rfl
    obtain ⟨c₁, c₂, st1, st2, ht, hp, ho2⟩ := genK23_N2_cta0_arrive61 e k23Mem2 run hr htx hs hpc
    refine ⟨sched ++ [.agent (genAgent x.1 0 x.2)] ++ [.agent (genAgent x.1 0 x.2)], c₂,
      Run.k23_snoc (Run.k23_snoc run st1) st2, ?_, ?_, ?_⟩
    · rw [ht, htr, List.map_cons, List.reverse_cons]; rfl
    · intro y hy
      rcases List.mem_cons.1 hy with rfl | hy
      · exact ⟨_, hp⟩
      · have hne : genAgent y.1 0 y.2 ≠ genAgent x.1 0 x.2 := fun he => by
          obtain ⟨e1, -, e3⟩ := genAgent_inj he
          exact hx (by rw [show x = y from Prod.ext e1.symm e3.symm]; exact hy)
        rw [ho2 _ hne]; exact hq y hy
    · intro b hbn
      rw [ho2 b (hbn x List.mem_cons_self)]
      exact ho b (fun y hy => hbn y (List.mem_cons_of_mem _ hy))

/-! ## Phase B: the 256 `DD:61` returns -/

theorem k23_half61_ret : BlocksCut.half Bool.false 0 (128 * 2) 1 = .wait (BlocksCut.counter 0) .ge 256 .plain := rfl

theorem k23L2_init0 (e : Dist.Launch Unit) : (k23L2 e).initialCount (BlocksCut.counter 0) = 0 := by
  obtain ⟨L, -, -, -, h0, -⟩ := (k23N2_roster_sat e k23Mem2).1
  exact h0

/-- CANDIDATE (round 92 C). **One `DD:61` return.** In a run of `k23L2` from any memory, a CTA 0
thread ready at its `DD:61` return cursor `q61`, with at least `256` arrivals counted on the
rendezvous counter, takes its segment step and fires its return. It is then ready at the
`DD:65` cursor `q65`, the trace has gained the return, and no other thread's state has changed. -/
theorem genK23_N2_cta0_return61 (e : Dist.Launch Unit) {σ : DistState} {sched : Schedule}
    {c : Config (Except String Cursor)} (run : Run (k23L2 e) ((k23L2 e).initial σ) sched c)
    {r tx : Nat} (hr : r < 2) (htx : tx < 128) {σ' : DistState}
    (hpc : c.pc (genAgent r 0 tx) = some (.ready (.ok (q61 (factFrame 2 2 1 1 1 r tx σ' none)))))
    (hcnt : 256 ≤ Counter.value (k23L2 e).initialCount c.trace (BlocksCut.counter 0)) :
    ∃ c₁ c₂, step (k23L2 e) c (.agent (genAgent r 0 tx)) c₁ ∧ step (k23L2 e) c₁ (.agent (genAgent r 0 tx)) c₂ ∧
      c₂.trace = c.trace ++ [k23Ret61 (r, tx)] ∧
      c₂.pc (genAgent r 0 tx) = some (.ready (.ok (q65 (factFrame 2 2 1 1 1 r tx σ' none) c.mem))) ∧
      ∀ b, b ≠ genAgent r 0 tx → c₂.pc b = c.pc b := by
  have hN : (2 : Nat) < int32Limit := by unfold int32Limit; omega
  obtain ⟨p, hs⟩ := genK23_N2_hs e hr htx
  obtain ⟨-, h2, -⟩ := genK23_cta0_chain k23ScalarPin k23N2Plan (k23N2Env e) k23Mem2 k23N2_sizes hr htx hs
    σ' c.mem c.mem
  rw [k23_half61_ret] at h2
  obtain ⟨c₁, st1, hp1, ht1, -, ho1⟩ := genK23_segment_step k23N2Plan (k23N2Env e) k23Mem2 hN run hr
    (by omega) htx hpc h2
  have run1 := Run.k23_snoc run st1
  obtain ⟨c₂, st2, ht2, -, -, hp2, ho2⟩ := genK23_fire1_step k23N2Plan (k23N2Env e) k23Mem2 hN run1 hp1
    (by simp [genAgent, Agent.within])
    (by simp [Event.AccessibleBy, Event.accesses, BlocksCut.counter])
    (Fire.wait (l := k23L2 e) (s := c₁.toMachine) (genAgent r 0 tx) (BlocksCut.counter 0) .ge 256 .plain _ rfl
      (show 256 ≤ Counter.value (k23L2 e).initialCount c₁.trace (BlocksCut.counter 0) by rw [ht1]; exact hcnt))
  exact ⟨c₁, c₂, st1, st2, by rw [ht2, ht1]; rfl, hp2, fun b hb => (ho2 b hb).trans (ho1 b hb)⟩

/-- CANDIDATE (round 92 C). **Phase B.** From every initial memory `σ`, for every list `ys` of
distinct CTA 0 threads, a run of `k23L2` takes all 256 CTA 0 threads through their `DD:61`
arrivals (phase A) and then each thread of `ys` through its `DD:61` return. Its trace is the 256
arrivals followed by those returns. Each thread of `ys` is ready at its `DD:65` cursor `q65`,
every other CTA 0 thread is still ready at `q61`, and every thread outside CTA 0 is still at its
start. -/
theorem genK23_N2_phaseB (e : Dist.Launch Unit) (σ : DistState) : ∀ ys : List (Nat × Nat), ys.Nodup →
    (∀ y ∈ ys, y.1 < 2 ∧ y.2 < 128) →
    ∃ sched c, Run (k23L2 e) ((k23L2 e).initial σ) sched c ∧
      c.trace = (k23All.map k23Arr61).reverse ++ (ys.map k23Ret61).reverse ∧
      (∀ y ∈ ys, ∃ σ' σ'', c.pc (genAgent y.1 0 y.2) =
        some (.ready (.ok (q65 (factFrame 2 2 1 1 1 y.1 y.2 σ' none) σ'')))) ∧
      (∀ x ∈ k23All, x ∉ ys → ∃ σ', c.pc (genAgent x.1 0 x.2) =
        some (.ready (.ok (q61 (factFrame 2 2 1 1 1 x.1 x.2 σ' none))))) ∧
      ∀ b, (∀ x ∈ k23All, b ≠ genAgent x.1 0 x.2) → c.pc b = ((k23L2 e).initial σ).pc b
  | [], _, _ => by
    obtain ⟨sched, c, run, htr, hq, ho⟩ := genK23_N2_phaseA e σ k23All k23All_nodup (fun x hx => mem_k23All.1 hx)
    exact ⟨sched, c, run, by rw [htr, List.map_nil, List.reverse_nil, List.append_nil],
      fun _ h => absurd h List.not_mem_nil,
      fun x hx _ => hq x hx, ho⟩
  | y :: ys, hd, hb => by
    obtain ⟨hy, hd'⟩ := List.nodup_cons.1 hd
    obtain ⟨sched, c, run, htr, hq, hw, ho⟩ := genK23_N2_phaseB e σ ys hd' (fun z hz => hb z (List.mem_cons_of_mem _ hz))
    obtain ⟨hr, htx⟩ := hb y List.mem_cons_self
    obtain ⟨σ', hpc⟩ := hw y (mem_k23All.2 ⟨hr, htx⟩) hy
    have hcnt : 256 ≤ Counter.value (k23L2 e).initialCount c.trace (BlocksCut.counter 0) := by
      rw [htr, k23_val_rets, k23_val_arrs, k23L2_init0, k23All_length]
    obtain ⟨c₁, c₂, st1, st2, ht, hp, ho2⟩ := genK23_N2_cta0_return61 e run hr htx hpc hcnt
    have hne : ∀ z : Nat × Nat, z ≠ y → genAgent z.1 0 z.2 ≠ genAgent y.1 0 y.2 := fun z hz he => by
      obtain ⟨e1, -, e3⟩ := genAgent_inj he
      exact hz (Prod.ext e1 e3)
    refine ⟨sched ++ [.agent (genAgent y.1 0 y.2)] ++ [.agent (genAgent y.1 0 y.2)], c₂,
      Run.k23_snoc (Run.k23_snoc run st1) st2, ?_, ?_, ?_, ?_⟩
    · rw [ht, htr, List.map_cons, List.reverse_cons, List.append_assoc]
    · intro z hz
      rcases List.mem_cons.1 hz with rfl | hz
      · exact ⟨_, _, hp⟩
      · rw [ho2 _ (hne z (fun h => hy (h ▸ hz)))]; exact hq z hz
    · intro x hx hxn
      rw [ho2 _ (hne x (fun h => hxn (h ▸ List.mem_cons_self)))]
      exact hw x hx (fun h => hxn (List.mem_cons_of_mem _ h))
    · intro b hbn
      rw [ho2 b (hbn y (mem_k23All.2 ⟨hr, htx⟩))]
      exact ho b hbn

/-- CANDIDATE (round 92 C). **All 256 `DD:61` returns.** From every initial memory, a run of
`k23L2` ends with every CTA 0 thread ready at its `DD:65` cursor `q65`, every other thread at its
start, and the trace the 256 arrivals followed by the 256 returns. -/
theorem genK23_N2_phaseB_all (e : Dist.Launch Unit) (σ : DistState) :
    ∃ sched c, Run (k23L2 e) ((k23L2 e).initial σ) sched c ∧
      c.trace = (k23All.map k23Arr61).reverse ++ (k23All.map k23Ret61).reverse ∧
      (∀ r tx, r < 2 → tx < 128 → ∃ σ' σ'', c.pc (genAgent r 0 tx) =
        some (.ready (.ok (q65 (factFrame 2 2 1 1 1 r tx σ' none) σ'')))) ∧
      ∀ b, (∀ r tx, r < 2 → tx < 128 → b ≠ genAgent r 0 tx) → c.pc b = ((k23L2 e).initial σ).pc b := by
  obtain ⟨sched, c, run, htr, hq, -, ho⟩ := genK23_N2_phaseB e σ k23All k23All_nodup (fun x hx => mem_k23All.1 hx)
  exact ⟨sched, c, run, htr, fun r tx hr htx => hq (r, tx) (mem_k23All.2 ⟨hr, htx⟩),
    fun b hb => ho b (fun x hx => hb x.1 x.2 (mem_k23All.1 hx).1 (mem_k23All.1 hx).2)⟩

#axiomsClean k23Mem2_ranks
#axiomsClean k23Mem2_cell
#axiomsClean genBodyP_not_threadIndep
#axiomsClean k23_walkFuel_indepC
#axiomsClean k23_check_indepC
#axiomsClean k23_decided_electC
#axiomsClean k23_body_indepC
#axiomsClean k23ChkBC_0
#axiomsClean k23ChkBC_1
#axiomsClean k23_check_ok_ofC
#axiomsClean k23_check_okC
#axiomsClean genK23_args_validC
#axiomsClean genK23_args_frameC
#axiomsClean genK23_lowerW_okC
#axiomsClean genK23_N2_start_okC
#axiomsClean genK23_N2_hs
#axiomsClean k23_val_snoc_none
#axiomsClean k23_val_snoc_arr
#axiomsClean k23_val_arrs
#axiomsClean k23_val_rets
#axiomsClean k23All_nodup
#axiomsClean mem_k23All
#axiomsClean k23All_length
#axiomsClean k23_initial_trace
#axiomsClean genK23_N2_phaseA
#axiomsClean k23_half61_ret
#axiomsClean k23L2_init0
#axiomsClean genK23_N2_cta0_return61
#axiomsClean genK23_N2_phaseB
#axiomsClean genK23_N2_phaseB_all
#print axioms genK23_N2_hs
#print axioms genK23_N2_phaseB_all

end VeriTile.Bench.DeepEP.GeneratedK23
