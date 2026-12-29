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
  the trace, and the returns do not change it. Phases A and B keep every global
  `barrier_signal` cell (`k23_own_step`, `genK23_segQB`).
- **Phase C** (`genK23_N2_phaseC`): from `sigNat (itrBool oneMem)`, with `per_rank_buffer`,
  `per_expert_buffer` and `barrier_signal` symmetric (`K23SymmUsed`, the named premise of this
  phase, round 93 C; host evidence `DD:140`–`147`), each thread `tx < 2` fires its `DD:66` store,
  its `DD:68` store, its `DD:70` word release and its `DD:70` arrival, and each thread `tx ≥ 2`
  its `DD:70` arrival. The words stay `nat` cells (`K23WNat`), so each release fires.
- **`tr` is satisfiable** (`genK23_N2_sig_tr_sat`): after phase C the counter is `512`, and
  thread `(0, 0, 2)` fires its `DD:70` return. So `run` and `tr` of
  `genK23_order70_postStore_N2_sig` hold together at `σ₀ = k23Mem2` for every base environment
  satisfying `K23SymmUsed`. That includes the host-faithful environment
  `{e with symm := k23HostSymm}`, where only the seven host symmetric buffers are symmetric and
  everything else is plain (`k23HostSymm_used`, `k23HostSymm_plain`, `genK23_N2_sig_tr_host`).
- **Retirement** (round 93 C): `genK23_N2_oneMem_tr_falseT` and `genK23_N2_zeroMem_tr_falseT`
  refute `run` + `tr` with no premise on `oneMem` and `zeroMem`, so the six candidates on those
  memories are vacuous (see the section at the end). Nothing is deleted.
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

/-! ## One own step, with the `barrier_signal` frame -/

/-- Round 92 C. A global `barrier_signal` cell is a cell outside `QB`. -/
theorem qb_region {q : Addr} (h : ¬ QB q) : q.region = ⟨"barrier_signal"⟩ := by
  by_contra hc; exact h (.inr hc)

/-- CANDIDATE (round 92 C). No reachable segment of the K23 launch writes a global
`barrier_signal` cell: every cell it writes is in `QB` (round 91 C's `genK23_segBS`, for every
such cell). -/
theorem genK23_segQB (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) : ∀ a pc, PCReach (genK23Launch plan env σ₀ N E C A T) a (.ready pc) →
      ∀ m q, q ∈ (((genK23Launch plan env σ₀ N E C A T).program a).segment pc).writes m → QB q := by
  intro a pc h m q hq
  obtain ⟨pc0, hs⟩ := pcReach_started h
  obtain ⟨r, bx, tx, hr, hbx, htx, rfl⟩ := genK23_start_some hs
  rw [genK23_program plan env σ₀ hr hbx htx] at hq
  cases pc with
  | error e => simp [Unroll.program] at hq
  | ok p =>
    have hi := genK23_hinv plan env σ₀ hN _ p h
    have hb := genK23_reach_bs plan env σ₀ hN hr hbx htx h p rfl
    have hw := walk_bsStores (genLib_bsStores plan N E C T r bx tx)
      (genArgs N E C T r bx tx).signalRegion p hi.1 hb.1
    exact hw.writes { p.frame (.single default) with memory := m } hb.2 _ hq

/-- CANDIDATE (round 92 C). A segment step of `k23L2` in a run keeps every global
`barrier_signal` cell. -/
theorem k23_seg_frame (e : Dist.Launch Unit) {σ : DistState} {sched : Schedule}
    {s t : Config (Except String Cursor)} {a : Agent}
    (r0 : Run (k23L2 e) ((k23L2 e).initial σ) sched s) (st : step (k23L2 e) s (.agent a) t)
    {pc : Except String Cursor} (hpc : s.pc a = some (.ready pc)) {q : Addr} (hq : ¬ QB q) :
    t.mem.cell q = s.mem.cell q := by
  have hN : (2 : Nat) < int32Limit := by unfold int32Limit; omega
  have hR := run_reach r0
  cases st with
  | segment atPC code owner access success =>
    subst code
    exact (genK23_footReach_all k23N2Plan (k23N2Env e) k23Mem2 2 2 1 1 1 _ _ (hR.1 _ _ atPC)).frame _ _
      success q (fun hw => hq (genK23_segQB k23N2Plan (k23N2Env e) k23Mem2 hN _ _ (hR.1 _ _ atPC) _ q hw))
  | fire atPC _ _ => rw [hpc] at atPC; cases atPC

/-- CANDIDATE (round 92 C). **One own step of a CTA 0 thread**: a thread ready at `.ok p`, whose
next event at the current memory is a singleton group `x` of its own that fires at every machine
with the same trace and pending list whose global `barrier_signal` cells are those of the current
memory, takes its segment step and fires `x`. The machine it fires at is returned. -/
theorem k23_own_step (e : Dist.Launch Unit) {σ : DistState} {sched : Schedule}
    {c : Config (Except String Cursor)} (run : Run (k23L2 e) ((k23L2 e).initial σ) sched c)
    {r tx : Nat} (hr : r < 2) (htx : tx < 128) {p : Cursor}
    (hpc : c.pc (genAgent r 0 tx) = some (.ready (.ok p)))
    {x : Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hn : ((k23L2 e).program (genAgent r 0 tx)).next (.ok p) c.mem = .emitGroup x [] k)
    (hown : x.actor.within (genAgent r 0 tx)) (hacc : x.event.AccessibleBy (k23L2 e).symm x.actor)
    (hf : ∀ s : Machine, s.trace = c.trace → s.pending = c.pending →
      (∀ q, ¬ QB q → s.mem.cell q = c.mem.cell q) →
      ∃ mem pend v, Fire (k23L2 e) s x mem pend v) :
    ∃ sched' c' v, Run (k23L2 e) ((k23L2 e).initial σ) sched' c' ∧
      c'.trace = c.trace ++ [(x.actor, x.event)] ∧ c'.pc (genAgent r 0 tx) = some (.ready (k [v])) ∧
      (∀ b, b ≠ genAgent r 0 tx → c'.pc b = c.pc b) ∧
      ∃ s : Machine, s.trace = c.trace ∧ (∀ q, ¬ QB q → s.mem.cell q = c.mem.cell q) ∧
        ∃ pend, Fire (k23L2 e) s x c'.mem pend v := by
  have hN : (2 : Nat) < int32Limit := by unfold int32Limit; omega
  obtain ⟨c₁, st1, hp1, ht1, hpe1, ho1⟩ := genK23_segment_step k23N2Plan (k23N2Env e) k23Mem2 hN run hr
    (by omega) htx hpc hn
  have hm1 : ∀ q, ¬ QB q → c₁.mem.cell q = c.mem.cell q := fun q hq => k23_seg_frame e run st1 hpc hq
  obtain ⟨mem, pend, v, hfire⟩ := hf c₁.toMachine ht1 hpe1 hm1
  obtain ⟨c₂, st2, ht2, hm2, -, hp2, ho2⟩ := genK23_fire1_step k23N2Plan (k23N2Env e) k23Mem2 hN
    (Run.k23_snoc run st1) hp1 hown hacc hfire
  refine ⟨_, c₂, v, Run.k23_snoc (Run.k23_snoc run st1) st2, by rw [ht2, ht1], hp2,
    fun b hb => (ho2 b hb).trans (ho1 b hb), c₁.toMachine, ht1, hm1, pend, ?_⟩
  rw [hm2]; exact hfire

/-- Round 92 C. A rendezvous half writes no cell. -/
theorem k23_half_noWrite (release : Bool) (k : Nat) (q : Addr) :
    q ∉ (BlocksCut.half release 0 (128 * 2) k).writeCells := by
  unfold BlocksCut.half; split <;> simp [Event.writeCells, BlocksCut.counter]

/-- Round 92 C. A fire that writes no global `barrier_signal` cell keeps them. -/
theorem k23_fire_keep {P : Type} {l : Launch P} {s : Machine} {x : Emission} {mem : DistState}
    {pend : List Outstanding} {v : Option VeriTile.Triton.MemCell} (hf : Fire l s x mem pend v)
    (hx : ∀ q, ¬ QB q → q ∉ x.event.writeCells) {q : Addr} (hq : ¬ QB q) : mem.cell q = s.mem.cell q :=
  Fire.cell_frame hf (hx q hq)

/-- CANDIDATE (round 92 C). `genK23_N2_cta0_arrive61` restated through `k23_own_step`, with the
`barrier_signal` frame. -/
theorem genK23_N2_cta0_arrive61F (e : Dist.Launch Unit) {σ : DistState} {sched : Schedule}
    {c : Config (Except String Cursor)} (run : Run (k23L2 e) ((k23L2 e).initial σ) sched c)
    {r tx : Nat} (hr : r < 2) (htx : tx < 128) {p : Cursor}
    (hs : (k23L2 e).start (genAgent r 0 tx) = some (.ok p))
    (hpc : c.pc (genAgent r 0 tx) = some (.ready (.ok p))) :
    ∃ sched' c', Run (k23L2 e) ((k23L2 e).initial σ) sched' c' ∧ c'.trace = c.trace ++ [k23Arr61 (r, tx)] ∧
      c'.pc (genAgent r 0 tx) = some (.ready (.ok (q61 (factFrame 2 2 1 1 1 r tx c.mem none)))) ∧
      (∀ b, b ≠ genAgent r 0 tx → c'.pc b = c.pc b) ∧ ∀ q, ¬ QB q → c'.mem.cell q = c.mem.cell q := by
  obtain ⟨h1, -⟩ := genK23_cta0_chain k23ScalarPin k23N2Plan (k23N2Env e) k23Mem2 k23N2_sizes hr htx hs
    c.mem c.mem c.mem
  obtain ⟨sched', c', v, run', ht, hp, ho, s, -, hm, pend, hf⟩ := k23_own_step e run hr htx hpc h1
    (by simp [genAgent, Agent.within])
    (by simp [BlocksCut.half, Event.AccessibleBy, Event.accesses, Bump.accesses, BlocksCut.counter])
    (fun s _ _ _ => ⟨_, _, _, Fire.bump (l := k23L2 e) (s := s) (genAgent r 0 tx) _ _ (fun _ => rfl)⟩)
  exact ⟨sched', c', run', ht, hp, ho, fun q hq =>
    (k23_fire_keep hf (fun q _ => k23_half_noWrite Bool.false 0 q) hq).trans (hm q hq)⟩

/-! ## Phase A: the 256 `DD:61` arrivals -/

/-- CANDIDATE (round 92 C). **Phase A.** From every initial memory `σ`, for every list `xs` of
distinct CTA 0 threads, a run of `k23L2` takes each thread of `xs` through its start segment and
its `DD:61` arrival. Its trace is exactly those arrivals, each thread of `xs` is ready at its
`DD:61` return cursor `q61`, every other thread is still at its start, and every global
`barrier_signal` cell still holds its initial content. -/
theorem genK23_N2_phaseA (e : Dist.Launch Unit) (σ : DistState) : ∀ xs : List (Nat × Nat), xs.Nodup →
    (∀ x ∈ xs, x.1 < 2 ∧ x.2 < 128) →
    ∃ sched c, Run (k23L2 e) ((k23L2 e).initial σ) sched c ∧ c.trace = (xs.map k23Arr61).reverse ∧
      (∀ x ∈ xs, ∃ σ', c.pc (genAgent x.1 0 x.2) = some (.ready (.ok (q61 (factFrame 2 2 1 1 1 x.1 x.2 σ' none))))) ∧
      (∀ b, (∀ x ∈ xs, b ≠ genAgent x.1 0 x.2) → c.pc b = ((k23L2 e).initial σ).pc b) ∧
      ∀ q, ¬ QB q → c.mem.cell q = σ.cell q
  | [], _, _ => ⟨[], _, .nil _, rfl, fun _ h => absurd h List.not_mem_nil, fun _ _ => rfl, fun _ _ => rfl⟩
  | x :: xs, hd, hb => by
    obtain ⟨hx, hd'⟩ := List.nodup_cons.1 hd
    obtain ⟨sched, c, run, htr, hq, ho, hm⟩ := genK23_N2_phaseA e σ xs hd' (fun y hy => hb y (List.mem_cons_of_mem _ hy))
    obtain ⟨hr, htx⟩ := hb x List.mem_cons_self
    obtain ⟨p, hs⟩ := genK23_N2_hs e hr htx
    have hpc : c.pc (genAgent x.1 0 x.2) = some (.ready (.ok p)) := by
      rw [ho _ (fun y hy he => by
        obtain ⟨e1, -, e3⟩ := genAgent_inj he
        exact hx (by rw [show x = y from Prod.ext e1 e3]; exact hy))]
      show Option.map Cursor.ready ((k23L2 e).start _) = _
      rw [hs]; rfl
    obtain ⟨sched', c₂, run', ht, hp, ho2, hm2⟩ := genK23_N2_cta0_arrive61F e run hr htx hs hpc
    refine ⟨sched', c₂, run', ?_, ?_, ?_, fun q hq => (hm2 q hq).trans (hm q hq)⟩
    · rw [ht, htr, List.map_cons, List.reverse_cons]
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
`DD:65` cursor `q65`, the trace has gained the return, no other thread's state has changed, and
every global `barrier_signal` cell is kept. -/
theorem genK23_N2_cta0_return61 (e : Dist.Launch Unit) {σ : DistState} {sched : Schedule}
    {c : Config (Except String Cursor)} (run : Run (k23L2 e) ((k23L2 e).initial σ) sched c)
    {r tx : Nat} (hr : r < 2) (htx : tx < 128) {σ' : DistState}
    (hpc : c.pc (genAgent r 0 tx) = some (.ready (.ok (q61 (factFrame 2 2 1 1 1 r tx σ' none)))))
    (hcnt : 256 ≤ Counter.value (k23L2 e).initialCount c.trace (BlocksCut.counter 0)) :
    ∃ sched' c', Run (k23L2 e) ((k23L2 e).initial σ) sched' c' ∧ c'.trace = c.trace ++ [k23Ret61 (r, tx)] ∧
      c'.pc (genAgent r 0 tx) = some (.ready (.ok (q65 (factFrame 2 2 1 1 1 r tx σ' none) c.mem))) ∧
      (∀ b, b ≠ genAgent r 0 tx → c'.pc b = c.pc b) ∧ ∀ q, ¬ QB q → c'.mem.cell q = c.mem.cell q := by
  obtain ⟨p, hs⟩ := genK23_N2_hs e hr htx
  obtain ⟨-, h2, -⟩ := genK23_cta0_chain k23ScalarPin k23N2Plan (k23N2Env e) k23Mem2 k23N2_sizes hr htx hs
    σ' c.mem c.mem
  rw [k23_half61_ret] at h2
  obtain ⟨sched', c', v, run', ht, hp, ho, s, -, hm, pend, hf⟩ := k23_own_step e run hr htx hpc h2
    (by simp [genAgent, Agent.within])
    (by simp [Event.AccessibleBy, Event.accesses, BlocksCut.counter])
    (fun s hts _ _ => ⟨_, _, _, Fire.wait (l := k23L2 e) (s := s) (genAgent r 0 tx) (BlocksCut.counter 0) .ge 256
      .plain _ rfl (show 256 ≤ Counter.value (k23L2 e).initialCount s.trace (BlocksCut.counter 0) by
        rw [hts]; exact hcnt)⟩)
  refine ⟨sched', c', run', ht, hp, ho, fun q hq => (k23_fire_keep hf (fun q _ => ?_) hq).trans (hm q hq)⟩
  simp [Event.writeCells]

/-- CANDIDATE (round 92 C). **Phase B.** From every initial memory `σ`, for every list `ys` of
distinct CTA 0 threads, a run of `k23L2` takes all 256 CTA 0 threads through their `DD:61`
arrivals (phase A) and then each thread of `ys` through its `DD:61` return. Its trace is the 256
arrivals followed by those returns. Each thread of `ys` is ready at its `DD:65` cursor `q65`,
every other CTA 0 thread is still ready at `q61`, every thread outside CTA 0 is still at its
start, and every global `barrier_signal` cell still holds its initial content. -/
theorem genK23_N2_phaseB (e : Dist.Launch Unit) (σ : DistState) : ∀ ys : List (Nat × Nat), ys.Nodup →
    (∀ y ∈ ys, y.1 < 2 ∧ y.2 < 128) →
    ∃ sched c, Run (k23L2 e) ((k23L2 e).initial σ) sched c ∧
      c.trace = (k23All.map k23Arr61).reverse ++ (ys.map k23Ret61).reverse ∧
      (∀ y ∈ ys, ∃ σ' σ'', c.pc (genAgent y.1 0 y.2) =
        some (.ready (.ok (q65 (factFrame 2 2 1 1 1 y.1 y.2 σ' none) σ'')))) ∧
      (∀ x ∈ k23All, x ∉ ys → ∃ σ', c.pc (genAgent x.1 0 x.2) =
        some (.ready (.ok (q61 (factFrame 2 2 1 1 1 x.1 x.2 σ' none))))) ∧
      (∀ b, (∀ x ∈ k23All, b ≠ genAgent x.1 0 x.2) → c.pc b = ((k23L2 e).initial σ).pc b) ∧
      ∀ q, ¬ QB q → c.mem.cell q = σ.cell q
  | [], _, _ => by
    obtain ⟨sched, c, run, htr, hq, ho, hm⟩ := genK23_N2_phaseA e σ k23All k23All_nodup (fun x hx => mem_k23All.1 hx)
    exact ⟨sched, c, run, by rw [htr, List.map_nil, List.reverse_nil, List.append_nil],
      fun _ h => absurd h List.not_mem_nil, fun x hx _ => hq x hx, ho, hm⟩
  | y :: ys, hd, hb => by
    obtain ⟨hy, hd'⟩ := List.nodup_cons.1 hd
    obtain ⟨sched, c, run, htr, hq, hw, ho, hm⟩ := genK23_N2_phaseB e σ ys hd' (fun z hz => hb z (List.mem_cons_of_mem _ hz))
    obtain ⟨hr, htx⟩ := hb y List.mem_cons_self
    obtain ⟨σ', hpc⟩ := hw y (mem_k23All.2 ⟨hr, htx⟩) hy
    have hcnt : 256 ≤ Counter.value (k23L2 e).initialCount c.trace (BlocksCut.counter 0) := by
      rw [htr, k23_val_rets, k23_val_arrs, k23L2_init0, k23All_length]
    obtain ⟨sched', c₂, run', ht, hp, ho2, hm2⟩ := genK23_N2_cta0_return61 e run hr htx hpc hcnt
    have hne : ∀ z : Nat × Nat, z ≠ y → genAgent z.1 0 z.2 ≠ genAgent y.1 0 y.2 := fun z hz he => by
      obtain ⟨e1, -, e3⟩ := genAgent_inj he
      exact hz (Prod.ext e1 e3)
    refine ⟨sched', c₂, run', ?_, ?_, ?_, ?_, fun q hq => (hm2 q hq).trans (hm q hq)⟩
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
start, the trace the 256 arrivals followed by the 256 returns, and every global `barrier_signal`
cell at its initial content. -/
theorem genK23_N2_phaseB_all (e : Dist.Launch Unit) (σ : DistState) :
    ∃ sched c, Run (k23L2 e) ((k23L2 e).initial σ) sched c ∧
      c.trace = (k23All.map k23Arr61).reverse ++ (k23All.map k23Ret61).reverse ∧
      (∀ r tx, r < 2 → tx < 128 → ∃ σ' σ'', c.pc (genAgent r 0 tx) =
        some (.ready (.ok (q65 (factFrame 2 2 1 1 1 r tx σ' none) σ'')))) ∧
      (∀ b, (∀ r tx, r < 2 → tx < 128 → b ≠ genAgent r 0 tx) → c.pc b = ((k23L2 e).initial σ).pc b) ∧
      ∀ q, ¬ QB q → c.mem.cell q = σ.cell q := by
  obtain ⟨sched, c, run, htr, hq, -, ho, hm⟩ := genK23_N2_phaseB e σ k23All k23All_nodup (fun x hx => mem_k23All.1 hx)
  exact ⟨sched, c, run, htr, fun r tx hr htx => hq (r, tx) (mem_k23All.2 ⟨hr, htx⟩),
    fun b hb => ho b (fun x hx => hb x.1 x.2 (mem_k23All.1 hx).1 (mem_k23All.1 hx).2), hm⟩

/-! ## Phase C: the `DD:66`/`DD:68` stores, the `DD:70` releases and the `DD:70` arrivals -/

/-- Round 92 C. Every global `barrier_signal` cell is a `nat` cell. -/
def K23WNat (m : DistState) : Prop := ∀ q, ¬ QB q → ∃ n, m.cell q = .of .nat n

theorem k23_wnat_sig : K23WNat (sigNat (itrBool oneMem)) := fun q hq => ⟨0, by simp [sigNat, qb_region hq]⟩

theorem k23_wnat_keep {m m' : DistState} (h : K23WNat m) (hm : ∀ q, ¬ QB q → m'.cell q = m.cell q) :
    K23WNat m' := fun q hq => by rw [hm q hq]; exact h q hq

/-- Round 92 C. The `num_tokens_*` cells of a run from `sigNat (itrBool oneMem)` are the int32 `1`. -/
theorem k23_nt_one (e : Dist.Launch Unit) {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (k23L2 e) ((k23L2 e).initial (sigNat (itrBool oneMem))) sched c) {r : Nat} {g : String}
    (hg : g = "num_tokens_per_rank" ∨ g = "num_tokens_per_expert") (o : Nat) :
    (c.mem.cell ⟨.global r, ⟨g⟩, o⟩).readAs .int = some (1 : Int) := by
  have hN : (2 : Nat) < int32Limit := by unfold int32Limit; omega
  rw [genK23_nt_frameS k23N2Plan (k23N2Env e) k23Mem2 hN run (q := ⟨.global r, ⟨g⟩, o⟩)
    (by rcases hg with rfl | rfl <;> simp [NotNT, k23NT])]
  rcases hg with rfl | rfl <;> simp [sigNat, itrBool, oneMem]

theorem k23_val_snoc_word (init : Counter → Nat) (tr : Trace) (a : Agent) (p : Addr) (m : Dist.Mode) :
    Counter.value init (tr ++ [(a, .bump ⟨.word p, .add, 1, m⟩)]) (BlocksCut.counter 0) =
      Counter.value init tr (BlocksCut.counter 0) := by
  simp [Counter.value, List.foldl_append, Event.bump?, BlocksCut.counter]

theorem k23_val_snoc_arr70 (init : Counter → Nat) (tr : Trace) (a : Agent) :
    Counter.value init (tr ++ [(a, BlocksCut.half Bool.true 0 (128 * 2) 2)]) (BlocksCut.counter 0) =
      Counter.value init tr (BlocksCut.counter 0) + 1 := by
  simp [Counter.value, List.foldl_append, BlocksCut.half, Event.bump?, BlocksCut.arrivalMode]
  rfl

/-- CANDIDATE (round 92 C). **One `DD:70` arrival, `tx ≥ 2`.** A CTA 0 thread `tx ≥ 2` ready at
its `DD:65` cursor fires its `DD:70` arrival (`tx ≥ N`: no store and no release). The counter
gains one, it is then ready at its `DD:70` return cursor `q70ge`, and the global `barrier_signal`
cells are kept. -/
theorem genK23_N2_cta0_arr70_ge (e : Dist.Launch Unit) {σ : DistState} {sched : Schedule}
    {c : Config (Except String Cursor)} (run : Run (k23L2 e) ((k23L2 e).initial σ) sched c)
    {r tx : Nat} (hr : r < 2) (htx : tx < 128) (hge : 2 ≤ tx) {σA σB : DistState}
    (hpc : c.pc (genAgent r 0 tx) = some (.ready (.ok (q65 (factFrame 2 2 1 1 1 r tx σA none) σB)))) :
    ∃ sched' c', Run (k23L2 e) ((k23L2 e).initial σ) sched' c' ∧
      c'.trace = c.trace ++ [(genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * 2) 2)] ∧
      c'.pc (genAgent r 0 tx) = some (.ready (.ok (q70ge (factFrame 2 2 1 1 1 r tx σA none) σB c.mem))) ∧
      (∀ b, b ≠ genAgent r 0 tx → c'.pc b = c.pc b) ∧ ∀ q, ¬ QB q → c'.mem.cell q = c.mem.cell q := by
  obtain ⟨p, hs⟩ := genK23_N2_hs e hr htx
  obtain ⟨-, -, h3⟩ := genK23_cta0_dd70_ge k23N2Plan (k23N2Env e) k23Mem2 k23N2_sizes hr htx hge hs σA σB c.mem
  obtain ⟨sched', c', v, run', ht, hp, ho, s, -, hm, pend, hf⟩ := k23_own_step e run hr htx hpc h3
    (by simp [genAgent, Agent.within])
    (by simp [BlocksCut.half, Event.AccessibleBy, Event.accesses, Bump.accesses, BlocksCut.counter])
    (fun s _ _ _ => ⟨_, _, _, Fire.bump (l := k23L2 e) (s := s) (genAgent r 0 tx) _ _ (fun _ => rfl)⟩)
  exact ⟨sched', c', run', ht, hp, ho, fun q hq =>
    (k23_fire_keep hf (fun q _ => k23_half_noWrite Bool.true 2 q) hq).trans (hm q hq)⟩

/-- Round 93 C. The named premise of phase C: exactly the three regions that phase C accesses
on another rank are symmetric. The `DD:66` store (`per_rank_buffer`), the `DD:68` store
(`per_expert_buffer`) and the `DD:70` word release (`barrier_signal`) of thread `(r, tx)`, `tx < 2`,
access rank `tx`'s memory. Host evidence: all three are listed under `# symm buffers` at
`DD:140`–`147`. No other region is constrained (round 92 C's `K23Symm` asked every region). -/
def K23SymmUsed (e : Dist.Launch Unit) : Prop :=
  e.symm ⟨"per_rank_buffer"⟩ = Bool.true ∧ e.symm ⟨"per_expert_buffer"⟩ = Bool.true ∧
    e.symm ⟨"barrier_signal"⟩ = Bool.true

theorem k23_acc_global (e : Dist.Launch Unit) (a : Agent) (t : Nat) (g : VeriTile.Triton.RegionName)
    (o : Nat) (hg : e.symm g = Bool.true) : AccessibleAt (k23L2 e).symm a ⟨.global t, g, o⟩ :=
  ⟨accessible_global a t, .inr hg⟩

/-- CANDIDATE (round 92 C). **One CTA 0 thread `tx < 2` from `DD:65` through its `DD:70`
arrival**, in a run from `sigNat (itrBool oneMem)` whose global `barrier_signal` cells are `nat`
cells, with `per_rank_buffer`, `per_expert_buffer` and `barrier_signal` symmetric (`K23SymmUsed`): the `DD:66` store, the `DD:68` store, the `DD:70` word release
and the `DD:70` arrival fire in four own steps. The counter gains one, the thread is then ready at
its `DD:70` return cursor `q70lt`, and the `barrier_signal` cells are still `nat` cells. -/
theorem genK23_N2_cta0_arr70_lt (e : Dist.Launch Unit) (hsym : K23SymmUsed e) {sched : Schedule}
    {c : Config (Except String Cursor)}
    (run : Run (k23L2 e) ((k23L2 e).initial (sigNat (itrBool oneMem))) sched c) (hW : K23WNat c.mem)
    {r tx : Nat} (hr : r < 2) (hlt : tx < 2) {σA σB : DistState}
    (hpc : c.pc (genAgent r 0 tx) = some (.ready (.ok (q65 (factFrame 2 2 1 1 1 r tx σA none) σB)))) :
    ∃ sched' c', Run (k23L2 e) ((k23L2 e).initial (sigNat (itrBool oneMem))) sched' c' ∧ K23WNat c'.mem ∧
      Counter.value (k23L2 e).initialCount c'.trace (BlocksCut.counter 0) =
        Counter.value (k23L2 e).initialCount c.trace (BlocksCut.counter 0) + 1 ∧
      (∃ σC σD : DistState, c'.pc (genAgent r 0 tx) = some (.ready (.ok (q70lt (factFrame 2 2 1 1 1 r tx σA none) σB
        σC σD (.integer (Int32.ofInt 1).toInt))))) ∧
      ∀ b, b ≠ genAgent r 0 tx → c'.pc b = c.pc b := by
  have htx : tx < 128 := by omega
  have hE : (2 : Nat) < 2^31 := by norm_num
  have hw1 : -2^31 < (Int32.ofInt 1).toInt := by decide
  -- `DD:66`
  have h3 := genK23_dd66_next k23N2Plan (k23N2Env e) k23Mem2 (E := 2) (C := 1) (A := 1) (T := 1) hr htx hlt σA σB c.mem
    (k23_nt_one e run (.inl rfl) tx)
  obtain ⟨sc1, c1, v1, run1, ht1, hp1, ho1, s1, -, hm1, pd1, hf1⟩ := k23_own_step e run hr htx hpc h3
    (by simp [genAgent, Agent.within])
    (fun _ _ _ hk => by simp [Event.accesses] at hk; rw [hk.2.1]; exact k23_acc_global e _ _ _ _ hsym.1)
    (fun s _ _ _ => ⟨_, _, _, Fire.store (l := k23L2 e) (s := s) (genAgent r 0 tx) _ _ _⟩)
  have hW1 : K23WNat c1.mem := k23_wnat_keep hW fun q hq =>
    (k23_fire_keep hf1 (fun q hq h => by
      simp [Event.writeCells] at h; rw [h] at hq; exact hq (.inr (by simp))) hq).trans (hm1 q hq)
  -- `DD:68`
  have h4 := genK23_cta0_dd67_st k23N2Plan (k23N2Env e) k23Mem2 (C := 1) (A := 1) (T := 1) (z66 := 1) hr htx hlt
    (le_refl 2) hE (q65 (factFrame 2 2 1 1 1 r tx σA none) σB) rfl σA σB c.mem c1.mem
    (k23_nt_one e run1 (.inr rfl) _) hw1
  obtain ⟨sc2, c2, v2, run2, ht2, hp2, ho2, s2, -, hm2, pd2, hf2⟩ := k23_own_step e run1 hr htx hp1 h4
    (by simp [genAgent, Agent.within])
    (fun _ _ _ hk => by simp [Event.accesses] at hk; rw [hk.2.1]; exact k23_acc_global e _ _ _ _ hsym.2.1)
    (fun s _ _ _ => ⟨_, _, _, Fire.store (l := k23L2 e) (s := s) (genAgent r 0 tx) _ _ _⟩)
  have hW2 : K23WNat c2.mem := k23_wnat_keep hW1 fun q hq =>
    (k23_fire_keep hf2 (fun q hq h => by
      simp [Event.writeCells] at h; rw [h] at hq; exact hq (.inr (by simp))) hq).trans (hm2 q hq)
  -- `DD:70` release
  have h5 := genK23_dd68_last_lt k23N2Plan (k23N2Env e) k23Mem2 (C := 1) (A := 1) (T := 1) hr htx hlt hE
    σA σB c.mem c1.mem c2.mem (z66 := 1) (v := 0) (by norm_num) hw1 (Int32.toInt_lt _)
  have hqW : ¬ QB (BlocksCut.wordOn (view r "barrier_signal" [2]).base 1 r tx) := by
    simp [QB, BlocksCut.wordOn, view]
  obtain ⟨n, hn⟩ := hW2 _ hqW
  obtain ⟨sc3, c3, v3, run3, ht3, hp3, ho3, s3, -, hm3, pd3, hf3⟩ := k23_own_step e run2 hr htx hp2 h5
    (by simp [genAgent, Agent.within])
    (fun _ _ _ hk => by
      simp [BlocksCut.wordRelease, Event.accesses, Bump.accesses] at hk; rw [hk.2.1]
      exact k23_acc_global e _ _ _ _ hsym.2.2)
    (fun s _ _ hms => ⟨_, _, _, Fire.bump (l := k23L2 e) (s := s) (genAgent r 0 tx)
      ⟨.word (BlocksCut.wordOn (view r "barrier_signal" [2]).base 1 r tx), .add, 1, .atomic .sys .release⟩ n
      (fun _ => by simp [Machine.count?, hms _ hqW, hn])⟩)
  have hW3 : K23WNat c3.mem := by
    intro q hq
    by_cases hqe : q = BlocksCut.wordOn (view r "barrier_signal" [2]).base 1 r tx
    · subst hqe
      obtain ⟨old, -, hc⟩ := k23_fire_word_cell hf3
      exact ⟨_, hc⟩
    · rw [Fire.cell_frame hf3 (fun h => hqe (by
          simp only [BlocksCut.wordRelease, Event.writeCells, Set.mem_setOf_eq, Counter.word.injEq] at h
          exact h.symm)), hm3 q hq]
      exact hW2 q hq
  -- `DD:70` arrival
  have h6 := genK23_dd70_arrive_lt k23N2Plan (k23N2Env e) k23Mem2 (E := 2) (C := 1) (A := 1) (T := 1) hr htx hlt
    σA σB c2.mem c3.mem (.integer (Int32.ofInt 1).toInt) (bx0 Bool.true).tail.tail.tail
  obtain ⟨sc4, c4, v4, run4, ht4, hp4, ho4, s4, -, hm4, pd4, hf4⟩ := k23_own_step e run3 hr htx hp3 h6
    (by simp [genAgent, Agent.within])
    (by simp [BlocksCut.half, Event.AccessibleBy, Event.accesses, Bump.accesses, BlocksCut.counter])
    (fun s _ _ _ => ⟨_, _, _, Fire.bump (l := k23L2 e) (s := s) (genAgent r 0 tx) _ _ (fun _ => rfl)⟩)
  refine ⟨sc4, c4, run4, k23_wnat_keep hW3 fun q hq =>
    (k23_fire_keep hf4 (fun q _ => k23_half_noWrite Bool.true 2 q) hq).trans (hm4 q hq), ?_,
    ⟨c2.mem, c3.mem, hp4⟩, fun b hb => ((ho4 b hb).trans (ho3 b hb)).trans ((ho2 b hb).trans (ho1 b hb))⟩
  simp only [ht4, ht3, ht2, ht1]
  simp [Counter.value, List.foldl_append, Event.bump?, BlocksCut.half, BlocksCut.wordRelease, BlocksCut.counter,
    BlocksCut.arrivalMode]
  rfl

/-- CANDIDATE (round 92 C). **Phase C.** From `sigNat (itrBool oneMem)`, under
`K23SymmUsed`, for every list `zs` of distinct CTA 0 threads, a run of `k23L2` takes all 256 CTA 0
threads through `DD:61` (phases A and B) and then each thread of `zs` through its `DD:70`
arrival. The global `barrier_signal` cells are `nat` cells, the rendezvous counter is
`256 + |zs|`, each thread of `zs` with `tx ≥ 2` is ready at its `DD:70` return cursor `q70ge`,
and every other CTA 0 thread is still ready at `q65`. -/
theorem genK23_N2_phaseC (e : Dist.Launch Unit) (hsym : K23SymmUsed e) : ∀ zs : List (Nat × Nat), zs.Nodup →
    (∀ z ∈ zs, z.1 < 2 ∧ z.2 < 128) →
    ∃ sched c, Run (k23L2 e) ((k23L2 e).initial (sigNat (itrBool oneMem))) sched c ∧ K23WNat c.mem ∧
      Counter.value (k23L2 e).initialCount c.trace (BlocksCut.counter 0) = 256 + zs.length ∧
      (∀ z ∈ zs, 2 ≤ z.2 → ∃ σA σB σC, c.pc (genAgent z.1 0 z.2) =
        some (.ready (.ok (q70ge (factFrame 2 2 1 1 1 z.1 z.2 σA none) σB σC)))) ∧
      ∀ x ∈ k23All, x ∉ zs → ∃ σA σB, c.pc (genAgent x.1 0 x.2) =
        some (.ready (.ok (q65 (factFrame 2 2 1 1 1 x.1 x.2 σA none) σB)))
  | [], _, _ => by
    obtain ⟨sched, c, run, htr, hq, -, hm⟩ := genK23_N2_phaseB_all e (sigNat (itrBool oneMem))
    refine ⟨sched, c, run, k23_wnat_keep k23_wnat_sig hm, ?_, fun _ h => absurd h List.not_mem_nil,
      fun x hx _ => hq x.1 x.2 (mem_k23All.1 hx).1 (mem_k23All.1 hx).2⟩
    rw [htr, k23_val_rets, k23_val_arrs, k23L2_init0, k23All_length]; rfl
  | z :: zs, hd, hb => by
    obtain ⟨hz, hd'⟩ := List.nodup_cons.1 hd
    obtain ⟨sched, c, run, hW, hv, hq, hw⟩ := genK23_N2_phaseC e hsym zs hd' (fun y hy => hb y (List.mem_cons_of_mem _ hy))
    obtain ⟨hr, htx⟩ := hb z List.mem_cons_self
    obtain ⟨σA, σB, hpc⟩ := hw z (mem_k23All.2 ⟨hr, htx⟩) hz
    have hne : ∀ y : Nat × Nat, y ≠ z → genAgent y.1 0 y.2 ≠ genAgent z.1 0 z.2 := fun y hy he => by
      obtain ⟨e1, -, e3⟩ := genAgent_inj he
      exact hy (Prod.ext e1 e3)
    have key : ∃ sched' c', Run (k23L2 e) ((k23L2 e).initial (sigNat (itrBool oneMem))) sched' c' ∧ K23WNat c'.mem ∧
        Counter.value (k23L2 e).initialCount c'.trace (BlocksCut.counter 0) =
          Counter.value (k23L2 e).initialCount c.trace (BlocksCut.counter 0) + 1 ∧
        (2 ≤ z.2 → ∃ σA σB σC, c'.pc (genAgent z.1 0 z.2) =
          some (.ready (.ok (q70ge (factFrame 2 2 1 1 1 z.1 z.2 σA none) σB σC)))) ∧
        ∀ b, b ≠ genAgent z.1 0 z.2 → c'.pc b = c.pc b := by
      by_cases hlt : z.2 < 2
      · obtain ⟨sched', c', run', hW', hv', -, ho'⟩ := genK23_N2_cta0_arr70_lt e hsym run hW hr hlt hpc
        exact ⟨sched', c', run', hW', hv', fun h => absurd h (by omega), ho'⟩
      · obtain ⟨sched', c', run', ht', hp', ho', hm'⟩ := genK23_N2_cta0_arr70_ge e run hr htx (by omega) hpc
        exact ⟨sched', c', run', k23_wnat_keep hW hm', by rw [ht', k23_val_snoc_arr70],
          fun _ => ⟨σA, σB, c.mem, hp'⟩, ho'⟩
    obtain ⟨sched', c', run', hW', hv', hp', ho'⟩ := key
    refine ⟨sched', c', run', hW', by rw [hv', hv, List.length_cons]; omega, ?_, ?_⟩
    · intro y hy hy2
      rcases List.mem_cons.1 hy with rfl | hy
      · exact hp' hy2
      · rw [ho' _ (hne y (fun h => hz (h ▸ hy)))]; exact hq y hy hy2
    · intro x hx hxn
      rw [ho' _ (hne x (fun h => hxn (h ▸ List.mem_cons_self)))]
      exact hw x hx (fun h => hxn (List.mem_cons_of_mem _ h))

theorem k23_half70_ret : BlocksCut.half Bool.true 0 (128 * 2) 3 = .wait (BlocksCut.counter 0) .ge 512 .plain := rfl

/-- CANDIDATE (round 92 C). **`tr` is satisfiable on `sigNat (itrBool oneMem)`.** For every base
environment `e` in which `per_rank_buffer`, `per_expert_buffer` and `barrier_signal` are
symmetric (`K23SymmUsed`), there is a run of the `N = 2`
launch on the two-rank launch state `k23Mem2`, from `sigNat (itrBool oneMem)`, whose trace ends
with the `DD:70` return of thread `(0, 0, 2)`. So the premises `run` and `tr` of
`genK23_order70_postStore_N2_sig` (at `σ₀ = k23Mem2`, `r = 0`, `tx = 2`) hold together. -/
theorem genK23_N2_sig_tr_sat (e : Dist.Launch Unit) (hsym : K23SymmUsed e) :
    ∃ sched f, Run (genK23Launch k23N2Plan (k23N2Env e) k23Mem2 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23N2Env e) k23Mem2 2 2 1 1 1).initial (sigNat (itrBool oneMem))) sched f ∧
      ∃ pre : Trace, f.trace = pre ++ (genAgent 0 0 2, BlocksCut.half Bool.true 0 (128 * 2) 3) :: [] := by
  obtain ⟨sched, c, run, -, hv, hq, -⟩ := genK23_N2_phaseC e hsym k23All k23All_nodup (fun x hx => mem_k23All.1 hx)
  obtain ⟨σA, σB, σC, hpc⟩ := hq (0, 2) (mem_k23All.2 ⟨by norm_num, by norm_num⟩) (le_refl 2)
  have h7 := genK23_dd70_return_ge k23N2Plan (k23N2Env e) k23Mem2 (N := 2) (E := 2) (C := 1) (A := 1) (T := 1)
    (r := 0) (tx := 2) (by norm_num) (by norm_num) σA σB σC c.mem
  rw [k23_half70_ret] at h7
  obtain ⟨sched', f, v, run', ht, -, -, -⟩ := k23_own_step e run (r := 0) (tx := 2) (by norm_num) (by norm_num) hpc h7
    (by simp [genAgent, Agent.within])
    (by simp [Event.AccessibleBy, Event.accesses, BlocksCut.counter])
    (fun s hts _ _ => ⟨_, _, _, Fire.wait (l := k23L2 e) (s := s) (genAgent 0 0 2) (BlocksCut.counter 0) .ge 512
      .plain _ rfl (show 512 ≤ Counter.value (k23L2 e).initialCount s.trace (BlocksCut.counter 0) by
        rw [hts, hv, k23All_length])⟩)
  exact ⟨sched', f, run', c.trace, by rw [ht]; rfl⟩

/-! ## Round 93 C: a host-faithful environment

On the host (`DD:140`–`147`) exactly seven tensors are allocated as symmetric buffers:
`per_rank_buffer`, `per_expert_buffer`, `barrier_signal` and the four `channel_*` tensors.
The prefix matrices (`DD:160`–`161`, plain `torch.empty`) and the caller's inputs are plain. -/

/-- Round 93 C. The regions the host allocates as symmetric buffers (`DD:140`–`147`). -/
def k23HostSymmRegions : List VeriTile.Triton.RegionName :=
  [⟨"per_rank_buffer"⟩, ⟨"per_expert_buffer"⟩, ⟨"barrier_signal"⟩, ⟨"channel_start_offset"⟩,
    ⟨"channel_end_offset"⟩, ⟨"channel_head_idx"⟩, ⟨"channel_tail_idx"⟩]

/-- Round 93 C. The host's `symm`: a region is symmetric iff it is one of the seven host
symmetric buffers; every other region is plain. -/
def k23HostSymm (g : VeriTile.Triton.RegionName) : Bool := decide (g ∈ k23HostSymmRegions)

/-- Round 93 C. Under `k23HostSymm`, the prefix matrices and the kernel inputs are plain. -/
theorem k23HostSymm_plain :
    k23HostSymm ⟨"rank_prefix_matrix"⟩ = Bool.false ∧ k23HostSymm ⟨"channel_prefix_matrix"⟩ = Bool.false ∧
      k23HostSymm ⟨"num_tokens_per_rank"⟩ = Bool.false ∧ k23HostSymm ⟨"num_tokens_per_expert"⟩ = Bool.false ∧
      k23HostSymm ⟨"is_token_in_rank"⟩ = Bool.false ∧ k23HostSymm ⟨"moe_recv_counter_mapped"⟩ = Bool.false ∧
      k23HostSymm ⟨"moe_recv_expert_counter_mapped"⟩ = Bool.false := by
  decide

/-- CANDIDATE (round 93 C). **`K23SymmUsed` holds at the host-faithful environment**: every base
environment with its `symm` replaced by `k23HostSymm` (only the seven host symmetric buffers
symmetric, everything else plain) satisfies it. -/
theorem k23HostSymm_used (e : Dist.Launch Unit) : K23SymmUsed {e with symm := k23HostSymm} := by
  have h : k23HostSymm ⟨"per_rank_buffer"⟩ = Bool.true ∧ k23HostSymm ⟨"per_expert_buffer"⟩ = Bool.true ∧
      k23HostSymm ⟨"barrier_signal"⟩ = Bool.true := by decide
  exact h

/-- CANDIDATE (round 93 C). **`tr` is satisfiable on `sigNat (itrBool oneMem)` at the
host-faithful environment.** `genK23_N2_sig_tr_sat` at `{e with symm := k23HostSymm}`. -/
theorem genK23_N2_sig_tr_host (e : Dist.Launch Unit) :
    ∃ sched f, Run (genK23Launch k23N2Plan (k23N2Env {e with symm := k23HostSymm}) k23Mem2 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23N2Env {e with symm := k23HostSymm}) k23Mem2 2 2 1 1 1).initial
          (sigNat (itrBool oneMem))) sched f ∧
      ∃ pre : Trace, f.trace = pre ++ (genAgent 0 0 2, BlocksCut.half Bool.true 0 (128 * 2) 3) :: [] :=
  genK23_N2_sig_tr_sat _ (k23HostSymm_used e)

/-! ## Round 93 C: the six other retirement candidates are vacuous

`genK23_N2_itrOne_tr_falseT` (round 91 C) refutes `run` + `tr` on `itrBool oneMem`. The two
compositions below (`genK23_N2_tr_false` with `genK23_sigFrame_R`) refute them, with no premise, on
`oneMem` and on `zeroMem`, the initial memories of the other six candidates:

- on `oneMem`: `genK23_order70_postStore_N2` (`GeneratedK23Launch.lean`),
  `genK23_order70_postStore_N2_closed` and `genK23_order70_postStore_N2_closedF`
  (`GeneratedK23Closed.lean`);
- on `zeroMem`: `genK23_order70_N2`, `genK23_order70_N2G` and `genK23_order70_N2H`
  (`GeneratedK23LaunchP3.lean`).

Each of the six takes `run` and `tr` in exactly the form refuted here, so its premise set is
unsatisfiable. The candidates themselves are unchanged. -/

/-- Round 93 C. The int32 range holds of `zeroMem` at `N = 2` with `B = 0`. -/
theorem k23N2_zeroRange : K23Range 2 2 1 0 zeroMem := by
  have hc : ∀ p, (zeroMem.cell p).readAs .int = some (0 : Int) := fun p => by simp [zeroMem]
  have h0 : nw 0 = 0 := by decide
  exact ⟨fun _ _ q _ _ _ => ⟨0, hc q, by rw [h0]; norm_num, by rw [h0]; norm_num⟩,
    fun q _ => ⟨0, hc q, by rw [h0]; norm_num, by rw [h0]; norm_num⟩, by norm_num, by norm_num⟩

/-- CANDIDATE (round 93 C). **No `DD:70` return from `oneMem`, with no premise**: no run of the
`N = 2` launch from `oneMem` has a CTA 0 `DD:70` return in its trace. -/
theorem genK23_N2_oneMem_tr_falseT (e : Dist.Launch Unit) (σ₀ : DistState)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
      ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial oneMem) sched f)
    {r tx : Nat} (hr : r < 2) {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * 2) 3) :: post) : False :=
  genK23_N2_tr_false e σ₀ k23N2_oneRange.1 rfl
    (genK23_sigFrame_R _ _ σ₀ k23N2_hN k23N2_sizes (k23Plan_sat 2 1 1) (le_refl 2) (k23N2_roster_sat e σ₀)
      k23N2_oneRange.1) run hr tr

/-- CANDIDATE (round 93 C). **No `DD:70` return from `zeroMem`, with no premise**: no run of the
`N = 2` launch from `zeroMem` has a CTA 0 `DD:70` return in its trace. -/
theorem genK23_N2_zeroMem_tr_falseT (e : Dist.Launch Unit) (σ₀ : DistState)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
      ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched f)
    {r tx : Nat} (hr : r < 2) {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * 2) 3) :: post) : False :=
  genK23_N2_tr_false e σ₀ k23N2_zeroRange rfl
    (genK23_sigFrame_R _ _ σ₀ k23N2_hN k23N2_sizes (k23Plan_sat 2 1 1) (le_refl 2) (k23N2_roster_sat e σ₀)
      k23N2_zeroRange) run hr tr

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
#axiomsClean qb_region
#axiomsClean genK23_segQB
#axiomsClean k23_seg_frame
#axiomsClean k23_own_step
#axiomsClean k23_half_noWrite
#axiomsClean k23_fire_keep
#axiomsClean genK23_N2_cta0_arrive61F
#axiomsClean genK23_N2_phaseA
#axiomsClean k23_half61_ret
#axiomsClean k23L2_init0
#axiomsClean genK23_N2_cta0_return61
#axiomsClean genK23_N2_phaseB
#axiomsClean genK23_N2_phaseB_all
#axiomsClean k23_wnat_sig
#axiomsClean k23_wnat_keep
#axiomsClean k23_nt_one
#axiomsClean k23_val_snoc_word
#axiomsClean k23_val_snoc_arr70
#axiomsClean genK23_N2_cta0_arr70_ge
#axiomsClean k23_acc_global
#axiomsClean genK23_N2_cta0_arr70_lt
#axiomsClean genK23_N2_phaseC
#axiomsClean k23_half70_ret
#axiomsClean genK23_N2_sig_tr_sat
#axiomsClean k23HostSymm_plain
#axiomsClean k23HostSymm_used
#axiomsClean genK23_N2_sig_tr_host
#axiomsClean k23N2_zeroRange
#axiomsClean genK23_N2_oneMem_tr_falseT
#axiomsClean genK23_N2_zeroMem_tr_falseT
#print axioms genK23_N2_start_okC
#print axioms genK23_N2_phaseB_all
#print axioms genK23_N2_sig_tr_sat
#print axioms genK23_N2_sig_tr_host
#print axioms genK23_N2_oneMem_tr_falseT
#print axioms genK23_N2_zeroMem_tr_falseT

end VeriTile.Bench.DeepEP.GeneratedK23
