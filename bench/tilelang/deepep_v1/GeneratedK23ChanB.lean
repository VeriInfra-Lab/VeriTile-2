import bench.tilelang.deepep_v1.GeneratedK23Chan

/-! # #2597 K23, round 87: the channel loop at the real frame of a CTA `bx ≥ 1` thread

UNSIGNED, CANDIDATE, NO CLAIM. It states no ledger result, changes no signed statement and no
frozen definition.

Round 86 proved `chanLoopW_run` on any frame with `ChanFrame` and three state premises. This module
computes the frame a CTA `bx ≥ 1` thread reaches before `DD:102` and discharges what the walk proves.

- `preLaneB`, `factFrameB`, `dstFrameB`: the CTA `bx` analogues of `factFrame`, before `DD:57`,
  after `DD:57`, and after the `dst_rank = bx - 1` assignment. `genK23_preB_run` runs the start
  prefix `k23PreS` (`occ0`, the launch facts, `DD:56`, `DD:57`) from the start names to `factFrameB`;
  `dst_stepB` runs the `dst_rank` step.
- `chanFrameB`: `ChanFrame` holds at `dstFrameB`, with `w = tx / 32`, `l = tx % 32`, `d = bx - 1`.
- `genK23_startB_walk`: the walk of a CTA `bx ≥ 1` start cursor is the channel loop's `stmtFx` run
  from `dstFrameB`, followed by the `DD:114` check.
- `genK23_chanLoopB_run`, `genK23_startB_walkChan`: the channel loop runs from `dstFrameB`.

The three state premises of `chanLoopW_run`:
- the site-0 counter is discharged: the start segment's `occ0` stores `0` (`occWB`), and
  `0 + C < 2^31` follows from the size premise;
- `is_token_in_rank[j, bx - 1]` (`j < T`) holds a boolean: an input premise on the memory at the
  thread's first step, the dtype of the input tensor (no K23 statement writes it);
- every exchange cell `#warp_exchange[0, k]` of the thread with `k < WarpShuffle.occurrenceBound` holds an integer: an input premise on that
  memory. This is only the int32 typing of the DL-158 exchange cells read by the `DD:111` warp
  reduction (`WarpShuffle`); any memory that realises `WarpShuffle.Faithful` has it, but `hx` does
  not fix the values and is not stated through `Faithful`. Nothing in the thread writes them.

Not proved here: the `DD:114` check (the block barrier cut of the walk's leaf).
-/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale

/-- Round 87. The memory after `occ0` in CTA `bx`: the site-0 counter of thread `tx` is `0`. -/
def occWB (r bx tx : Nat) (σ : DistState) : DistState :=
  σ.putCell (occA r bx tx) (VeriTile.Triton.MemCell.of .int 0)

/-- Round 87. The start names of thread `tx` of CTA `bx` (`toExecFrame`, as `names0` for `bx = 0`). -/
def namesB (N E C T r bx : Nat) : List (Name × Expr.Scalar) :=
  [(`bx, .integer (Int.ofNat bx))] ++ tensors N E C T r

theorem lookup_occB (r bx tx : Nat) (ns : List (Name × Expr.Scalar)) :
    (wxs r bx tx ++ ns).lookup WarpShuffle.occurrenceName = some (.region ⟨⟨.«local» ⟨r, [bx]⟩ tx,
      ⟨"#warp_occurrence"⟩, 0⟩, Expr.denseAxes [1], .int, Bool.false⟩) := rfl

open private assign lookupView narrow from VeriTile.TileLang.DSL.Expr in
/-- Round 87. `occ0_step` for CTA `bx`. -/
theorem occ0_stepB (r bx tx : Nat) (σ : DistState) (ns : List (Name × Expr.Scalar)) (fx : List Name)
    (fl : Option Expr.Floats) :
    Expr.step ⟨σ, wxs r bx tx ++ ns, fx, fl⟩ occ0 = .ok ⟨occWB r bx tx σ, wxs r bx tx ++ ns, fx, fl⟩ := by
  simp only [Expr.step, occ0, eval_zero, bind, Except.bind]
  unfold assign
  simp only [lookupView, lookup_occB, subs_zero]
  rfl

/-- Round 87. The frame of thread `tx` of CTA `bx` after `occ0`, the launch facts and `DD:56`. -/
def preLaneB (N E C A T r bx tx : Nat) (σ : DistState) (fl : Option Expr.Floats) : Expr.Frame :=
  ⟨occWB r bx tx σ, [(`tx, .integer (tx : Int)),
    (BlocksCut.countName `barrier_signal, .integer ((128 * N : Nat) : Int)),
    (BlocksCut.keyName `barrier_signal, .integer ((0 : Nat) : Int)),
    (MemCut.deepEPName, .boolean Bool.true), (MemCut.ranksName, .integer (N : Int)),
    (SyncCut.threadsName, .integer ((128 : Nat) : Int)), (`rank, .integer (r : Int)),
    (`num_tokens, .integer (T : Int)), (`num_warps, .integer ((128 / 32 : Nat) : Int)),
    (`num_local_experts, .integer ((E / N : Nat) : Int)), (`threads, .integer ((128 : Nat) : Int)),
    (`expert_alignment, .integer (A : Int)), (`num_channels, .integer (C : Int)),
    (`num_experts, .integer (E : Int)), (`num_ranks, .integer (N : Int))] ++ wxs r bx tx ++ namesB N E C T r bx,
    (wxs r bx tx).map Prod.fst ++ fixed0 N E C T r, fl⟩

/-- Round 87. **The CTA `bx` analogue of `factFrame`**: `preLaneB` after `DD:57`. -/
def factFrameB (N E C A T r bx tx : Nat) (σ : DistState) (fl : Option Expr.Floats) : Expr.Frame :=
  {preLaneB N E C A T r bx tx σ fl with names := (`warp_id, .integer ((tx / 32 : Nat) : Int)) ::
    (`lane_id, .integer ((tx % 32 : Nat) : Int)) :: (preLaneB N E C A T r bx tx σ fl).names}

/-- Round 87. `factFrameB` after `dst_rank = bx - 1`: the frame before `DD:102`. -/
def dstFrameB (N E C A T r bx tx : Nat) (σ : DistState) (fl : Option Expr.Floats) : Expr.Frame :=
  {factFrameB N E C A T r bx tx σ fl with names := (`dst_rank, .integer ((bx - 1 : Nat) : Int)) ::
    (factFrameB N E C A T r bx tx σ fl).names}

/-- CANDIDATE (round 87). **The launch facts run in CTA `bx`** (`genK23_facts_run` without
`DD:57`). -/
theorem genK23_facts_runB {ctx : Worker} {lib : Ops.Library} {N E C A T r bx tx : Nat}
    (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (σ : DistState) (fl : Option Expr.Floats) :
    (stmtsFx ctx ((occ0 :: factsL N E C A T r) ++ [tidL tx]) lib).run
      ⟨σ, wxs r bx tx ++ namesB N E C T r bx, (wxs r bx tx).map Prod.fst ++ fixed0 N E C T r, fl⟩ =
        .ok (preLaneB N E C A T r bx tx σ fl) := by
  rw [show (occ0 :: factsL N E C A T r) ++ [tidL tx] = [occ0] ++ (factsL N E C A T r ++ [tidL tx]) from rfl,
    stmtsFx_run_append]
  have h0 : (stmtsFx ctx [occ0] lib).run
      ⟨σ, wxs r bx tx ++ namesB N E C T r bx, (wxs r bx tx).map Prod.fst ++ fixed0 N E C T r, fl⟩ =
        .ok ⟨occWB r bx tx σ, wxs r bx tx ++ namesB N E C T r bx, (wxs r bx tx).map Prod.fst ++ fixed0 N E C T r, fl⟩ := by
    show (Expr.step _ occ0 >>= fun f => Except.ok f) = _
    rw [occ0_stepB]
    rfl
  rw [h0, ok_bind']
  obtain ⟨hN0, h128, hE, hC, hA, hT⟩ := hS
  rw [stmtsFx_foldlM `«#k23none» _ _ rfl]
  simp only [factsL, factoryFacts, SyncCut.declareThreads, MemCut.declareRanks, MemCut.declareDeepEP,
    BlocksCut.declare, tidL, List.cons_append, List.nil_append, List.foldlM_cons]
  repeat (first
    | (rw [step_lit]; simp only [ok_bind'])
    | (rw [step_bool]; simp only [ok_bind'])
    | (rw [step_div_ii (i := E) (j := N)]; simp only [ok_bind'])
    | (rw [step_div_il (i := 128) (j := 32)]; simp only [ok_bind']))
  all_goals (try first | rfl | decide | omega)

/-- Round 87. `DD:57` from `preLaneB` (`pin_lanes`, `k23ScalarPin`). -/
theorem lanes_runB {ctx : Worker} {lib : Ops.Library} {N E C A T r bx tx : Nat} (htx : tx < 128)
    (σ : DistState) (fl : Option Expr.Floats) :
    (stmtFx ctx lanes lib).run (preLaneB N E C A T r bx tx σ fl) = .ok (factFrameB N E C A T r bx tx σ fl) := by
  rw [pin_lanes k23ScalarPin ctx lib (t := tx) rfl (by omega)]
  show (Expr.step _ (laneA tx) >>= fun g1 => Expr.step g1 (laneB tx) >>= fun g2 => Except.ok g2) = _
  rw [laneA, step_lit (by omega) (by rfl) (by rfl), ok_bind', laneB, step_lit (by omega) (by rfl) (by rfl)]
  rfl

/-- CANDIDATE (round 87). **The start prefix of a CTA `bx` thread runs to `factFrameB`.** -/
theorem genK23_preB_run {ctx : Worker} {lib : Ops.Library} {N E C A T r bx tx : Nat}
    (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (σ : DistState) (fl : Option Expr.Floats) :
    (stmtsFx ctx (k23PreS N E C A T r tx) lib).run
      ⟨σ, wxs r bx tx ++ namesB N E C T r bx, (wxs r bx tx).map Prod.fst ++ fixed0 N E C T r, fl⟩ =
        .ok (factFrameB N E C A T r bx tx σ fl) := by
  have e : k23PreS N E C A T r tx = ((occ0 :: factsL N E C A T r) ++ [tidL tx]) ++ [lanes] := by
    simp [k23PreS, factsL, k23F1, k23F2, rankL]
  rw [e, stmtsFx_run_append, genK23_facts_runB hS hr htx σ fl, ok_bind']
  show ((stmtFx ctx lanes lib).run _ >>= fun f => Except.ok f) = _
  rw [lanes_runB htx σ fl]
  rfl

/-- CANDIDATE (round 87). **The `dst_rank` step of a CTA `bx ≥ 1` thread.** -/
theorem dst_stepB {ctx : Worker} {lib : Ops.Library} {N E C A T r bx tx : Nat} (h1 : 1 ≤ bx)
    (hb : bx < 2^31) (σ : DistState) (fl : Option Expr.Floats) :
    (stmtFx ctx (.assign (.variable `dst_rank) (.binary .sub (.ident `bx) (.integer 1))) lib).run
      (factFrameB N E C A T r bx tx σ fl) = .ok (dstFrameB N E C A T r bx tx σ fl) := by
  have hv : Expr.eval (factFrameB N E C A T r bx tx σ fl) (.binary .sub (.ident `bx) (.integer 1)) =
      .ok (.integer ((bx - 1 : Nat) : Int)) := by
    rw [Expr.eval, eval_ident (v := .integer (bx : Int)) (by rfl), eval_int (n := 1) (by norm_num)]
    · rw [show ((bx - 1 : Nat) : Int) = (bx : Int) - 1 by omega]
      exact binary_sub (fl := (factFrameB N E C A T r bx tx σ fl).floats) (by omega) (by omega)
    all_goals (intro h; cases h)
  exact step_var_nat hv (by rfl) (by rfl)

/-- CANDIDATE (round 87). **`ChanFrame` at the frame before `DD:102`** of thread `tx` of CTA `bx`. -/
theorem chanFrameB (N E C A T r bx tx : Nat) (σ : DistState) (fl : Option Expr.Floats) :
    ChanFrame (dstFrameB N E C A T r bx tx σ fl) N C T r bx tx (tx / 32) (tx % 32) (bx - 1) where
  warp := rfl
  chans := rfl
  warps := rfl
  toks := rfl
  lane := rfl
  dst := rfl
  itr := rfl
  cpm := rfl
  ex := rfl
  oc := rfl
  fxc := of_decide_eq_false rfl
  fxi := of_decide_eq_false rfl
  fxq := of_decide_eq_false rfl
  fxs := of_decide_eq_false rfl
  fxe := of_decide_eq_false rfl
  frq := rfl
  frs := rfl
  fre := rfl

/-- CANDIDATE (round 87). **The channel loop runs from `dstFrameB`** under the size premise
`T + C + 32 < 2^31` and the two input premises on the memory `σ` at the thread's first step:
`is_token_in_rank[j, bx - 1]` holds a boolean for `j < T`, and every exchange cell of the thread
at an occurrence `k < WarpShuffle.occurrenceBound` holds an integer. The site-0 counter premise is discharged (`occWB`). -/
theorem genK23_chanLoopB_run {lib : Ops.Library} {N E C A T r bx tx : Nat} (hTC : T + C + 32 < 2^31)
    (h1 : 1 ≤ bx) (hbx : bx < N + 1) {σ : DistState} {fl : Option Expr.Floats}
    (hb : ∀ j < T, ∃ b, (σ.cell (itrAddr N r j (bx - 1))).readAs .bool = some b)
    (hx : ∀ k < WarpShuffle.occurrenceBound, ∃ z, (σ.cell (exA r bx tx k)).readAs .int = some z) :
    ∃ m', (stmtFx (genArgs N E C T r bx tx).worker (chanLoopW tx) lib).run (dstFrameB N E C A T r bx tx σ fl) =
      .ok {dstFrameB N E C A T r bx tx σ fl with memory := m'} :=
  chanLoopW_run (o := 0) (chanFrameB N E C A T r bx tx σ fl) hTC (by omega) (Nat.mod_lt _ (by norm_num))
    (fun j hj => by
      obtain ⟨b, hb'⟩ := hb j hj
      refine ⟨b, ?_⟩
      rw [show (dstFrameB N E C A T r bx tx σ fl).memory = occWB r bx tx σ from rfl, occWB,
        DistState.cell_putCell_ne _ (by simp [itrAddr, occA])]
      exact hb')
    (fun k hk => by
      obtain ⟨z, hz⟩ := hx k hk
      refine ⟨z, ?_⟩
      rw [show (dstFrameB N E C A T r bx tx σ fl).memory = occWB r bx tx σ from rfl, occWB,
        DistState.cell_putCell_ne _ (by simp [exA, occA])]
      exact hz)
    (by rw [show (dstFrameB N E C A T r bx tx σ fl).memory = occWB r bx tx σ from rfl, occWB,
      DistState.cell_putCell]; rfl)
    (by omega)

/-! ## The walk of a CTA `bx ≥ 1` start cursor -/

/-- Round 87. A plain top statement is one `stmtFx` step of main's walk (`walkS_plain_run` forward). -/
theorem walkS_plainEq {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit} {lib : Ops.Library} {s : Statement}
    {after : List Statement} {K : Walk} (h : plainTop signals s = Bool.true) :
    Unroll.walkS ctx signals chk s after K lib = .seq (stmtFx ctx s lib) K := by
  simp only [plainTop, Bool.and_eq_true, Bool.not_eq_true', Option.isNone_iff_eq_none] at h
  cases s
  case branch => simp at h
  all_goals
    simp only [Unroll.walkS, Unroll.plain, h.1.1, dynamicCells_none_of h.1.2, h.1.2,
      Bool.false_eq_true, if_false]

/-- Round 87. A walk over a plain prefix runs the prefix, then walks on (`walkL_plain_run`
forward). -/
theorem walkL_plainEq {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit} {lib : Ops.Library} :
    ∀ (l after : List Statement) (K : Walk) (f : Expr.Frame), l.all (plainTop signals) = Bool.true →
      (Unroll.walkL ctx signals chk l after K lib).run f = (stmtsFx ctx l lib).run f >>= K.run
  | [], after, K, f, _ => rfl
  | s :: ss, after, K, f, hl => by
    simp only [List.all_cons, Bool.and_eq_true] at hl
    simp only [Unroll.walkL]
    rw [walkS_plainEq hl.1]
    show (stmtFx ctx s lib).run f >>= (Unroll.walkL ctx signals chk ss after K lib).run =
      ((stmtFx ctx s lib).run f >>= (stmtsFx ctx ss lib).run) >>= K.run
    cases (stmtFx ctx s lib).run f with
    | error e => rfl
    | ok g => exact walkL_plainEq ss after K g hl.2

/-- CANDIDATE (round 87). **The walk of a CTA `bx ≥ 1` start cursor, computed**: it runs the start
prefix to `factFrameB` (`genK23_preB_run`), takes the `bx ≠ 0` arm (`eval_bx0_false`), runs
`dst_rank = bx - 1` to `dstFrameB` (`dst_stepB`), runs the channel loop `DD:102`–`DD:113` as one
`stmtFx` step from there, and ends at the `DD:114` leaf with its check. -/
theorem genK23_startB_walk (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) {r bx tx : Nat} (hr : r < N)
    (h1 : 1 ≤ bx) (hbx : bx < N + 1) (htx : tx < 128) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p)) (σ : DistState) :
    (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) =
      (stmtFx (genArgs N E C T r bx tx).worker (chanLoopW tx) (genLib plan N E C T r bx tx)).run
        (dstFrameB N E C A T r bx tx σ none) >>=
        (Walk.leaf (Unroll.check (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
          (sync :: (bxRestW tx).drop 3 ++ ([] ++ []))) (sync :: (bxRestW tx).drop 3 ++ ([] ++ []))).run := by
  obtain ⟨fr0, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx hs
  have hfr := toExecFrame_eq hf
  subst hfr
  unfold Unroll.walk
  split
  swap
  · rename_i hc
    exact absurd (k23Start_code N E C A T r tx) hc
  show (Unroll.walkL _ [] _ (((occ0 :: factsL N E C A T r) ++ [tidL tx]) ++ lanes :: [k23BrW tx]) [] _ _).run
    ⟨σ, wxs r bx tx ++ namesB N E C T r bx, (wxs r bx tx).map Prod.fst ++ fixed0 N E C T r, none⟩ = _
  rw [k23Pre_eq, walkL_appendU, walkL_plainEq _ _ _ _ (k23Pre_plain N E C A T r tx)]
  rw [show k23F1 N E C A T ++ ([rankL r] ++ (k23F2 N ++ ([tidL tx] ++ [lanes]))) = k23PreS N E C A T r tx from rfl,
    genK23_preB_run hS hr htx σ none, ok_bind']
  rw [show k23BrW tx = .branch (.binary .eq (.ident `bx) (.integer 0)) (bx0 Bool.true) (bxRestW tx) from rfl]
  simp only [Unroll.walkL, Unroll.walkS]
  have hb0 : Macro.anyNestedList (Unroll.stop []) (bx0 Bool.true) = Bool.true := by decide +kernel
  rw [if_neg (by simp [Unroll.stop, Cursor.site, Unroll.unitHead?]), if_pos (by rw [hb0]; rfl)]
  show (Expr.eval _ _ >>= _) = _
  rw [eval_bx0_false (bx := bx) (f := factFrameB N E C A T r bx tx σ none) (by omega) (by rfl), ok_bind']
  show (Unroll.walkL _ [] _ (bxRestW tx) _ _ _).run (factFrameB N E C A T r bx tx σ none) = _
  rw [walkL_bxRestW]
  show (stmtFx _ _ _).run _ >>= _ = _
  rw [dst_stepB h1 (by have := hS.2.1; omega) σ none, ok_bind']
  rfl

/-- CANDIDATE (round 87). **A CTA `bx ≥ 1` start walk runs the channel loop and reaches the
`DD:114` leaf**, under the size premise and the two input premises of `genK23_chanLoopB_run`: the
walk is the `DD:114` check on `dstFrameB` with the memory the loop leaves. -/
theorem genK23_startB_walkChan (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hTC : T + C + 32 < 2^31)
    {r bx tx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1) (htx : tx < 128) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p)) {σ : DistState}
    (hb : ∀ j < T, ∃ b, (σ.cell (itrAddr N r j (bx - 1))).readAs .bool = some b)
    (hx : ∀ k, ∃ z, (σ.cell (exA r bx tx k)).readAs .int = some z) :
    ∃ m', (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) =
      (Walk.leaf (Unroll.check (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
          (sync :: (bxRestW tx).drop 3 ++ ([] ++ []))) (sync :: (bxRestW tx).drop 3 ++ ([] ++ []))).run
        {dstFrameB N E C A T r bx tx σ none with memory := m'} := by
  obtain ⟨m', hm⟩ := genK23_chanLoopB_run (lib := genLib plan N E C T r bx tx) (fl := none) hTC h1 hbx hb (fun k _ => hx k)
  exact ⟨m', by rw [genK23_startB_walk plan env σ₀ hN hS hr h1 hbx htx hs σ, hm, ok_bind']⟩

#axiomsClean lookup_occB
#axiomsClean occ0_stepB
#axiomsClean genK23_facts_runB
#axiomsClean lanes_runB
#axiomsClean genK23_preB_run
#axiomsClean dst_stepB
#axiomsClean chanFrameB
#axiomsClean genK23_chanLoopB_run
#axiomsClean walkS_plainEq
#axiomsClean walkL_plainEq
#axiomsClean genK23_startB_walk
#axiomsClean genK23_startB_walkChan
#print axioms genK23_chanLoopB_run
#print axioms genK23_startB_walk
#print axioms genK23_startB_walkChan

/-! ## Where the `is_token_in_rank` booleans come from (review note on rounds 85–86)

The generated launch starts from the memory `σ` of the run; nothing in the kernel writes
`is_token_in_rank`. Its view in `tensors` has dtype `.bool` (`GeneratedK23LaunchP1`), and the
reader `Expr.read` throws "buffer cell is not boolean" on any cell that does not hold a `.bool`.
So `hb` is the input condition "the `is_token_in_rank` cells hold the tensor's declared `bool`
dtype". An int restatement would not help: on int cells the `DD:110` read errors. `zeroMem` and
`oneMem` fail `hb` (`zeroMem_itr_not_bool`, `oneMem_itr_not_bool`); `itrBool σ` satisfies it and
keeps every other cell of `σ` (`itrBool_hb`, `itrBool_ne`, `itrBool_oneMem_hx`). -/

/-- Round 87. The memory `σ` with every `is_token_in_rank` cell set to the boolean `true`. -/
def itrBool (σ : DistState) : DistState :=
  {σ with cell := fun a => if a.region = ⟨"is_token_in_rank"⟩ then VeriTile.Triton.MemCell.of .bool Bool.true
    else σ.cell a}

/-- Round 87. At `zeroMem` no `is_token_in_rank` cell is a boolean: `hb` fails there. -/
theorem zeroMem_itr_not_bool (N r j d : Nat) : (zeroMem.cell (itrAddr N r j d)).readAs .bool = none := rfl

/-- Round 87. At `oneMem` no `is_token_in_rank` cell is a boolean: `hb` fails there. -/
theorem oneMem_itr_not_bool (N r j d : Nat) : (oneMem.cell (itrAddr N r j d)).readAs .bool = none := rfl

/-- Round 87. `itrBool σ` satisfies the boolean premise `hb` of `genK23_chanLoopB_run`. -/
theorem itrBool_hb (σ : DistState) (N r T d : Nat) :
    ∀ j < T, ∃ b, ((itrBool σ).cell (itrAddr N r j d)).readAs .bool = some b :=
  fun _ _ => ⟨Bool.true, by simp [itrBool, itrAddr]⟩

/-- Round 87. `itrBool` changes no cell outside `is_token_in_rank`. -/
theorem itrBool_ne (σ : DistState) {a : Addr} (h : a.region ≠ ⟨"is_token_in_rank"⟩) :
    (itrBool σ).cell a = σ.cell a := by simp [itrBool, h]

/-- Round 87. `itrBool oneMem` also satisfies the exchange premise `hx`, so both input premises of
`genK23_startB_walkChan` hold together at one memory. -/
theorem itrBool_oneMem_hx (r bx tx : Nat) :
    ∀ k, ∃ z, ((itrBool oneMem).cell (exA r bx tx k)).readAs .int = some z :=
  fun k => ⟨1, by rw [itrBool_ne _ (by simp [exA])]; rfl⟩

#axiomsClean zeroMem_itr_not_bool
#axiomsClean oneMem_itr_not_bool
#axiomsClean itrBool_hb
#axiomsClean itrBool_ne
#axiomsClean itrBool_oneMem_hx

end VeriTile.Bench.DeepEP.GeneratedK23
