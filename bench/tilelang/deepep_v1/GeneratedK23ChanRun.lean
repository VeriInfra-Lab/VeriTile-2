import bench.tilelang.deepep_v1.GeneratedK23Final

/-! # #2597 K23, round 92H: the `DD:111` operands of the run, and `K23Q2SumRun`

UNSIGNED, CANDIDATE, NO CLAIM. Every declaration here is new, and every name starts with `genK23R_`,
`k23R` or `K23R`, apart from `K23Q2SumRun`. No earlier statement, signed text, frozen definition,
ledger value or limits state changes. A new module on `-90M`; the `bench.tilelang.deepep_v1.+` glob
picks it up.

**Why.** Round 91H's premise `K23Q2Sum N C T σI` defines the `DD:111` operands, `k23Q2Op … σI`,
from the initial memory `σI`. `genK23Q2_iterC_operand` and `genK23Q2_lane_run` show what one
iteration computes at a given memory, but they are not in the dependency of `genK23F_post` /
`genK23F_implementsAll`. So `K23Q2Sum` assumed that the lanes' `DD:104`–`DD:110` loops compute their
counts from `σI` in every run. This module proves that and states DL-172 on the run's operands.

**Step 1, the run-level link** (`genK23R_runOp`). In every run from `σI`, the operand of lane
`tx < 128` of CTA `(s, d + 1)` at each occurrence `k` of its first segment is
`k23Q2Op N C T σI s d tx 0 k`.
- The operand of a segment run at memory `μ` is `k23ROpAt … μ k`. It is defined from the code:
  `cnt[0]` after `k` channel-loop iterations (`k23RIter`) and `DD:103`–`DD:110` of iteration `k`.
  `genK23R_walk` shows the start segment's walk is `k23RIter` over all iterations, then the
  `DD:114` leaf. `genK23R_iter_succ` splits iteration `k` at `DD:111`.
- `genK23R_opAt`: if `μ` holds `σI`'s `is_token_in_rank` cells, then `k23ROpAt … μ k = k23Q2Op … σI`.
  The proof runs `iterC_step` (`genK23R_iter`) and then `genK23Q2_iterC_operand`.
- `genK23R_itr_run` (from `genK23_step_itrB`): every configuration of a run holds `σI`'s
  `is_token_in_rank` cells.
- `genK23R_loc_first` (from `genK23_step_loc`): before a thread's first segment, its exchange
  cells hold their `σI` values. These cells give the `hx` that the earlier iterations need.
- `K23RSegAt`: a thread's first segment occurs in a run at memory `μ`. This is a step of the
  thread, at a reached configuration, from its `.ok` start cursor, with no segment before it.
  No new premise is needed.

**Step 2, the premise** `K23Q2SumRun plan env σ₀ N E C A T σI`. For every run from `σI`, it is
DL-172 `SumUniform` at site `0` of every CTA `(s, d + 1)`, with:
- the operands `k23ROpAt … (μ t)` of the lanes' first segments in that run;
- the exchange cells `k23Q2Cell C (μ t)` at those segments' memories.
`genK23R_sum` derives `K23Q2Sum` from it, using round 90F's phase-A run (`genK23G_phaseA`), in which
every CTA `bx ≥ 1` thread runs its first segment, together with `genK23R_depart`/`genK23R_other`.
`genK23R_sumRun_of` is the converse.

**Step 3, the twins.** `genK23R_post` and `genK23R_implementsAll` are `genK23F_post` and
`genK23F_implementsAll` with `hsu : K23Q2SumRun …` in place of `hsu : K23Q2Sum …`; every other
premise is unchanged. `genK23R_witness`: at 92M's `N = 2` witness, `K23Q2SumRun` holds and
`genK23R_post` applies.
-/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap
open VeriTile.Bench.TileScaleDeepEPV1 VeriTile.Bench.TileScaleDeepEPV1Combine

/-! ## 1. Run-level frames -/

/-- Round 92H. A step of a choice other than `a` keeps `a`'s cursor and its segment count. -/
theorem genK23R_other {P : Type} {l : Launch P} {u v : Config P} {ch : Choice} (st : step l u ch v)
    {a : Agent} (hc : ch ≠ .agent a) : v.pc a = u.pc a ∧ segN a v.history = segN a u.history := by
  cases st with
  | @segment b pc seg mem atPC code owner access success =>
    have ea : b ≠ a := fun e => hc (e ▸ rfl)
    exact ⟨Function.update_of_ne (Ne.symm ea) _ _,
      segN_append_nonseg (fun o ho => by simp at ho; subst ho; simp [isSegOf, ea])⟩
  | @fire b h t k final values atPC owned events =>
    have ea : b ≠ a := fun e => hc (e ▸ rfl)
    refine ⟨Function.update_of_ne (Ne.symm ea) _ _, ?_⟩
    show segN a final.history = _
    rw [fireGroup_history events, segN_append_nonseg (fun o ho => by obtain ⟨x, -, rfl⟩ := List.mem_map.1 ho; rfl)]
  | deliver outstanding =>
    exact ⟨rfl, segN_append_nonseg (fun o ho => by simp at ho; subst ho; rfl)⟩

/-- Round 92H. A run in which `Q` holds at the start and fails at the end has a first step that
breaks `Q`. -/
theorem genK23R_depart {P : Type} {l : Launch P} (Q : Config P → Prop) :
    ∀ {s : Config P} {sched : Schedule} {f : Config P}, Run l s sched f → Q s → ¬ Q f →
      ∃ s1 s2 u c v, sched = s1 ++ c :: s2 ∧ Run l s s1 u ∧ Q u ∧ step l u c v ∧ ¬ Q v ∧ Run l v s2 f := by
  intro s sched f run
  induction run with
  | nil => exact fun h h' => absurd h h'
  | @cons s t u c cs st rest ih =>
    intro hs hf
    by_cases ht : Q t
    · obtain ⟨s1, s2, u', c', v, rfl, r1, hu, st', hv, r2⟩ := ih ht hf
      exact ⟨c :: s1, s2, u', c', v, rfl, .cons st r1, hu, st', hv, r2⟩
    · exact ⟨[], cs, s, c, t, rfl, .nil _, hs, st, ht, rest⟩

section Run
variable (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)

/-- CANDIDATE (round 92H). **No run changes an `is_token_in_rank` cell**: at every configuration a
run from `σ` reaches, each cell `is_token_in_rank[j, d]` of rank `r` holds its value in `σ`
(`genK23_step_itrB` at every step). -/
theorem genK23R_itr_run {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) {σ : DistState}
    {sched : Schedule} {u : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched u)
    (r j d : Nat) : u.mem.cell (itrAddr N r j d) = σ.cell (itrAddr N r j d) := by
  have H : ∀ {s ys f}, Run (genK23Launch plan env σ₀ N E C A T) s ys f → ∀ xs,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s →
      s.mem.cell (itrAddr N r j d) = σ.cell (itrAddr N r j d) →
      f.mem.cell (itrAddr N r j d) = σ.cell (itrAddr N r j d) := by
    intro s ys f run
    induction run with
    | nil => exact fun _ _ h => h
    | cons st _ ih =>
      intro xs r0 h
      exact ih (xs ++ [_]) (k23Run_snoc r0 st) ((genK23_step_itrB plan env σ₀ hN hS r0 st r j d).trans h)
  exact H run [] (.nil _) rfl

/-- CANDIDATE (round 92H). **Before its first segment a thread's local cells hold their initial
values**: at every configuration a run from `σ` reaches where thread `(r, bx, tx)` has run no
segment, each exchange cell `#warp_exchange[0, k]` of the thread holds its value in `σ`. Other
agents' steps keep the cell (`genK23_step_loc`); the thread's own step from its start is a segment
(a fire needs a waiting cursor), after which its segment count is positive. -/
theorem genK23R_loc_first {N E C A T : Nat} (hN : N < int32Limit) {σ : DistState}
    {sched : Schedule} {u : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched u)
    {r bx tx : Nat} (h0 : segN (genAgent r bx tx) u.history = 0) (k : Nat) :
    u.mem.cell (exA r bx tx k) = σ.cell (exA r bx tx k) := by
  have H : ∀ {s ys f}, Run (genK23Launch plan env σ₀ N E C A T) s ys f → ∀ xs,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s →
      ((s.pc (genAgent r bx tx) = ((genK23Launch plan env σ₀ N E C A T).initial σ).pc (genAgent r bx tx) ∧
          s.mem.cell (exA r bx tx k) = σ.cell (exA r bx tx k)) ∨ 0 < segN (genAgent r bx tx) s.history) →
      ((f.pc (genAgent r bx tx) = ((genK23Launch plan env σ₀ N E C A T).initial σ).pc (genAgent r bx tx) ∧
          f.mem.cell (exA r bx tx k) = σ.cell (exA r bx tx k)) ∨ 0 < segN (genAgent r bx tx) f.history) := by
    intro s ys f run
    induction run with
    | nil => exact fun _ _ h => h
    | @cons s t _ ch _ st _ ih =>
      intro xs r0 h
      refine ih (xs ++ [ch]) (k23Run_snoc r0 st) ?_
      obtain ⟨X, hX⟩ := step_hist st
      have hmono : segN (genAgent r bx tx) s.history ≤ segN (genAgent r bx tx) t.history := by
        rw [hX]; exact segN_le_append _ _ _
      rcases h with ⟨hp, hc⟩ | hpos
      · by_cases hch : ch = .agent (genAgent r bx tx)
        · subst hch
          cases st with
          | segment atPC =>
            right
            simp [segN, List.countP_append, isSegOf]
          | fire atPC =>
            rw [hp] at atPC
            simp [Launch.initial] at atPC
        · obtain ⟨e1, -⟩ := genK23R_other st hch
          exact .inl ⟨e1.trans hp, (genK23_step_loc plan env σ₀ hN r0 st hch rfl).trans hc⟩
      · right; omega
  rcases H run [] (.nil _) (.inl ⟨rfl, rfl⟩) with ⟨-, h⟩ | h
  · exact h
  · omega

/-! ## 2. The `DD:111` operand of a segment, from the code -/

/-- Round 92H. `Fx.iter` over an append. -/
theorem genK23R_iter_append {β : Type} (k : β → Fx) (l1 l2 : List β) (g : Expr.Frame) :
    (Fx.iter k (l1 ++ l2)).run g = (Fx.iter k l1).run g >>= (Fx.iter k l2).run := by
  induction l1 generalizing g with
  | nil => rfl
  | cons x xs ih =>
    show (k x).run g >>= (Fx.iter k (xs ++ l2)).run = ((k x).run g >>= (Fx.iter k xs).run) >>= _
    cases (k x).run g with
    | error => rfl
    | ok h => exact ih h

/-- Round 92H. **The frame before iteration `k` of the channel loop `DD:102`–`DD:113`** of thread
`tx` from the frame `g`: the first `k` iterations, channels `tx / 32 + 4 i` (`i < k`), run as the
loop runs them (`Fx.iter` of `Fx.scope`, `genK23R_walk`). -/
noncomputable def k23RIter (ctx : Worker) (lib : Ops.Library) (tx : Nat) (g : Expr.Frame) (k : Nat) : Except String Expr.Frame :=
  (Fx.iter (fun b => Fx.scope b (stmtsFx ctx (chanBody tx) lib))
    ((List.range k).map fun i => [(`channel_id, Expr.Scalar.integer ((tx / 32 + 4 * i : Nat) : Int))])).run g

/-- Round 92H. **The `DD:111` operand of thread `tx` of CTA `(r, bx)` at occurrence `k` of a start
segment run from memory `μ`**: the segment runs the channel loop from `dstFrameB … μ` (`genK23R_walk`);
in its iteration `k` (channel `tx / 32 + 4 k`) the statements before `DD:111`, `DD:103`–`DD:110`
(`(chanBody tx).take 6`), run, and the operand of `T.warp_reduce_sum` is the int then in `cnt[0]`
(`-1` if the run fails or the cell holds no int). `0` at an occurrence the thread does not reach. -/
noncomputable def k23ROpAt (plan : Ops.FillPlan) (N E C A T r bx tx : Nat) (μ : DistState) (k : Nat) : Int :=
  if tx < 128 ∧ tx / 32 + 4 * k < C then
    match k23RIter (genArgs N E C T r bx tx).worker (genLib plan N E C T r bx tx) tx
        (dstFrameB N E C A T r bx tx μ none) k with
    | .ok F =>
      match (stmtsFx (genArgs N E C T r bx tx).worker ((chanBody tx).take 6) (genLib plan N E C T r bx tx)).run
          (Unroll.enter F `channel_id (tx / 32 + 4 * k)) with
      | .ok G => ((G.memory.cell (cntRegion N E C T r bx tx).base).readAs .int).getD (-1)
      | .error _ => -1
    | .error _ => -1
  else 0

/-- CANDIDATE (round 92H). **The first `k` iterations of the channel loop run**, keep every
`is_token_in_rank` cell and every exchange cell of the thread, and leave the site-0 counter at `k`
(`iterC_step` at each iteration). -/
theorem genK23R_iter {N E C T r bx tx l d : Nat} {lib : Ops.Library} {g : Expr.Frame}
    (hg : ChanFrame g N C T r bx tx (tx / 32) l d) (hTC : T + C + 32 < 2^31) (hdN : d < N) (hl32 : l < 32)
    (hb : ∀ j < T, ∃ b, (g.memory.cell (itrAddr N r j d)).readAs .bool = some b)
    (hx : ∀ k, ∃ z, (g.memory.cell (exA r bx tx k)).readAs .int = some z)
    (ho : g.memory.cell (occA r bx tx) = VeriTile.Triton.MemCell.of .int ((0 : Nat) : Int)) :
    ∀ k, tx / 32 + 4 * k ≤ C + 3 → ∃ m, k23RIter (genArgs N E C T r bx tx).worker lib tx g k = .ok {g with memory := m} ∧
      (∀ j, m.cell (itrAddr N r j d) = g.memory.cell (itrAddr N r j d)) ∧
      (∀ k', m.cell (exA r bx tx k') = g.memory.cell (exA r bx tx k')) ∧
      m.cell (occA r bx tx) = VeriTile.Triton.MemCell.of .int ((k : Nat) : Int)
  | 0, _ => ⟨g.memory, rfl, fun _ => rfl, fun _ => rfl, ho⟩
  | k + 1, hk => by
    obtain ⟨m, hm, hi, he, hoc⟩ := genK23R_iter hg hTC hdN hl32 hb hx ho k (by omega)
    obtain ⟨m', hr, ho', hkeep⟩ := iterC_step (E := E) (lib := lib) (c := tx / 32 + 4 * k) (o := k) hg (by omega) hTC hdN hl32
      (fun j hj => by rw [hi j]; exact hb j hj) (fun k' => by rw [he k']; exact hx k') hoc (by omega)
    have hiA : ∀ j, itrAddr N r j d ≠ (cntRegion N E C T r bx tx).base := fun j => by simp [itrAddr, cntRegion]
    have hxA : ∀ j, exA r bx tx j ≠ (cntRegion N E C T r bx tx).base := fun j => by simp [exA, cntRegion, cnt_storage]
    refine ⟨m', ?_, fun j => ?_, fun j => ?_, ho'⟩
    · unfold k23RIter
      rw [List.range_succ, List.map_append, genK23R_iter_append]
      rw [show (Fx.iter (fun b => Fx.scope b (stmtsFx (genArgs N E C T r bx tx).worker (chanBody tx) lib))
          ((List.range k).map fun i => [(`channel_id, Expr.Scalar.integer ((tx / 32 + 4 * i : Nat) : Int))])).run g =
          .ok {g with memory := m} from hm]
      show (Fx.scope _ (stmtsFx (genArgs N E C T r bx tx).worker (chanBody tx) lib)).run {g with memory := m} >>= Fx.ok.run = _
      rw [hr]
      rfl
    · rw [hkeep _ (hiA j) (by simp [itrAddr, occA]) (by simp [itrAddr, cpmA])]; exact hi j
    · rw [hkeep _ (hxA j) (by simp [exA, occA]) (by simp [exA, cpmA])]; exact he j

/-- CANDIDATE (round 92H). **The operand of a segment is lane `tx % 32`'s count at the initial
memory**: if the memory `μ` of the segment holds, in every cell `is_token_in_rank[j, d]` of rank
`r`, the value it has in `σ`, those cells hold booleans (`j < T`), and the thread's exchange cells
hold ints at `μ`, then the operand of thread `tx` of CTA `(r, d + 1)` at every occurrence `k` is
`k23Q2Op N C T σ r d tx 0 k`. -/
theorem genK23R_opAt (plan : Ops.FillPlan) {N E C A T r d tx : Nat} (hTC : T + C + 32 < 2^31) (hdN : d < N)
    {μ σ : DistState} (hit : ∀ j, μ.cell (itrAddr N r j d) = σ.cell (itrAddr N r j d))
    (hb : ∀ j < T, ∃ b, (σ.cell (itrAddr N r j d)).readAs .bool = some b)
    (hx : ∀ k, ∃ z, (μ.cell (exA r (d + 1) tx k)).readAs .int = some z) (k : Nat) :
    k23ROpAt plan N E C A T r (d + 1) tx μ k = k23Q2Op N C T σ r d tx 0 k := by
  unfold k23ROpAt k23Q2Op
  by_cases hg : tx < 128 ∧ tx / 32 + 4 * k < C
  swap
  · rw [if_neg hg, if_neg hg]
  rw [if_pos hg, if_pos hg]
  have hF := chanFrameB N E C A T r (d + 1) tx μ none
  rw [Nat.add_sub_cancel] at hF
  have hmem : (dstFrameB N E C A T r (d + 1) tx μ none).memory = occWB r (d + 1) tx μ := rfl
  have hoA : ∀ j, itrAddr N r j d ≠ occA r (d + 1) tx := fun j => by simp [itrAddr, occA]
  have hxo : ∀ k', exA r (d + 1) tx k' ≠ occA r (d + 1) tx := fun k' => by simp [exA, occA]
  have hb0 : ∀ j < T, ∃ b, ((dstFrameB N E C A T r (d + 1) tx μ none).memory.cell (itrAddr N r j d)).readAs .bool = some b :=
    fun j hj => by rw [hmem, occWB, DistState.cell_putCell_ne _ (hoA j), hit j]; exact hb j hj
  obtain ⟨m, hm, hi, -, -⟩ := genK23R_iter (E := E) (lib := genLib plan N E C T r (d + 1) tx) hF hTC hdN
    (Nat.mod_lt _ (by norm_num)) hb0
    (fun k' => by rw [hmem, occWB, DistState.cell_putCell_ne _ (hxo k')]; exact hx k')
    (by rw [hmem, occWB, DistState.cell_putCell]; rfl) k (by omega)
  obtain ⟨m6, h6, hy6⟩ := genK23Q2_iterC_operand (E := E) (lib := genLib plan N E C T r (d + 1) tx) hF hg.2 hTC hdN
    (Nat.mod_lt _ (by norm_num)) (m := m) (fun j hj => by rw [hi j]; exact hb0 j hj)
  split
  swap
  · rename_i e he; rw [hm] at he; cases he
  rename_i F hF
  rw [hm] at hF
  cases hF
  split
  swap
  · rename_i e he; rw [show (stmtsFx (genArgs N E C T r (d + 1) tx).worker ((chanBody tx).take 6)
      (genLib plan N E C T r (d + 1) tx)).run (Unroll.enter {dstFrameB N E C A T r (d + 1) tx μ none with memory := m}
      `channel_id (tx / 32 + 4 * k)) = _ from h6] at he; cases he
  rename_i G hG
  rw [show (stmtsFx (genArgs N E C T r (d + 1) tx).worker ((chanBody tx).take 6)
      (genLib plan N E C T r (d + 1) tx)).run (Unroll.enter {dstFrameB N E C A T r (d + 1) tx μ none with memory := m}
      `channel_id (tx / 32 + 4 * k)) = _ from h6] at hG
  cases hG
  rw [hy6]
  have hl : k23Q2Lane N C T m r d (tx / 32 + 4 * k) (tx % 32) = k23Q2Lane N C T σ r d (tx / 32 + 4 * k) (tx % 32) := by
    unfold k23Q2Lane k23Q2LaneAt
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [hi, hmem, occWB, DistState.cell_putCell_ne _ (hoA _), hit]
  rw [hl]
  rfl

/-! ## 3. The operand is the segment's: the walk runs these iterations -/

theorem genK23R_stmts_append (ctx : Worker) (lib : Ops.Library) (l m : List Statement) (f : Expr.Frame) :
    (stmtsFx ctx (l ++ m) lib).run f = (stmtsFx ctx l lib).run f >>= (stmtsFx ctx m lib).run := by
  induction l generalizing f with
  | nil => rfl
  | cons s l ih =>
    show (stmtFx ctx s lib).run f >>= (stmtsFx ctx (l ++ m) lib).run =
      ((stmtFx ctx s lib).run f >>= (stmtsFx ctx l lib).run) >>= (stmtsFx ctx m lib).run
    cases (stmtFx ctx s lib).run f with
    | error => rfl
    | ok g => exact ih g

/-- Round 92H. **Iteration `k` follows the first `k`**: it enters `channel_id = tx / 32 + 4 k`,
runs `DD:103`–`DD:110` (`(chanBody tx).take 6`), whose end `k23ROpAt` reads, then `DD:111`–`DD:113`
(`(chanBody tx).drop 6`), and leaves the scope. -/
theorem genK23R_iter_succ (ctx : Worker) (lib : Ops.Library) (tx : Nat) (g : Expr.Frame) (k : Nat) :
    k23RIter ctx lib tx g (k + 1) = k23RIter ctx lib tx g k >>= fun F =>
      ((stmtsFx ctx ((chanBody tx).take 6) lib).run (Unroll.enter F `channel_id (tx / 32 + 4 * k)) >>=
        (stmtsFx ctx ((chanBody tx).drop 6) lib).run) >>= fun h => .ok {F with memory := h.memory} := by
  unfold k23RIter
  rw [List.range_succ, List.map_append, genK23R_iter_append]
  cases (Fx.iter (fun b => Fx.scope b (stmtsFx ctx (chanBody tx) lib))
    ((List.range k).map fun i => [(`channel_id, Expr.Scalar.integer ((tx / 32 + 4 * i : Nat) : Int))])).run g with
  | error => rfl
  | ok F =>
    show ((stmtsFx ctx (chanBody tx) lib).run (Unroll.enter F `channel_id (tx / 32 + 4 * k)) >>=
      fun h => .ok {F with memory := h.memory}) >>= Fx.ok.run = _
    rw [ok_bind', ← genK23R_stmts_append, List.take_append_drop]
    cases (stmtsFx ctx (chanBody tx) lib).run (Unroll.enter F `channel_id (tx / 32 + 4 * k)) <;> rfl

open private intBound from VeriTile.TileLang.Exec.Stmt in
/-- CANDIDATE (round 92H). **The start segment of a CTA `bx ≥ 1` thread is these iterations**: the
walk of the thread's start cursor from memory `σ` is the channel loop's `k23RIter` over all its
`(C - tx / 32 + 4 - 1) / 4` iterations from `dstFrameB … σ`, followed by the `DD:114` leaf. So
`k23ROpAt … σ k` is the int in `cnt[0]` when the segment the thread runs at memory `σ` reaches
`DD:111` in iteration `k` (`genK23R_iter_succ`). -/
theorem genK23R_walk (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) {r bx tx : Nat} (hr : r < N)
    (h1 : 1 ≤ bx) (hbx : bx < N + 1) (htx : tx < 128) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p)) (σ : DistState) :
    (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) =
      k23RIter (genArgs N E C T r bx tx).worker (genLib plan N E C T r bx tx) tx
          (dstFrameB N E C A T r bx tx σ none) ((C - tx / 32 + 4 - 1) / 4) >>=
        (Walk.leaf (Unroll.check (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
          (sync :: (bxRestW tx).drop 3 ++ ([] ++ []))) (sync :: (bxRestW tx).drop 3 ++ ([] ++ []))).run := by
  rw [genK23_startB_walk plan env σ₀ hN hS hr h1 hbx htx hs σ]
  congr 1
  have hg := chanFrameB N E C A T r bx tx σ none
  have e1 : intBound (dstFrameB N E C A T r bx tx σ none) (.ident `warp_id) = .ok ((tx / 32 : Nat) : Int) := by
    simp [intBound, Expr.eval, hg.warp, bind, Except.bind, pure, Except.pure]
  have e2 : intBound (dstFrameB N E C A T r bx tx σ none) (.ident `num_channels) = .ok (C : Int) := by
    simp [intBound, Expr.eval, hg.chans, bind, Except.bind, pure, Except.pure]
  have e3 : intBound (dstFrameB N E C A T r bx tx σ none) (.ident `num_warps) = .ok ((4 : Nat) : Int) := by
    simp [intBound, Expr.eval, hg.warps, bind, Except.bind, pure, Except.pure]
  have hp := loopPlan_ser (B := chanBody tx) e1 e2 e3 (by norm_num) hg.fxc
  rw [chanLoopW_eq]
  show (Fx.cond (loopPlan · ⟨.serial, [⟨`channel_id, .ident `warp_id, .ident `num_channels, .ident `num_warps⟩],
    chanBody tx⟩) _ _).run _ = _
  show loopPlan _ _ >>= _ = _
  rw [hp]
  rfl

/-! ## 4. The run-level link -/

/-- Round 92H. **Thread `a`'s first segment occurs in the run** `sched` from `σ` to `f`, at memory
`μ`: the schedule splits at a step of `a` taken at a configuration `u` the run reaches, where `a`
is ready at its `.ok` start cursor `p` and has run no segment, and `u.mem = μ`. A step from a
`.ready` cursor is a segment step (`step.segment`), so this is the segment of `p` run at `μ`. -/
def K23RSegAt (L : Launch (Except String Cursor)) (σ : DistState) (sched : Schedule)
    (f : Config (Except String Cursor)) (a : Agent) (μ : DistState) : Prop :=
  ∃ s1 s2 u v p, sched = s1 ++ .agent a :: s2 ∧ Run L (L.initial σ) s1 u ∧ L.start a = some (.ok p) ∧
    u.pc a = some (.ready (.ok p)) ∧ segN a u.history = 0 ∧ step L u (.agent a) v ∧ Run L v s2 f ∧ u.mem = μ

/-- **Named premise `K23Q2SumRun plan env σ₀ N E C A T σ` (DL-172 `SumUniform` at `DD:111` on the
run's operands; for the owner).** For every run of the generated launch from `σ`, every rank `s < N`
and CTA `d + 1` (`d < N`), if each thread `t < 128` of the CTA runs its first segment in the run at
memory `μ t` (`K23RSegAt`), then the `DD:111` `T.warp_reduce_sum` site `0` is warp-uniform in the
sense of `WarpShuffle.SumUniform` with the operands of the run: at each occurrence `k` a thread
reaches, every lane's exchange cell holds the sum of the 32 lanes' `cnt[0]` at their `DD:111` in
that run (`k23ROpAt … (μ t) k`, computed from the code at the memory of the lane's own segment).
The cell side is the lane's exchange cell at the memory of its own segment, `k23Q2Cell C (μ t)`,
the cell its `DD:111` read sees; it equals the cell at `σ` (`genK23R_cells_eq`).

Limits-row draft (round 92H; not entered, the owner decides):
| row | kind | statement | why | where |
|---|---|---|---|---|
| K23 `DD:111` warp sum | named premise (declared) | `K23Q2SumRun … σI`: DL-172 `SumUniform` at the K23 `DD:111` site on every run: at each reached occurrence every lane's exchange cell holds the warp sum of the 32 lanes' `cnt[0]` in that run | the shuffle reduction is not simulated (DL-158/DL-172); the run's operands are proved equal to the lane counts at `σI` (`genK23R_runOp`) and their sum to the channel count (`genK23Q2_lane_sum`) | `GeneratedK23ChanRun.lean` §4; `genK23R_post` |
-/
def K23Q2SumRun (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) (N E C A T : Nat)
    (σ : DistState) : Prop :=
  ∀ sched f, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f →
    ∀ s d, s < N → d < N → ∀ μ : Nat → DistState,
      (∀ t < 128, K23RSegAt (genK23Launch plan env σ₀ N E C A T) σ sched f (genAgent s (d + 1) t) (μ t)) →
      WarpShuffle.SumUniform (fun t i k => k23Q2Cell C (μ t) s (d + 1) t i k)
        (fun t _ k => k23ROpAt plan N E C A T s (d + 1) t (μ t) k) 0

/-- CANDIDATE (round 92H). **The run-level link (step 1).** In every run from `σI`, the `DD:111`
operand of each lane `tx < 128` of CTA `(s, d + 1)` at every occurrence `k` of its first segment
is `k23Q2Op N C T σI s d tx 0 k`: the segment's memory holds `σI`'s `is_token_in_rank` cells
(`genK23R_itr_run`, from `genK23_step_itrB`) and the thread's exchange cells (`genK23R_loc_first`,
from `genK23_step_loc`), and the code computes the lane count from those cells (`genK23R_opAt`,
from `genK23Q2_iterC_operand`). Premises: `K23Sizes`, `hTC`, and the input typing `hb`, `hx` at
`σI`, all of the final statement. -/
theorem genK23R_runOp (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hTC : T + C + 32 < 2^31) {σI : DistState}
    (hb : ∀ s d, s < N → d < N → ∀ j < T, ∃ b, (σI.cell (itrAddr N s j d)).readAs .bool = some b)
    (hx : ∀ r bx tx, r < N → 1 ≤ bx → bx < N + 1 → tx < 128 → ∀ k, ∃ z, (σI.cell (exA r bx tx k)).readAs .int = some z)
    {sched : Schedule} {f : Config (Except String Cursor)} {s d tx : Nat} (hs : s < N) (hd : d < N) (htx : tx < 128)
    {μ : DistState} (hseg : K23RSegAt (genK23Launch plan env σ₀ N E C A T) σI sched f (genAgent s (d + 1) tx) μ)
    (k : Nat) : k23ROpAt plan N E C A T s (d + 1) tx μ k = k23Q2Op N C T σI s d tx 0 k := by
  obtain ⟨s1, s2, u, v, p, -, r1, -, -, h0, -, -, rfl⟩ := hseg
  exact genK23R_opAt plan hTC hd (fun j => genK23R_itr_run plan env σ₀ hN hS r1 s j d) (hb s d hs hd)
    (fun k' => by
      rw [genK23R_loc_first plan env σ₀ hN r1 h0 k']
      exact hx s (d + 1) tx hs (by omega) (by omega) htx k') k

/-- Round 92H. The run's operands are `k23Q2Op … σI` as functions (`genK23R_runOp`; both are `0`
outside `t < 128`). -/
theorem genK23R_ops_eq (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hTC : T + C + 32 < 2^31) {σI : DistState}
    (hb : ∀ s d, s < N → d < N → ∀ j < T, ∃ b, (σI.cell (itrAddr N s j d)).readAs .bool = some b)
    (hx : ∀ r bx tx, r < N → 1 ≤ bx → bx < N + 1 → tx < 128 → ∀ k, ∃ z, (σI.cell (exA r bx tx k)).readAs .int = some z)
    {sched : Schedule} {f : Config (Except String Cursor)} {s d : Nat} (hs : s < N) (hd : d < N)
    {μ : Nat → DistState}
    (hμ : ∀ t < 128, K23RSegAt (genK23Launch plan env σ₀ N E C A T) σI sched f (genAgent s (d + 1) t) (μ t)) :
    (fun t (_ : Nat) k => k23ROpAt plan N E C A T s (d + 1) t (μ t) k) = k23Q2Op N C T σI s d := by
  funext t i k
  by_cases ht : t < 128
  · exact genK23R_runOp plan env σ₀ hN hS hTC hb hx hs hd ht (hμ t ht) k
  · unfold k23ROpAt k23Q2Op
    rw [if_neg (fun h => ht h.1), if_neg (fun h => ht h.1)]

/-- Round 92H. The exchange cells the lanes read in their first segments are the cells at `σI`
(`genK23R_loc_first`; both are `0` outside `t < 128`). -/
theorem genK23R_cells_eq (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σI : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)} {s d : Nat} {μ : Nat → DistState}
    (hμ : ∀ t < 128, K23RSegAt (genK23Launch plan env σ₀ N E C A T) σI sched f (genAgent s (d + 1) t) (μ t)) :
    (fun t i k => k23Q2Cell C (μ t) s (d + 1) t i k) = k23Q2Cell C σI s (d + 1) := by
  funext t i k
  unfold k23Q2Cell
  by_cases ht : t < 128
  · obtain ⟨s1, s2, u, v, p, -, r1, -, -, h0, -, -, hu⟩ := hμ t ht
    rw [← hu, genK23R_loc_first plan env σ₀ hN r1 h0 k]
  · rw [if_neg (fun h => ht h.1), if_neg (fun h => ht h.1)]

/-- CANDIDATE (round 92H). **`K23Q2Sum` gives `K23Q2SumRun`** (with `genK23R_ops_eq`). -/
theorem genK23R_sumRun_of (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hTC : T + C + 32 < 2^31) {σI : DistState}
    (hb : ∀ s d, s < N → d < N → ∀ j < T, ∃ b, (σI.cell (itrAddr N s j d)).readAs .bool = some b)
    (hx : ∀ r bx tx, r < N → 1 ≤ bx → bx < N + 1 → tx < 128 → ∀ k, ∃ z, (σI.cell (exA r bx tx k)).readAs .int = some z)
    (hsu : K23Q2Sum N C T σI) : K23Q2SumRun plan env σ₀ N E C A T σI := by
  intro sched f _ s d hs hd μ hμ
  rw [genK23R_ops_eq plan env σ₀ hN hS hTC hb hx hs hd hμ, genK23R_cells_eq plan env σ₀ hN hμ]
  exact hsu s d hs hd

/-- CANDIDATE (round 92H). **`K23Q2SumRun` gives `K23Q2Sum` (step 2).** Round 90F's phase A
(`genK23G_phaseA`) is a run from `σI` in which every CTA `bx ≥ 1` thread leaves its start for
`qB114`; in it each thread's first segment occurs (`genK23R_depart`, `genK23R_other`), so
`K23Q2SumRun` applies, and the operands there are `k23Q2Op … σI` (`genK23R_ops_eq`). -/
theorem genK23R_sum (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hσ : σ₀.numRanks = N)
    (hTC : T + C + 32 < 2^31) {σI : DistState}
    (hb : ∀ s d, s < N → d < N → ∀ j < T, ∃ b, (σI.cell (itrAddr N s j d)).readAs .bool = some b)
    (hx : ∀ r bx tx, r < N → 1 ≤ bx → bx < N + 1 → tx < 128 → ∀ k, ∃ z, (σI.cell (exA r bx tx k)).readAs .int = some z)
    (h : K23Q2SumRun plan env σ₀ N E C A T σI) : K23Q2Sum N C T σI := by
  intro s d hs hd
  obtain ⟨sched, c, run, -, hq, -, -⟩ := genK23G_phaseA plan env σ₀ hN hS hσ hTC
    (fun r bx hr h1 hbx => hb r (bx - 1) hr (by omega)) hx (k23GAll N) (k23GAll_nodup N) (fun _ h => h)
  have H : ∀ t, ∃ μ : DistState, t < 128 →
      K23RSegAt (genK23Launch plan env σ₀ N E C A T) σI sched c (genAgent s (d + 1) t) μ := by
    intro t
    by_cases ht : t < 128
    swap
    · exact ⟨σI, fun h => absurd h ht⟩
    obtain ⟨p, hp⟩ := genK23_start_ok plan env σ₀ hS hσ hs (by omega : d + 1 < N + 1) ht
    have hc := hq (s, d + 1, t) (mem_k23GAll.2 ⟨hs, show 1 ≤ d + 1 by omega, show d + 1 < N + 1 by omega, ht⟩)
    have hne : qB114 N E C A T s (d + 1) t ≠ p := by
      intro e
      subst e
      refine genK23_start_ne_code plan env σ₀ hN hs (by omega) ht ?_ hp
      rw [show (qB114 N E C A T s (d + 1) t).code = [] from rfl]
      rfl
    obtain ⟨s1, s2, u, ch, v, hsch, r1, ⟨hu1, hu2⟩, st, hv, r2⟩ := genK23R_depart
      (fun u : Config (Except String Cursor) =>
        u.pc (genAgent s (d + 1) t) = some (.ready (.ok p)) ∧ segN (genAgent s (d + 1) t) u.history = 0)
      run ⟨by show Option.map _ _ = _; rw [hp]; rfl, rfl⟩
      (fun ⟨h1, _⟩ => by
        rw [show c.pc (genAgent s (d + 1) t) = _ from hc] at h1
        cases h1
        exact hne rfl)
    have hch : ch = .agent (genAgent s (d + 1) t) := by
      by_contra hne'
      obtain ⟨e1, e2⟩ := genK23R_other st hne'
      exact hv ⟨e1.trans hu1, e2.trans hu2⟩
    subst hch
    exact ⟨u.mem, fun _ => ⟨s1, s2, u, v, p, hsch, r1, hp, hu1, hu2, st, r2, rfl⟩⟩
  choose μ hμ using H
  have h' := h sched c run s d hs hd μ (fun t ht => hμ t ht)
  rwa [genK23R_ops_eq plan env σ₀ hN hS hTC hb hx hs hd (fun t ht => hμ t ht),
    genK23R_cells_eq plan env σ₀ hN (fun t ht => hμ t ht)] at h'

end Run

/-! ## 5. The final twins under `K23Q2SumRun` (step 3) -/

section Joint
variable (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)

/-- CANDIDATE, NO CLAIM (round 92H). **Twin of `genK23F_post` with `K23Q2SumRun` in place of
`K23Q2Sum`**: every complete run of the generated launch from `σI` ends in the hand post and in
main's `channel_prefix_matrix` conjunct, and the launch `Completes` from `σI`. Premises: those of
`genK23F_post`, with `hsu : K23Q2SumRun …` (DL-172 on the run's operands); `K23Q2Sum` follows
(`genK23R_sum`). -/
theorem genK23R_post {N E C A T B : Nat} (R : MoERouting N T) (hC : 0 < C) {σI : DistState}
    (hS : K23Sizes N E C A T) (hσ : σ₀.numRanks = N) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hTC : T + C + 32 < 2^31) (hsym : K23SymmUsed env) (hcl : K23S5CellsNR env)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) (h128 : K23RanksLe128 N)
    (hR : K23Range N E A B σI) (hWI : K23WordInit N σI) (hσI : σI.numRanks = N)
    (hin : K23IInput N (k23ICount R) σI) (hcr : K23SmCountRange N (k23ICount R))
    (hsu : K23Q2SumRun plan env σ₀ N E C A T σI)
    (hb : ∀ s d, s < N → d < N → ∀ j < T, ∃ b, (σI.cell (itrAddr N s j d)).readAs .bool = some b)
    (hx : ∀ r bx tx, r < N → 1 ≤ bx → bx < N + 1 → tx < 128 → ∀ k, ∃ z, (σI.cell (exA r bx tx k)).readAs .int = some z) :
    (∀ sched f, Run (genK23Launch plan env σ₀ N E C A T)
        ((genK23Launch plan env σ₀ N E C A T).initial σI) sched f → Complete f →
      NotifyRepairContract.AfterNotifyDispatchState N T R (k23IView (k23IAddr N C) f.mem) ∧
      ∀ (c : Fin C) (s d : Fin N),
        (k23IView (MemoryRoutedK23K25.deepepChainAddrMap N C) f.mem).cell
            (MemoryRoutedK23K25.chPrefixAddr s.val d.val c.val) =
          .of .nat (MemoryRoutedK23K25.memK23ChPrefixSum
            (k23IView (MemoryRoutedK23K25.deepepChainAddrMap N C) σI) C T s.val d.val c.val)) ∧
    Completes (genK23Launch plan env σ₀ N E C A T) σI := by
  have hN : N < int32Limit := by have := hS.2.1; unfold int32Limit; omega
  exact genK23F_post plan env σ₀ R hC hS hσ hP hNE hTC hsym hcl hro h128 hR hWI hσI hin hcr
    (genK23R_sum plan env σ₀ hN hS hσ hTC hb hx hsu) hb hx

/-- CANDIDATE, NO CLAIM (round 92H). **Twin of `genK23F_implementsAll` with `K23Q2SumRun` in place
of `K23Q2Sum`**: `k23Wrap_implementsAll_mapped` and `Completes`; `hf` stays a premise. -/
theorem genK23R_implementsAll {N E C A T B : Nat} (R : MoERouting N T) (hC : 0 < C) {σI : DistState}
    (hg : K23GridRank env N)
    (hS : K23Sizes N E C A T) (hσ : σ₀.numRanks = N) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hTC : T + C + 32 < 2^31) (hsym : K23SymmUsed env) (hcl : K23S5CellsNR env)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) (h128 : K23RanksLe128 N)
    (hR : K23Range N E A B σI) (hWI : K23WordInit N σI) (hσI : σI.numRanks = N)
    (hin : K23IInput N (k23ICount R) σI) (hcr : K23SmCountRange N (k23ICount R))
    (hsu : K23Q2SumRun plan env σ₀ N E C A T σI)
    (hb : ∀ s d, s < N → d < N → ∀ j < T, ∃ b, (σI.cell (itrAddr N s j d)).readAs .bool = some b)
    (hx : ∀ r bx tx, r < N → 1 ≤ bx → bx < N + 1 → tx < 128 → ∀ k, ∃ z, (σI.cell (exA r bx tx k)).readAs .int = some z)
    (hf : ∀ sched f, Run (genK23Launch plan env σ₀ N E C A T)
      ((genK23Launch plan env σ₀ N E C A T).initial σI) sched f →
      ¬ Fault (genK23Launch plan env σ₀ N E C A T) f) :
    ImplementsAll (k23WrapLaunch plan env σ₀ N E C A T) σI (fun f =>
      NotifyRepairContract.AfterNotifyDispatchState N T R (k23IView (k23IAddr N C) f.mem) ∧
      ∀ (c : Fin C) (s d : Fin N),
        (k23IView (MemoryRoutedK23K25.deepepChainAddrMap N C) f.mem).cell
            (MemoryRoutedK23K25.chPrefixAddr s.val d.val c.val) =
          .of .nat (MemoryRoutedK23K25.memK23ChPrefixSum
            (k23IView (MemoryRoutedK23K25.deepepChainAddrMap N C) σI) C T s.val d.val c.val)) ∧
    Completes (genK23Launch plan env σ₀ N E C A T) σI := by
  have hN : N < int32Limit := by have := hS.2.1; unfold int32Limit; omega
  exact genK23F_implementsAll plan env σ₀ R hC hg hS hσ hP hNE hTC hsym hcl hro h128 hR hWI hσI hin hcr
    (genK23R_sum plan env σ₀ hN hS hσ hTC hb hx hsu) hb hx hf

end Joint

/-! ## 6. The witness at `N = 2` -/

/-- CANDIDATE (round 92H). **The `N = 2` witness meets the twins**: at round 92M's witness
(`genK23F_witness`: `N = E = 2`, `C = A = T = B = 1`, `k23N2Plan`, `k23FEnv e`, `k23Mem2`,
`k23FRouting`, `k23FMem`), `K23Q2SumRun` holds (`genK23R_sumRun_of` from `k23FMem_sum`), and
`genK23R_post` gives the post on every complete run and `Completes`. -/
theorem genK23R_witness (e : Dist.Launch Unit) :
    K23Q2SumRun k23N2Plan (k23FEnv e) k23Mem2 2 2 1 1 1 k23FMem ∧
    (∀ sched f, Run (genK23Launch k23N2Plan (k23FEnv e) k23Mem2 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23FEnv e) k23Mem2 2 2 1 1 1).initial k23FMem) sched f → Complete f →
      NotifyRepairContract.AfterNotifyDispatchState 2 1 k23FRouting (k23IView (k23IAddr 2 1) f.mem) ∧
      ∀ (c : Fin 1) (s d : Fin 2),
        (k23IView (MemoryRoutedK23K25.deepepChainAddrMap 2 1) f.mem).cell
            (MemoryRoutedK23K25.chPrefixAddr s.val d.val c.val) =
          .of .nat (MemoryRoutedK23K25.memK23ChPrefixSum
            (k23IView (MemoryRoutedK23K25.deepepChainAddrMap 2 1) k23FMem) 1 1 s.val d.val c.val)) ∧
    Completes (genK23Launch k23N2Plan (k23FEnv e) k23Mem2 2 2 1 1 1) k23FMem := by
  have h1 : (2 : Nat) < int32Limit := by norm_num [int32Limit]
  have h2 : K23Sizes 2 2 1 1 1 := by norm_num [K23Sizes]
  have hTC : 1 + 1 + 32 < 2^31 := by norm_num
  have hsym : K23SymmUsed (k23FEnv e) :=
    k23HostSymm_used {e with cells := VeriTile.Dist.Protocol.Examples.writes, gridRank := fun _ => 1}
  have hcl : K23S5CellsNR (k23FEnv e) := genK23F_cellsNR _ rfl
  have h128 : K23RanksLe128 2 := by norm_num [K23RanksLe128]
  have hro : K23Roster 2 (genK23Launch k23N2Plan (k23FEnv e) k23Mem2 2 2 1 1 1) := by
    unfold k23FEnv; exact k23N2_roster_sat _ _
  have hWI : K23WordInit 2 k23FMem := sigNat_wordInit 2 (k23FCpm0 (itrBool oneMem))
  have hx : ∀ r bx tx, r < 2 → 1 ≤ bx → bx < 2 + 1 → tx < 128 →
      ∀ k, ∃ z, (k23FMem.cell (exA r bx tx k)).readAs .int = some z :=
    fun r bx tx _ _ _ _ k => ⟨1, k23FMem_hx r bx tx k⟩
  have hsr := genK23R_sumRun_of k23N2Plan (k23FEnv e) k23Mem2 h1 h2 hTC k23FMem_hb hx k23FMem_sum
  exact ⟨hsr, genK23R_post k23N2Plan (k23FEnv e) k23Mem2 k23FRouting (by norm_num : 0 < 1) h2
    k23Mem2_ranks (k23Plan_sat 2 1 1) le_rfl hTC hsym hcl hro h128 k23FMem_range hWI rfl k23FMem_input
    k23FRouting_range hsr k23FMem_hb hx⟩

/-! ## Axioms -/

#axiomsClean genK23R_other
#axiomsClean genK23R_depart
#axiomsClean genK23R_itr_run
#axiomsClean genK23R_loc_first
#axiomsClean genK23R_iter_append
#axiomsClean genK23R_iter
#axiomsClean genK23R_opAt
#axiomsClean genK23R_stmts_append
#axiomsClean genK23R_iter_succ
#axiomsClean genK23R_walk
#axiomsClean genK23R_runOp
#axiomsClean genK23R_ops_eq
#axiomsClean genK23R_cells_eq
#axiomsClean genK23R_sumRun_of
#axiomsClean genK23R_sum
#axiomsClean genK23R_post
#axiomsClean genK23R_implementsAll
#axiomsClean genK23R_witness
#print axioms genK23R_post
#print axioms genK23R_implementsAll
#print axioms genK23R_witness

end VeriTile.Bench.DeepEP.GeneratedK23
