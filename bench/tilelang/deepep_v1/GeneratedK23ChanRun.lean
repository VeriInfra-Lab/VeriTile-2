import bench.tilelang.deepep_v1.GeneratedK23Final

/-! # #2597 K23, round 92H: the `DD:111` operands of the run, and `K23Q2SumRun`

UNSIGNED, CANDIDATE, NO CLAIM. (docstring to be written)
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

end Run

#print axioms genK23R_opAt
end VeriTile.Bench.DeepEP.GeneratedK23
