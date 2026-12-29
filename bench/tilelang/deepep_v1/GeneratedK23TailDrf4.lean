import bench.tilelang.deepep_v1.GeneratedK23TailDrf3

/-! # #2597 K23, round 93 B: the `DD:113` value, the exchange-cell frame, the `_x` tail twins, CTA 0 DRF

UNSIGNED, CANDIDATE, NO CLAIM. Every theorem here is new; no earlier statement, signed text,
frozen definition, ledger value or limits state changes. Item 5 stays the named hypothesis
`K23LinkB` (writer A).
-/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap

/-! ## Step 1 (a): the value the channel loop stores at `DD:113` -/

/-- CANDIDATE (round 93, step 1). **One iteration of the channel loop with its `DD:113` value**: as
`iterC_step`, and on the elected lane the iteration stores the double int32 truncation of the
exchange cell of the current occurrence `o` into `channel_prefix_matrix[d, c]`. Only the exchange
cell of occurrence `o` needs to hold an integer. -/
theorem iterC_val {N E C T r bx tx w l d c o : Nat} {z : Int} {lib : Ops.Library} {g : Expr.Frame} {m : DistState}
    (hg : ChanFrame g N C T r bx tx w l d) (hc : c < C) (hTC : T + C + 32 < 2^31) (hdN : d < N) (hl32 : l < 32)
    (hb : ∀ j < T, ∃ b, (m.cell (itrAddr N r j d)).readAs .bool = some b)
    (hz : (m.cell (exA r bx tx o)).readAs .int = some z)
    (ho : m.cell (occA r bx tx) = VeriTile.Triton.MemCell.of .int (o : Int)) (ho1 : o + 1 < 2^31) :
    ∃ m', (Fx.scope [(`channel_id, Expr.Scalar.integer (c : Int))]
        (stmtsFx (genArgs N E C T r bx tx).worker (chanBody tx) lib)).run {g with memory := m} =
        .ok {g with memory := m'} ∧
      m'.cell (occA r bx tx) = VeriTile.Triton.MemCell.of .int ((o + 1 : Nat) : Int) ∧
      (∀ p, p ≠ (cntRegion N E C T r bx tx).base → p ≠ occA r bx tx → p ≠ cpmA C r d c → m'.cell p = m.cell p) ∧
      (WarpOps.elected 32 0 tx = Bool.true → m'.cell (cpmA C r d c) = VeriTile.Triton.MemCell.of .int (nw (nw z))) := by
  have hC0 : 0 < C := by omega
  obtain ⟨q, hq⟩ : ∃ q, q = (T + C - 1) / C := ⟨_, rfl⟩
  have hqC : q * C ≤ T + C - 1 := hq ▸ Nat.div_mul_le_self _ _
  have hqc : q * c ≤ q * C := Nat.mul_le_mul_left _ hc.le
  have hqc1 : q * (c + 1) ≤ q * C := Nat.mul_le_mul_left _ hc
  have hqe : q * (c + 1) = q * c + q := by ring
  obtain ⟨s0, hs0⟩ : ∃ s0, s0 = min (q * c) T := ⟨_, rfl⟩
  obtain ⟨e0, he0⟩ : ∃ e0, e0 = min (s0 + q) T := ⟨_, rfl⟩
  have hs0T : s0 ≤ T := by omega
  have he0T : e0 ≤ T := by omega
  have hsq : s0 + q < 2^31 := by omega
  -- the frame names used below
  have hA : ∀ j, itrAddr N r j d ≠ (cntRegion N E C T r bx tx).base := fun j => by simp [itrAddr, cntRegion]
  have hoA : occA r bx tx ≠ (cntRegion N E C T r bx tx).base := by simp [occA, cntRegion, cnt_storage]
  have hxA : ∀ k, exA r bx tx k ≠ (cntRegion N E C T r bx tx).base := fun k => by simp [exA, cntRegion, cnt_storage]
  have r1 : (stmtFx (genArgs N E C T r bx tx).worker s103 lib).run (cE0 g m c) = .ok (cE1 g m c q) := by
    rw [show stmtFx (genArgs N E C T r bx tx).worker s103 lib = stepFx s103 from rfl, stepFx_run', hq]
    exact s103_step (lk rfl hg.toks) (lk rfl hg.chans) hC0 (by omega) (fx_cons rfl hg.fxq) (lk rfl hg.frq)
  have r2 : (stmtFx (genArgs N E C T r bx tx).worker s104 lib).run (cE1 g m c q) = .ok (cE2 g m c q s0) := by
    rw [show stmtFx (genArgs N E C T r bx tx).worker s104 lib = stepFx s104 from rfl, stepFx_run', hs0]
    exact s104_step lk_head (lk rfl lk_head) (lk rfl (lk rfl hg.toks)) (by omega) (fx_cons rfl hg.fxs)
      (lk rfl (lk rfl hg.frs))
  have r3 : (stmtFx (genArgs N E C T r bx tx).worker s105 lib).run (cE2 g m c q s0) = .ok (cE3 g m c q s0 e0) := by
    rw [show stmtFx (genArgs N E C T r bx tx).worker s105 lib = stepFx s105 from rfl, stepFx_run', he0]
    exact s105_step lk_head (lk rfl lk_head) (lk rfl (lk rfl (lk rfl hg.toks))) hsq (fx_cons rfl hg.fxe)
      (lk rfl (lk rfl (lk rfl hg.fre)))
  have r4 : (stmtFx (genArgs N E C T r bx tx).worker cntAlloc lib).run (cE3 g m c q s0 e0) =
      .ok (cE4 N E C T r bx tx g m c q s0 e0) := cnt_run lib _
  have r5 : (stmtFx (genArgs N E C T r bx tx).worker s106 lib).run (cE4 N E C T r bx tx g m c q s0 e0) =
      .ok {cE4 N E C T r bx tx g m c q s0 e0 with
        memory := m.putCell (cntRegion N E C T r bx tx).base (VeriTile.Triton.MemCell.of .int 0)} := by
    have e3 := assign_idx1 (g := cE4 N E C T r bx tx g m c q s0 e0) (L := 1) (i := 0) (x := ((0 : Nat) : Int))
      lk_head rfl rfl rfl (eval_int (n := 0) (by norm_num)) (by norm_num)
    rw [show stmtFx (genArgs N E C T r bx tx).worker s106 lib = stepFx s106 from rfl, stepFx_run']
    simp only [s106, Expr.step, eval_int (n := 0) (by norm_num), ok_bind', e3]
    simp [cE4, cntRegion, nw]
  -- `DD:109`–`DD:110`
  obtain ⟨m6, h6, hq6, y, hy6, -, -⟩ := lane_run (ctx := (genArgs N E C T r bx tx).worker) (lib := lib)
    (G := {cE4 N E C T r bx tx g m c q s0 e0 with
      memory := m.putCell (cntRegion N E C T r bx tx).base (VeriTile.Triton.MemCell.of .int 0)})
    (A := (cntRegion N E C T r bx tx).base) (x := 0)
    lk_head (lk rfl (lk rfl (lk rfl (lk rfl (lk rfl hg.itr))))) (lk rfl (lk rfl (lk rfl (lk rfl (lk rfl hg.dst)))))
    (lk rfl (lk rfl lk_head)) (lk rfl (lk rfl (lk rfl (lk rfl (lk rfl hg.lane))))) (lk rfl lk_head)
    (nfx_cons rfl (nfx_cons rfl hg.fxi)) (by omega) he0T hdN (DistState.cell_putCell _ _ _) le_rfl (by omega) hA
    (fun j hj => by rw [DistState.cell_putCell_ne _ (hA j)]; exact hb j hj)
  have hm6 : ∀ p, p ≠ (cntRegion N E C T r bx tx).base → m6.cell p = m.cell p := fun p hp => by
    rw [hq6 p hp]; exact DistState.cell_putCell_ne _ hp _
  -- `DD:111`
  have r7 : (stmtFx (genArgs N E C T r bx tx).worker s111 lib).run {cE4 N E C T r bx tx g m c q s0 e0 with memory := m6} =
      .ok {cE4 N E C T r bx tx g m c q s0 e0 with
        memory := m6.putCell (cntRegion N E C T r bx tx).base (VeriTile.Triton.MemCell.of .int (nw (nw z)))} := by
    rw [show stmtFx (genArgs N E C T r bx tx).worker s111 lib = stepFx s111 from rfl, stepFx_run']
    exact s111_step lk_head (lk rfl (lk rfl (lk rfl (lk rfl (lk rfl hg.ex))))) (lk rfl (lk rfl (lk rfl (lk rfl (lk rfl hg.oc)))))
      (by show m6.cell _ = _; rw [hm6 _ hoA]; exact ho) (by omega) (by show (m6.cell _).readAs _ = _; rw [hm6 _ (hxA o)]; exact hz)
  -- the site-0 counter
  have r8 : (stmtFx (genArgs N E C T r bx tx).worker (WarpShuffle.advance 0) lib).run
      {cE4 N E C T r bx tx g m c q s0 e0 with
        memory := m6.putCell (cntRegion N E C T r bx tx).base (VeriTile.Triton.MemCell.of .int (nw (nw z)))} =
      .ok {cE4 N E C T r bx tx g m c q s0 e0 with
        memory := (m6.putCell (cntRegion N E C T r bx tx).base (VeriTile.Triton.MemCell.of .int (nw (nw z)))).putCell
          (occA r bx tx) (VeriTile.Triton.MemCell.of .int ((o + 1 : Nat) : Int))} := by
    rw [show stmtFx (genArgs N E C T r bx tx).worker (WarpShuffle.advance 0) lib = stepFx (WarpShuffle.advance 0) from rfl,
      stepFx_run']
    exact adv_step (lk rfl (lk rfl (lk rfl (lk rfl (lk rfl hg.oc)))))
      (by show (m6.putCell _ _).cell _ = _; rw [DistState.cell_putCell_ne _ hoA, hm6 _ hoA]; exact ho) ho1
  -- `DD:112`–`DD:113`
  have hcA : (cntRegion N E C T r bx tx).base ≠ occA r bx tx := fun h => hoA h.symm
  have r9 : ∃ m9, (stmtFx (genArgs N E C T r bx tx).worker (s112 (WarpOps.elected 32 0 tx)) lib).run
      {cE4 N E C T r bx tx g m c q s0 e0 with
        memory := (m6.putCell (cntRegion N E C T r bx tx).base (VeriTile.Triton.MemCell.of .int (nw (nw z)))).putCell
          (occA r bx tx) (VeriTile.Triton.MemCell.of .int ((o + 1 : Nat) : Int))} =
      .ok {cE4 N E C T r bx tx g m c q s0 e0 with memory := m9} ∧
      (∀ p, p ≠ cpmA C r d c → m9.cell p =
        ((m6.putCell (cntRegion N E C T r bx tx).base (VeriTile.Triton.MemCell.of .int (nw (nw z)))).putCell
          (occA r bx tx) (VeriTile.Triton.MemCell.of .int ((o + 1 : Nat) : Int))).cell p) ∧
      (WarpOps.elected 32 0 tx = Bool.true → m9.cell (cpmA C r d c) = VeriTile.Triton.MemCell.of .int (nw (nw z))) := by
    rw [s112, branch_run (eval_bool _ _)]
    cases WarpOps.elected 32 0 tx
    · exact ⟨_, rfl, fun _ _ => rfl, fun h => by cases h⟩
    · refine ⟨_, ?_, fun p hp => DistState.cell_putCell_ne _ hp
        (VeriTile.Triton.MemCell.of .int (nw (nw (nw (nw z))))), fun _ => ?_⟩
      swap
      · rw [DistState.cell_putCell, nw_nw, nw_nw]
      simp only [if_true]
      rw [stmts_single, show stmtFx (genArgs N E C T r bx tx).worker s113 lib = stepFx s113 from rfl, stepFx_run']
      have e1 := eval_idx1 (g := {cE4 N E C T r bx tx g m c q s0 e0 with
        memory := (m6.putCell (cntRegion N E C T r bx tx).base (VeriTile.Triton.MemCell.of .int (nw (nw z)))).putCell
          (occA r bx tx) (VeriTile.Triton.MemCell.of .int ((o + 1 : Nat) : Int))}) (L := 1) (i := 0) (z := nw (nw z))
        lk_head rfl rfl rfl (eval_int (n := 0) (by norm_num)) (by norm_num)
        (by show (((m6.putCell _ _).putCell _ _).cell _).readAs _ = _
            rw [show ({(cntRegion N E C T r bx tx).base with offset := (cntRegion N E C T r bx tx).base.offset + 0} : Addr) =
              (cntRegion N E C T r bx tx).base from rfl, DistState.cell_putCell_ne _ hcA, DistState.cell_putCell]
            simp)
      have e3 := assign_idx2 (g := {cE4 N E C T r bx tx g m c q s0 e0 with
        memory := (m6.putCell (cntRegion N E C T r bx tx).base (VeriTile.Triton.MemCell.of .int (nw (nw z)))).putCell
          (occA r bx tx) (VeriTile.Triton.MemCell.of .int ((o + 1 : Nat) : Int))}) (R := N) (C := C) (i := d) (j := c)
        (x := nw (nw (nw z))) (lk rfl (lk rfl (lk rfl (lk rfl (lk rfl hg.cpm))))) rfl rfl rfl
        (eval_ident (lk rfl (lk rfl (lk rfl (lk rfl (lk rfl hg.dst)))))) (eval_ident (lk rfl (lk rfl (lk rfl (lk rfl lk_head)))))
        hdN hc
      simp only [s113, Expr.step, e1, ok_bind', e3]
      simp [view, cpmA]
  obtain ⟨m9, h9, hm9, hv9⟩ := r9
  refine ⟨m9, ?_, ?_, ?_, hv9⟩
  · rw [Unroll.scope_run]
    show (stmtsFx (genArgs N E C T r bx tx).worker (chanBody tx) lib).run (cE0 g m c) >>= _ = _
    rw [chanBody, stmtsFx_cons_run, r1, ok_bind', stmtsFx_cons_run, r2, ok_bind', stmtsFx_cons_run, r3, ok_bind',
      stmtsFx_cons_run, r4, ok_bind', stmtsFx_cons_run, r5, ok_bind', stmtsFx_cons_run, h6, ok_bind',
      stmtsFx_cons_run, r7, ok_bind', stmtsFx_cons_run, r8, ok_bind', stmts_single, h9, ok_bind']
  · rw [hm9 _ (by simp [occA, cpmA]), DistState.cell_putCell]
  · intro p h1 h2 h3
    rw [hm9 p h3, DistState.cell_putCell_ne _ h2, DistState.cell_putCell_ne _ h1, hm6 p h1]

/-- Round 93. `Fx.iter` over `(List.range' s n).map e` with an invariant indexed by the position. -/
theorem fxIter_idx {β : Type} (k : β → Fx) (e : Nat → β) (P : Nat → Expr.Frame → Prop) :
    ∀ (n s : Nat) (f : Expr.Frame),
      (∀ i, s ≤ i → i < s + n → ∀ g, P i g → ∃ g', (k (e i)).run g = .ok g' ∧ P (i + 1) g') →
      P s f → ∃ g', (Fx.iter k ((List.range' s n).map e)).run f = .ok g' ∧ P (s + n) g'
  | 0, s, f, _, hP => ⟨f, rfl, by simpa using hP⟩
  | n + 1, s, f, hk, hP => by
    obtain ⟨g, hg, hP1⟩ := hk s le_rfl (by omega) f hP
    obtain ⟨g', hg', hP'⟩ := fxIter_idx k e P n (s + 1) g (fun i h1 h2 => hk i (by omega) (by omega)) hP1
    refine ⟨g', ?_, by rw [show s + (n + 1) = s + 1 + n by omega]; exact hP'⟩
    show (k (e s)).run f >>= (Fx.iter k ((List.range' (s + 1) n).map e)).run = _
    rw [hg]; exact hg'

open private intBound from VeriTile.TileLang.Exec.Stmt in
/-- CANDIDATE (round 93, step 1). **The channel loop with its `DD:113` values**: under the premises
of `chanLoopW_run` (with the exchange cells needed only at the occurrences `o + k` the loop reads),
the loop succeeds, and on the elected lane each column `w + 4 k` it visits holds the double int32
truncation of the exchange cell of occurrence `o + k` at the loop's first memory. -/
theorem chanLoopW_val {N E C T r bx tx w l d o : Nat} {lib : Ops.Library} {g : Expr.Frame}
    (hg : ChanFrame g N C T r bx tx w l d) (hTC : T + C + 32 < 2^31) (hdN : d < N) (hl32 : l < 32)
    (hb : ∀ j < T, ∃ b, (g.memory.cell (itrAddr N r j d)).readAs .bool = some b)
    (hx : ∀ k < (C - w + 4 - 1) / 4, ∃ z, (g.memory.cell (exA r bx tx (o + k))).readAs .int = some z)
    (ho : g.memory.cell (occA r bx tx) = VeriTile.Triton.MemCell.of .int (o : Int)) (ho1 : o + C < 2^31) :
    ∃ m', (stmtFx (genArgs N E C T r bx tx).worker (chanLoopW tx) lib).run g = .ok {g with memory := m'} ∧
      ∀ k < (C - w + 4 - 1) / 4, WarpOps.elected 32 0 tx = Bool.true → ∃ z,
        (g.memory.cell (exA r bx tx (o + k))).readAs .int = some z ∧
        m'.cell (cpmA C r d (w + 4 * k)) = VeriTile.Triton.MemCell.of .int (nw (nw z)) := by
  have h1 : intBound g (.ident `warp_id) = .ok (w : Int) := by
    simp [intBound, Expr.eval, hg.warp, bind, Except.bind, pure, Except.pure]
  have h2 : intBound g (.ident `num_channels) = .ok (C : Int) := by
    simp [intBound, Expr.eval, hg.chans, bind, Except.bind, pure, Except.pure]
  have h3 : intBound g (.ident `num_warps) = .ok ((4 : Nat) : Int) := by
    simp [intBound, Expr.eval, hg.warps, bind, Except.bind, pure, Except.pure]
  have hp := loopPlan_ser (B := chanBody tx) h1 h2 h3 (by norm_num) hg.fxc
  have hrun : (stmtFx (genArgs N E C T r bx tx).worker (chanLoopW tx) lib).run g =
      (Fx.iter (fun b => Fx.scope b (stmtsFx (genArgs N E C T r bx tx).worker (chanBody tx) lib))
        ((List.range ((C - w + 4 - 1) / 4)).map fun k =>
          [(`channel_id, Expr.Scalar.integer ((w + 4 * k : Nat) : Int))])).run g := by
    rw [chanLoopW_eq]
    show (Fx.cond (loopPlan · ⟨.serial, [⟨`channel_id, .ident `warp_id, .ident `num_channels, .ident `num_warps⟩],
      chanBody tx⟩) _ _).run g = _
    show loopPlan g _ >>= _ = _
    rw [hp]
    rfl
  have hiA : ∀ j, itrAddr N r j d ≠ (cntRegion N E C T r bx tx).base := fun j => by simp [itrAddr, cntRegion]
  have hxA : ∀ j, exA r bx tx j ≠ (cntRegion N E C T r bx tx).base := fun j => by simp [exA, cntRegion, cnt_storage]
  let P : Nat → Expr.Frame → Prop := fun i F => ∃ m, F = {g with memory := m} ∧
    (∀ j, m.cell (itrAddr N r j d) = g.memory.cell (itrAddr N r j d)) ∧
    (∀ k, m.cell (exA r bx tx k) = g.memory.cell (exA r bx tx k)) ∧
    m.cell (occA r bx tx) = VeriTile.Triton.MemCell.of .int ((o + i : Nat) : Int) ∧
    ∀ k < i, WarpOps.elected 32 0 tx = Bool.true → ∃ z,
      (g.memory.cell (exA r bx tx (o + k))).readAs .int = some z ∧
      m.cell (cpmA C r d (w + 4 * k)) = VeriTile.Triton.MemCell.of .int (nw (nw z))
  have hstep : ∀ i, 0 ≤ i → i < 0 + (C - w + 4 - 1) / 4 → ∀ F, P i F →
      ∃ F', (Fx.scope [(`channel_id, Expr.Scalar.integer ((w + 4 * i : Nat) : Int))]
        (stmtsFx (genArgs N E C T r bx tx).worker (chanBody tx) lib)).run F = .ok F' ∧ P (i + 1) F' := by
    rintro i - hiK F ⟨m, rfl, hi, hxe, hom, hv⟩
    have hk' := lt_of_range (by norm_num) (show i < (C - w + 4 - 1) / 4 by omega)
    obtain ⟨z, hz⟩ := hx i (by omega)
    obtain ⟨m', hr, ho', hkeep, hval⟩ := iterC_val (E := E) (lib := lib) (c := w + 4 * i) (o := o + i) (z := z)
      hg (by omega) hTC hdN hl32 (fun j hj => by rw [hi j]; exact hb j hj) (by rw [hxe]; exact hz) hom (by omega)
    refine ⟨_, hr, m', rfl, fun j => ?_, fun k => ?_, by rw [ho', Nat.add_assoc], fun k hk he => ?_⟩
    · rw [hkeep _ (hiA j) (by simp [itrAddr, occA]) (by simp [itrAddr, cpmA]), hi j]
    · rw [hkeep _ (hxA k) (by simp [exA, occA]) (by simp [exA, cpmA]), hxe k]
    · by_cases hki : k = i
      · subst hki; exact ⟨z, hz, hval he⟩
      · obtain ⟨z', hz', hc'⟩ := hv k (by omega) he
        refine ⟨z', hz', ?_⟩
        rw [hkeep _ (by simp [cpmA, cntRegion]) (by simp [cpmA, occA]) (fun e => hki (by simp [cpmA] at e; omega))]
        exact hc'
  obtain ⟨g', hg', m', rfl, -, -, -, hv⟩ := fxIter_idx (fun b => Fx.scope b (stmtsFx (genArgs N E C T r bx tx).worker
      (chanBody tx) lib)) (fun k => [(`channel_id, Expr.Scalar.integer ((w + 4 * k : Nat) : Int))]) P
    ((C - w + 4 - 1) / 4) 0 g hstep ⟨g.memory, rfl, fun _ => rfl, fun _ => rfl, by simpa using ho,
      fun k hk => absurd hk (by omega)⟩
  exact ⟨m', hrun.trans (by rw [List.range_eq_range']; exact hg'), fun k hk he => hv k (by omega) he⟩

/-- CANDIDATE (round 93, step 1). **The `DD:113` value of a CTA `bx ≥ 1` start segment**: if the start
segment of the elected lane `tx` of a warp runs from memory `m` to `m'`, and at `m` the cells
`is_token_in_rank[j, bx - 1]` (`j < T`) hold booleans and the exchange cells `#warp_exchange[0, c / 4]`
the lane reads hold integers, then for every column `c < C` of the warp (`c % 4 = tx / 32`) the cell
`channel_prefix_matrix[bx - 1, c]` at `m'` holds the double int32 truncation of that exchange cell
at `m`. -/
theorem genK23_startB_val (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hTC : T + C + 32 < 2^31)
    {r bx tx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1) (htx : tx < 128) {pc : Except String Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some pc) {m m' : DistState}
    (hrun : (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment pc).run m = some m')
    (hb : ∀ j < T, ∃ b, (m.cell (itrAddr N r j (bx - 1))).readAs .bool = some b)
    (hx : ∀ c < C, c % 4 = tx / 32 → ∃ z, (m.cell (exA r bx tx (c / 4))).readAs .int = some z)
    (he : WarpOps.elected 32 0 tx = Bool.true) :
    ∀ c < C, c % 4 = tx / 32 → ∃ z, (m.cell (exA r bx tx (c / 4))).readAs .int = some z ∧
      m'.cell (cpmA C r (bx - 1) c) = VeriTile.Triton.MemCell.of .int (nw (nw z)) := by
  rw [genK23_program plan env σ₀ hr hbx htx] at hrun
  rcases pc with e | p
  · cases hrun
  have hw := genK23_startB_walk plan env σ₀ hN hS hr h1 hbx htx hs m
  have hw4 : tx / 32 < 4 := by omega
  have hocc : ∀ q, q ≠ occA r bx tx → (dstFrameB N E C A T r bx tx m none).memory.cell q = m.cell q := fun q hq => by
    rw [show (dstFrameB N E C A T r bx tx m none).memory = occWB r bx tx m from rfl, occWB,
      DistState.cell_putCell_ne _ hq]
  obtain ⟨mL, hL, hv⟩ := chanLoopW_val (o := 0) (E := E) (lib := genLib plan N E C T r bx tx)
    (chanFrameB N E C A T r bx tx m none) hTC (by omega) (Nat.mod_lt _ (by norm_num))
    (fun j hj => by rw [hocc _ (by simp [itrAddr, occA])]; exact hb j hj)
    (fun k hk => by
      have hk' := lt_of_range (by norm_num) hk
      obtain ⟨z, hz⟩ := hx (tx / 32 + 4 * k) (by omega) (by omega)
      refine ⟨z, ?_⟩
      rw [hocc _ (by simp [exA, occA]), Nat.zero_add]
      rwa [show (tx / 32 + 4 * k) / 4 = k by omega] at hz)
    (by rw [show (dstFrameB N E C A T r bx tx m none).memory = occWB r bx tx m from rfl, occWB,
      DistState.cell_putCell]; rfl)
    (by omega)
  have hm' : m' = mL := by
    change ((Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).fx.run (p.frame m)).toOption.map (·.memory) = some m' at hrun
    simp only [Walk.fx] at hrun
    rw [hw, hL, ok_bind'] at hrun
    simp only [Walk.leaf] at hrun
    cases hc : Unroll.check (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
        (sync :: (bxRestW tx).drop 3 ++ ([] ++ []))
        {dstFrameB N E C A T r bx tx m none with memory := mL} with
    | error e => rw [hc] at hrun; cases hrun
    | ok u => rw [hc] at hrun; cases hrun; rfl
  subst hm'
  intro c hc hcw
  obtain ⟨z, hz, hcell⟩ := hv (c / 4) (by omega) he
  refine ⟨z, ?_, ?_⟩
  · rwa [hocc _ (by simp [exA, occA]), Nat.zero_add] at hz
  · rwa [show tx / 32 + 4 * (c / 4) = c by omega] at hcell


/-! ## Step 1 (b): frames of the `is_token_in_rank` cells and of a thread's local cells -/

/-- Round 93. Every member of a fired group is accessible by its actor (`FireGroup.cons`). -/
theorem fireGroup_acc {P : Type} {l : Launch P} {a : Agent} {s final : Machine} {es : List Emission}
    {vs : List (Option VeriTile.Triton.MemCell)} (g : FireGroup l a s es final vs) :
    ∀ x ∈ es, x.event.AccessibleBy l.symm x.actor := by
  induction g with
  | nil => simp
  | cons access _ _ _ _ ih =>
    intro x hx
    simp only [List.mem_cons] at hx
    rcases hx with rfl | hx
    · exact access
    · exact ih x hx

/-- Round 93. A cell an event may write is one of its accesses. -/
theorem writeCells_acc {e : Event} {p : Addr} (h : p ∈ e.writeCells) : ∃ k m, (k, p, m) ∈ e.accesses := by
  cases e
  case access kind p' mode =>
    refine ⟨kind, mode, ?_⟩
    cases kind <;> simp_all [Event.writeCells, Event.accesses]
  case bump b =>
    refine ⟨b.op.kind, b.mode, ?_⟩
    simp only [Event.writeCells, Set.mem_setOf_eq] at h
    simp [Event.accesses, Bump.accesses, h]
  all_goals simp [Event.writeCells] at h

/-- CANDIDATE (round 93, step 1). **No step changes an `is_token_in_rank` cell**, in every run: CTA 0
writes only `Q0` cells (`genK23_seg0_writes`, `genK23_members0`); a CTA `bx ≥ 1` writes its own
local cells and row `bx - 1` of `channel_prefix_matrix`, or nothing; no delivery is enabled. -/
theorem genK23_step_itrB (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) {σ : DistState} {xs : Schedule}
    {s t : Config (Except String Cursor)} {c : Choice}
    (r0 : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s)
    (st : step (genK23Launch plan env σ₀ N E C A T) s c t) (r j d : Nat) :
    t.mem.cell (itrAddr N r j d) = s.mem.cell (itrAddr N r j d) := by
  have hR := run_reach r0
  have nq : ¬ Q0 (itrAddr N r j d) := by
    rintro (h | ⟨-, h⟩)
    · exact h r rfl
    · exact h rfl
  have nc : ∀ {C' r' d' c'}, itrAddr N r j d ≠ cpmA C' r' d' c' := fun e => by simp [itrAddr, cpmA] at e
  cases st with
  | @segment a pc seg mem atPC code owner access success =>
    subst code
    have hreach := hR.1 _ _ atPC
    refine (genK23_footReach_all plan env σ₀ N E C A T _ _ hreach).frame _ _ success _ fun hw => ?_
    obtain ⟨pc0, hs0⟩ := pcReach_started hreach
    obtain ⟨r', bx', tx', hr', hbx', htx', rfl⟩ := genK23_start_some hs0
    rcases Nat.eq_zero_or_pos bx' with rfl | h1'
    · exact nq (genK23_seg0_writes plan env σ₀ hN hS hr' htx' hreach s.mem _ hw)
    rcases (genK23_stageInv plan env σ₀ hN hS hr' h1' hbx' htx' r0).pc _ atPC with
      ⟨pc1, e, hst, -⟩ | (e | e) | (e | ⟨e, -⟩)
    · cases e
      rcases genK23_startB_writes plan env σ₀ hN hS hr' h1' hbx' htx' hst s.mem _ hw with hl | ⟨-, c', -, -, e'⟩
      · exact absurd hl (by simp [LocT, itrAddr])
      · exact nc e'
    · cases e
    · cases e
      rw [(genK23_seg114_writes plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr' hbx' htx' s.mem).1] at hw
      exact hw
    · cases e
    · cases e
      by_cases t0 : tx' = 0
      · subst t0
        obtain ⟨j', -, e'⟩ := genK23_seg115_writes0 plan env σ₀ hr' h1' hbx' s.mem _ hw
        exact nc e'
      · rw [(genK23_seg115_ne plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr' hbx' htx' t0 s.mem).1] at hw
        exact hw
  | @fire a h tl k final values atPC owned events =>
    have hreach := hR.1 _ _ atPC
    obtain ⟨pc0, hs0⟩ := pcReach_started hreach
    obtain ⟨r', bx', tx', hr', hbx', htx', rfl⟩ := genK23_start_some hs0
    refine events.cell_frame (fun x hx hwc => ?_)
    rcases Nat.eq_zero_or_pos bx' with rfl | h1'
    · exact nq ((genK23_members0 plan env σ₀ hN hS hr' htx' hreach x hx).1 _ hwc)
    · rcases (genK23_stageInv plan env σ₀ hN hS hr' h1' hbx' htx' r0).pc _ atPC with
        ⟨_, e, -⟩ | (e | e) | (e | ⟨e, -⟩)
      all_goals cases e
      all_goals
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
        subst hx
        rw [half_writeCells] at hwc
        exact hwc
  | deliver outstanding =>
    rw [genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) r0] at outstanding
    simp at outstanding

/-- CANDIDATE (round 93, step 1). **A local cell of thread `tx` of CTA `(r, bx)` changes only in a step
of that thread**, in every run: a segment touches only cells its agent may access (`step.segment`'s
`access`), and a fired member only cells its actor may access (`FireGroup.cons`), where the actor
is the firing thread itself; a local cell is accessible only from its own thread (`Accessible`). No
delivery is enabled. This replaces the `Q0` bound of the group members on local cells. -/
theorem genK23_step_loc (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σ : DistState} {xs : Schedule}
    {s t : Config (Except String Cursor)} {c : Choice}
    (r0 : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s)
    (st : step (genK23Launch plan env σ₀ N E C A T) s c t) {r bx tx : Nat} (hc : c ≠ .agent (genAgent r bx tx))
    {q : Addr} (hq : q.space = .«local» ⟨r, [bx]⟩ tx) : t.mem.cell q = s.mem.cell q := by
  have hR := run_reach r0
  have own : ∀ {r' bx' tx'}, Accessible (genAgent r' bx' tx') q.space → genAgent r' bx' tx' = genAgent r bx tx := by
    intro r' bx' tx' ha
    rw [hq] at ha
    simp only [genAgent, Accessible] at ha
    obtain ⟨e1, rfl⟩ := ha
    simp only [Cta.mk.injEq, List.cons.injEq, and_true] at e1
    obtain ⟨rfl, rfl⟩ := e1
    rfl
  cases st with
  | @segment a pc seg mem atPC code owner access success =>
    subst code
    have hreach := hR.1 _ _ atPC
    refine (genK23_footReach_all plan env σ₀ N E C A T _ _ hreach).frame _ _ success _ fun hw => ?_
    obtain ⟨pc0, hs0⟩ := pcReach_started hreach
    obtain ⟨r', bx', tx', -, -, -, rfl⟩ := genK23_start_some hs0
    exact hc (congrArg Choice.agent (own (access q (Set.mem_union_right _ hw)).1.1))
  | @fire a h tl k final values atPC owned events =>
    have hreach := hR.1 _ _ atPC
    obtain ⟨pc0, hs0⟩ := pcReach_started hreach
    obtain ⟨r', bx', tx', -, -, -, rfl⟩ := genK23_start_some hs0
    refine events.cell_frame (fun x hx hwc => ?_)
    obtain ⟨kk, mm, hk⟩ := writeCells_acc hwc
    have ha := (fireGroup_acc events x hx _ _ _ hk).1
    have hown : x.actor = genAgent r' bx' tx' := by
      have := owned x hx
      simp only [genAgent, Agent.within] at this
      exact this
    rw [hown] at ha
    exact hc (congrArg Choice.agent (own ha))
  | deliver outstanding =>
    rw [genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) r0] at outstanding
    simp at outstanding

/-! ## Step 1 (c): the visibility of row `bx - 1` with the stored values -/

/-- Round 93. **The visibility invariant of column `c` with values**: the leader `L = 32 · (c % 4)` is
still at its start with no segment run, and its exchange cells and the `is_token_in_rank` column
`bx - 1` still hold their values at the initial memory `σ`; or thread 0 has finished; or `L` has run
a segment and the cell `channel_prefix_matrix[bx - 1, c]` holds the double int32 truncation of `L`'s
exchange cell `#warp_exchange[0, c / 4]` at `σ`. -/
def VisX (σ : DistState) (N r bx C c : Nat) (pc0 : Except String Cursor) (u : Config (Except String Cursor)) : Prop :=
  (u.pc (genAgent r bx (32 * (c % 4))) = some (.ready pc0) ∧ segN (genAgent r bx (32 * (c % 4))) u.history = 0 ∧
      (∀ k, u.mem.cell (exA r bx (32 * (c % 4)) k) = σ.cell (exA r bx (32 * (c % 4)) k)) ∧
      ∀ j, u.mem.cell (itrAddr N r j (bx - 1)) = σ.cell (itrAddr N r j (bx - 1))) ∨
    u.pc (genAgent r bx 0) = none ∨
    (0 < segN (genAgent r bx (32 * (c % 4))) u.history ∧ ∃ z,
      (σ.cell (exA r bx (32 * (c % 4)) (c / 4))).readAs .int = some z ∧
      u.mem.cell (cpmA C r (bx - 1) c) = VeriTile.Triton.MemCell.of .int (nw (nw z)))

/-- CANDIDATE (round 93, step 1). **One step keeps `VisX`**: before the leader's first segment only
other agents step, and they keep its exchange cells (`genK23_step_loc`) and the `is_token_in_rank`
cells (`genK23_step_itrB`); the leader's start segment then stores the value of `genK23_startB_val`;
after it only thread 0's tail changes the cell, and after the tail thread 0 has finished
(`genK23_step_cpm`, `genK23_finishB`). -/
theorem visX_step (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hTC : T + C + 32 < 2^31) {σ : DistState}
    {xs : Schedule} {u v : Config (Except String Cursor)} {ch : Choice}
    (r0 : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs u)
    (st : step (genK23Launch plan env σ₀ N E C A T) u ch v) {r bx c : Nat} {pc0 : Except String Cursor}
    (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1) (hc : c < C)
    (hst : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx (32 * (c % 4))) = some pc0)
    (hb : ∀ j < T, ∃ b, (σ.cell (itrAddr N r j (bx - 1))).readAs .bool = some b)
    (hx : ∀ c' < C, ∃ z, (σ.cell (exA r bx (32 * (c' % 4)) (c' / 4))).readAs .int = some z)
    (hV : VisX σ N r bx C c pc0 u) : VisX σ N r bx C c pc0 v := by
  obtain ⟨X, hX⟩ := step_hist st
  have hmono : segN (genAgent r bx (32 * (c % 4))) u.history ≤ segN (genAgent r bx (32 * (c % 4))) v.history := by
    rw [hX]; exact segN_le_append _ _ _
  have hitr : ∀ j, v.mem.cell (itrAddr N r j (bx - 1)) = u.mem.cell (itrAddr N r j (bx - 1)) := fun j =>
    genK23_step_itrB plan env σ₀ hN hS r0 st r j (bx - 1)
  have hloc : ch ≠ .agent (genAgent r bx (32 * (c % 4))) → ∀ k,
      v.mem.cell (exA r bx (32 * (c % 4)) k) = u.mem.cell (exA r bx (32 * (c % 4)) k) := fun hne k =>
    genK23_step_loc plan env σ₀ hN r0 st hne rfl
  have h3 : 0 < segN (genAgent r bx (32 * (c % 4))) u.history → (∃ z,
      (σ.cell (exA r bx (32 * (c % 4)) (c / 4))).readAs .int = some z ∧
      u.mem.cell (cpmA C r (bx - 1) c) = VeriTile.Triton.MemCell.of .int (nw (nw z))) →
      VisX σ N r bx C c pc0 v := by
    rintro hpos ⟨z, hz, he⟩
    by_cases hne : v.mem.cell (cpmA C r (bx - 1) c) = u.mem.cell (cpmA C r (bx - 1) c)
    · exact .inr (.inr ⟨by omega, z, hz, hne.trans he⟩)
    · obtain ⟨tx, htx, rfl, ⟨pc, -, -, hz, he', hw⟩ | ⟨rfl, hT⟩⟩ :=
        genK23_step_cpm plan env σ₀ hN hS r0 st h1 hbx hc hne
      · obtain rfl := leader_eq he' hw
        omega
      · right; left
        cases st with
        | segment atPC =>
          rw [hT] at atPC; cases atPC
          simp [Function.update_self, genK23_finishB plan env σ₀ hr hbx (by norm_num : 0 < 128), Next.cursor]
        | fire atPC => rw [hT] at atPC; cases atPC
  rcases hV with ⟨hp, hz, hex, hit⟩ | hn | ⟨hpos, hex⟩
  · cases st with
    | @segment a pc seg mem atPC code owner access success =>
      by_cases ea : a = genAgent r bx (32 * (c % 4))
      · subst ea
        rw [hp] at atPC
        cases atPC
        subst code
        have hel : WarpOps.elected 32 0 (32 * (c % 4)) = Bool.true := by simp [WarpOps.elected]; omega
        obtain ⟨z, hz', hcell⟩ := genK23_startB_val plan env σ₀ hN hS hTC hr h1 hbx (by omega) hst success
          (fun j hj => by rw [hit j]; exact hb j hj)
          (fun c' hc' hw => by
            rw [hex]
            have := hx c' hc'
            rwa [show c' % 4 = c % 4 by omega] at this) hel c hc (by omega)
        refine .inr (.inr ⟨?_, z, by rwa [hex] at hz', hcell⟩)
        simp [segN, List.countP_append, isSegOf]
      · left
        refine ⟨by simp only [Function.update_of_ne (Ne.symm ea)]; exact hp, ?_, fun k => ?_, fun j => ?_⟩
        · rw [segN_append_nonseg (fun o ho => by simp at ho; subst ho; simp [isSegOf, ea])]
          exact hz
        · rw [hloc (fun e => ea (Choice.agent.inj e)) k]; exact hex k
        · rw [hitr j]; exact hit j
    | @fire a h tl k final values atPC owned events =>
      have ea : a ≠ genAgent r bx (32 * (c % 4)) := fun e => by subst e; rw [hp] at atPC; cases atPC
      left
      refine ⟨by simp only [Function.update_of_ne (Ne.symm ea)]; exact hp, ?_, fun k => ?_, fun j => ?_⟩
      · show segN _ final.history = 0
        rw [fireGroup_history events, segN_append_nonseg (fun o ho => by
          obtain ⟨x, -, rfl⟩ := List.mem_map.1 ho; rfl)]
        exact hz
      · rw [hloc (fun e => ea (Choice.agent.inj e)) k]; exact hex k
      · rw [hitr j]; exact hit j
    | deliver outstanding =>
      rw [genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) r0] at outstanding
      simp at outstanding
  · right; left
    cases st with
    | @segment a pc seg mem atPC =>
      have ea : a ≠ genAgent r bx 0 := fun e => by subst e; rw [hn] at atPC; cases atPC
      simp only [Function.update_of_ne (Ne.symm ea)]; exact hn
    | @fire a h tl k final values atPC =>
      have ea : a ≠ genAgent r bx 0 := fun e => by subst e; rw [hn] at atPC; cases atPC
      simp only [Function.update_of_ne (Ne.symm ea)]; exact hn
    | deliver outstanding =>
      rw [genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) r0] at outstanding
      simp at outstanding
  · exact h3 hpos hex

/-- CANDIDATE (round 93, step 1). **`VisX` holds in every run** (`visX_step` from the initial
configuration, where the leader is at its start and the memory is `σ`). -/
theorem genK23_visX (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hTC : T + C + 32 < 2^31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    {r bx c : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1) (hc : c < C) {pc0 : Except String Cursor}
    (hst : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx (32 * (c % 4))) = some pc0)
    (hb : ∀ j < T, ∃ b, (σ.cell (itrAddr N r j (bx - 1))).readAs .bool = some b)
    (hx : ∀ c' < C, ∃ z, (σ.cell (exA r bx (32 * (c' % 4)) (c' / 4))).readAs .int = some z) :
    VisX σ N r bx C c pc0 f := by
  have H : ∀ {s ys f}, Run (genK23Launch plan env σ₀ N E C A T) s ys f → ∀ xs,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s →
      VisX σ N r bx C c pc0 s → VisX σ N r bx C c pc0 f := by
    intro s ys f run
    induction run with
    | nil => exact fun _ _ h => h
    | cons st _ ih =>
      intro xs r0 h
      exact ih (xs ++ [_]) (k23Run_snoc r0 st) (visX_step plan env σ₀ hN hS hTC r0 st hr h1 hbx hc hst hb hx h)
  exact H run [] (.nil _) (.inl ⟨by simp [Launch.initial, hst], by simp [Launch.initial, segN],
    fun _ => rfl, fun _ => rfl⟩)

/-- CANDIDATE (round 93, step 1). **Visibility with values**: in every run from the int32 range whose
trace satisfies `K23LinkB`, when thread 0 of CTA `(r, bx)`, `bx ≥ 1`, is ready at its `qB115` tail,
each cell `channel_prefix_matrix[bx - 1, c]`, `c < C`, holds the double int32 truncation of the
exchange cell `#warp_exchange[0, c / 4]` of the column's leader `32 · (c % 4)` at the initial memory
`σ`. Input premises at `σ`: the `is_token_in_rank` column `bx - 1` holds booleans (`hb`), and the
exchange cells the leaders read hold integers (`hx`); size premise `T + C + 32 < 2^31`. -/
theorem genK23_vis_x (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) (hTC : T + C + 32 < 2^31)
    {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) {r bx c : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1) (hc : c < C)
    (hb : ∀ j < T, ∃ b, (σ.cell (itrAddr N r j (bx - 1))).readAs .bool = some b)
    (hx : ∀ c' < C, ∃ z, (σ.cell (exA r bx (32 * (c' % 4)) (c' / 4))).readAs .int = some z)
    (h0 : f.pc (genAgent r bx 0) = some (.ready (.ok (qB115 N E C A T r bx 0)))) :
    ∃ z, (σ.cell (exA r bx (32 * (c % 4)) (c / 4))).readAs .int = some z ∧
      f.mem.cell (cpmA C r (bx - 1) c) = VeriTile.Triton.MemCell.of .int (nw (nw z)) := by
  have htx : 32 * (c % 4) < 128 := by omega
  -- thread 0 is past its return
  have hnc : noColStore (Statement.subsL (qB115 N E C A T r bx 0).code) = Bool.true := by
    rw [show (qB115 N E C A T r bx 0).code = (bxRestW 0).drop 3 from rfl]
    decide +kernel
  obtain ⟨jr, hjri, hjr⟩ : RetBefore (genAgent r bx 0) r bx f.history f.history.length := by
    rcases (genK23_stageInv plan env σ₀ hN hS hr h1 hbx (by norm_num) run).pc _ h0 with
      ⟨pc, e, hs0, -⟩ | (e | e) | (e | ⟨-, hret⟩)
    · cases e
      exact absurd hs0 (genK23_start_ne_code plan env σ₀ hN hr hbx (by norm_num) hnc)
    · cases e
    · cases e
    · cases e
    · exact hret
  obtain ⟨ob, hob, heb, -⟩ := genK23_prog_of_event plan env σ₀ run
    (by intro t' e; rw [half1_eq] at e; cases e) hjr
  have trB := trace_split_at hob
  rw [heb] at trB
  simp only [Option.toList_some, List.singleton_append] at trB
  have ord := genK23_order114 plan env σ₀ hN hS hP hNE hro hR run hlink hr h1 hbx trB (32 * (c % 4)) htx
  obtain ⟨ia, -, hia⟩ := mem_take_filterMap ord
  obtain ⟨oa, hoa, hea, hpa⟩ := genK23_prog_of_event plan env σ₀ run
    (by intro t' e; rw [half0_eq] at e; cases e) hia
  have hio : isIssOf (genAgent r bx (32 * (c % 4))) oa = Bool.true := by
    cases oa with
    | segment => simp [Occurrence.event?] at hea
    | delivered => simp [Occurrence.program?] at hpa
    | issued b x => simp only [Occurrence.program?, Option.some.injEq] at hpa; simp [isIssOf, hpa]
  have hpos : 0 < segN (genAgent r bx (32 * (c % 4))) f.history := by
    have h1' := (Run.altInv run (genAgent r bx (32 * (c % 4)))).iss ia oa hoa hio
    have hm : segN (genAgent r bx (32 * (c % 4))) (f.history.take ia) ≤ segN (genAgent r bx (32 * (c % 4))) f.history :=
      (List.take_prefix _ _).sublist.countP_le
    omega
  obtain ⟨pc0, hst⟩ : ∃ pc0, (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx (32 * (c % 4))) = some pc0 := by
    cases oa with
    | issued b x =>
      simp only [Occurrence.program?, Option.some.injEq] at hpa
      subst hpa
      obtain ⟨h, t, k, hw, -⟩ := (run_reach run).2 _ (List.mem_of_getElem? hoa)
      exact pcReach_started hw
    | _ => simp [isIssOf] at hio
  rcases genK23_visX plan env σ₀ hN hS hTC run hr h1 hbx hc hst hb hx with ⟨-, hz, -⟩ | hn | ⟨-, hex⟩
  · omega
  · rw [h0] at hn; cases hn
  · exact hex

/-! ## Step 1 (d): the `_x` twins of the tail theorems, without `K23CpmIn` -/

/-- CANDIDATE (round 93, step 1). **Twin of `genK23_tailB_seg0` without `K23CpmIn`**: in every run
from the int32 range whose trace satisfies `K23LinkB`, under `K23ExchCounts` and the
`is_token_in_rank` boolean premise at the initial memory and `T + C + 32 < 2^31`, when thread 0 of
CTA `(r, bx)`, `bx ≥ 1`, is ready at `qB115`, its tail segment runs at the current memory, leaves the
prefix sums in row `bx - 1` and changes no other region (`genK23_vis_x`, `k23CpmIn_of_exch`). -/
theorem genK23_tailB_seg0_x (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) (hTC : T + C + 32 < 2^31)
    {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) {r bx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1)
    (hb : ∀ j < T, ∃ b, (σ.cell (itrAddr N r j (bx - 1))).readAs .bool = some b)
    (hX : K23ExchCounts C T r bx σ)
    (h0 : f.pc (genAgent r bx 0) = some (.ready (.ok (qB115 N E C A T r bx 0)))) :
    ∃ m, (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx 0)).segment
        (.ok (qB115 N E C A T r bx 0))).run f.mem = some m ∧
      (∃ z : Nat → Int, (∀ j < C, (f.mem.cell (cpmA C r (bx - 1) j)).readAs .int = some (z j)) ∧
        ∀ j < C, ∃ v, (m.cell (cpmA C r (bx - 1) j)).readAs .int = some v ∧ nw v = psum (fun j => nw (z j)) (j + 1)) ∧
      ∀ p : Addr, p.region ≠ ⟨"channel_prefix_matrix"⟩ → m.cell p = f.mem.cell p := by
  have hx : ∀ c' < C, ∃ z, (σ.cell (exA r bx (32 * (c' % 4)) (c' / 4))).readAs .int = some z := by
    obtain ⟨v, hv, -⟩ := hX
    exact fun c' hc' => ⟨_, hv c' hc'⟩
  exact genK23_tailB_seg0 plan env σ₀ hr h1 hbx hS.2.2.2.1 f.mem
    (k23CpmIn_of_exch (fun c hc => genK23_vis_x plan env σ₀ hN hS hP hNE hro hTC hR run hlink hr h1 hbx hc hb hx h0) hX)

/-- CANDIDATE (round 93, step 1). **Twin of `genK23_tailB_walk0` without `K23CpmIn`**, under the
premises of `genK23_tailB_seg0_x`: the walk from `qB115` at the current memory runs the tail to the
end with nothing left, leaves the prefix sums in row `bx - 1` and changes no other region. -/
theorem genK23_tailB_walk0_x (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) (hTC : T + C + 32 < 2^31)
    {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) {r bx : Nat} (hr : r < N) (h1 : 1 ≤ bx) (hbx : bx < N + 1)
    (hb : ∀ j < T, ∃ b, (σ.cell (itrAddr N r j (bx - 1))).readAs .bool = some b)
    (hX : K23ExchCounts C T r bx σ)
    (h0 : f.pc (genAgent r bx 0) = some (.ready (.ok (qB115 N E C A T r bx 0))))
    {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading} {lib : Ops.Library} :
    ∃ m, (Nested.walk ctx layout (qB115 N E C A T r bx 0) lib).run ((qB115 N E C A T r bx 0).frame f.mem) =
        .ok ({(qB115 N E C A T r bx 0).frame f.mem with memory := m}, []) ∧
      (∃ z : Nat → Int, (∀ j < C, (f.mem.cell (cpmA C r (bx - 1) j)).readAs .int = some (z j)) ∧
        ∀ j < C, ∃ v, (m.cell (cpmA C r (bx - 1) j)).readAs .int = some v ∧ nw v = psum (fun j => nw (z j)) (j + 1)) ∧
      ∀ p : Addr, p.region ≠ ⟨"channel_prefix_matrix"⟩ → m.cell p = f.mem.cell p := by
  have hx : ∀ c' < C, ∃ z, (σ.cell (exA r bx (32 * (c' % 4)) (c' / 4))).readAs .int = some z := by
    obtain ⟨v, hv, -⟩ := hX
    exact fun c' hc' => ⟨_, hv c' hc'⟩
  exact genK23_tailB_walk0 hbx h1 hS.2.2.2.1 f.mem
    (k23CpmIn_of_exch (fun c hc => genK23_vis_x plan env σ₀ hN hS hP hNE hro hTC hR run hlink hr h1 hbx hc hb hx h0) hX)

end VeriTile.Bench.DeepEP.GeneratedK23
