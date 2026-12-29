import bench.tilelang.deepep_v1.GeneratedK23ChanPost

/-! # #2597 K23, round 91H: `hch` under DL-172 `SumUniform` alone (option (b) of review 8184272938)

UNSIGNED, CANDIDATE, NO CLAIM. Every theorem here is new; no earlier statement, signed text,
frozen definition, ledger value or limits state changes. Every new name starts with `genK23Q2`,
`K23Q2` or `k23Q2`, apart from the reviewer's witness names `rvH_shfl` and `rvH_witness`. A new
module on `-89H`; the `bench.tilelang.deepep_v1.+` glob picks it up.

**Why.** Round 90H's premise `K23QShfl` says the `DD:111` exchange cell holds the channel's count.
That is DL-172's `SumUniform` at the `DD:111` `warp_reduce_sum` site (the cell holds the warp sum of
the 32 lanes' operands `cnt[0]`) plus an assumption: the lanes' `DD:104`–`DD:110` counts sum to the
channel count. This file proves the second part from the code and keeps only the first.

**The premise `K23Q2Sum`** is `WarpShuffle.SumUniform` (DL-172, from DL-158's `Faithful` by
`WarpShuffle.faithful_sum`) at site `0` of every CTA `(s, d + 1)`, with
- `cell t 0 k` = the int in thread `t`'s exchange cell `#warp_exchange[0, k]` at the initial memory
  (`-1` if the cell holds no int, so the premise also says it holds one: a warp sum of counts is
  never `-1`);
- `operand t 0 k` = lane `t % 32`'s `cnt[0]` at its `k`-th `DD:111` occurrence, the channel
  `t / 32 + 4 k` (`k23Q2Lane`), which `genK23Q2_iterC_operand` shows the code leaves in `cnt[0]`.
Only the occurrences a thread reaches are constrained: threads `t < 128` and channels
`t / 32 + 4 k < C`; elsewhere both sides are `0`.

**The proof.**
- `genK23Q2_lane_run`: the `DD:109`–`DD:110` lane loop adds, to `cnt[0]`, the number of tokens
  `s + l + 32 k < e` with `is_token_in_rank[·, d]` true (`k23Q2LaneAt`).
- `genK23Q2_iterC_operand`: in the iteration of channel `c`, `DD:103`–`DD:110` run and leave
  `cnt[0] = k23Q2Lane … c l` at the `DD:111` site.
- `genK23Q2_lane_sum`: the 32 lane counts of a channel sum to `k23IChCount` (each token of the
  channel's range is counted by the lane `(t - start) % 32`).
- `genK23Q2_shfl`: `K23Q2Sum` gives round 90H's `K23QShfl`, and `genK23Q2_chanOut` is
  `genK23Q_chanOut` with `K23Q2Sum` in place of `K23QShfl`.

**Logical strength.** As a proposition `K23Q2Sum` is not weaker than `K23QShfl`: it constrains the
exchange cells of all 32 lanes, while the `DD:113` store reads only the elected lane's. It assumes
less: it is DL-172's declared premise instantiated at the site, with no claim about the lane loops.

**Witnesses** (§5): the reviewer's `rvH_shfl` / `rvH_witness` at `itrBool oneMem` (count `1`, the
cells' default `1`), and `genK23Q2_witness` at `k23Q2MemZ` (count `1`, default `0`), on a completion
run (`genK23Q2F_N2_complete`, round 89F's run with the memory as a parameter): there the
`channel_prefix_matrix` cells change from `0` to `1`.
-/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap
open VeriTile.Bench.TileScaleDeepEPV1 VeriTile.Bench.TileScaleDeepEPV1Combine

/-! ## 1. The lane counts and the premise -/

/-- Round 91H. **The count of lane `l`** of the lane loop `DD:109`–`DD:110` over `[s, e)`: the
tokens `s + l + 32 k < e` with `is_token_in_rank[·, d]` true on rank `r`, in loop order. -/
def k23Q2LaneAt (N r d s l e : Nat) (σ : DistState) : Nat :=
  ∑ k ∈ Finset.range ((e - (s + l) + 32 - 1) / 32),
    if EndToEndK22Extended.readBoolCell (σ.cell (itrAddr N r (s + l + 32 * k) d)) then 1 else 0

/-- Round 91H. Lane `l`'s count of channel `c` (`DD:104`–`DD:110`, the channel's token range). -/
def k23Q2Lane (N C T : Nat) (σ : DistState) (s d c l : Nat) : Nat :=
  k23Q2LaneAt N s d (MemoryRoutedK23K25.k23TokenStart C T c) l (MemoryRoutedK23K25.k23TokenEnd C T c) σ

/-- Round 91H. The DL-158 operand of site `0` (`DD:111`) of CTA `(s, d + 1)`: thread `t`'s
`cnt[0]` at its occurrence `k`, the channel `t / 32 + 4 k`; `0` at an occurrence not reached. -/
def k23Q2Op (N C T : Nat) (σ : DistState) (s d : Nat) : Nat → Nat → Nat → Int := fun t _ k =>
  if t < 128 ∧ t / 32 + 4 * k < C then ((k23Q2Lane N C T σ s d (t / 32 + 4 * k) (t % 32) : Nat) : Int) else 0

/-- Round 91H. The DL-158 cell of site `0` of CTA `(s, bx)`: the int in thread `t`'s exchange
cell `#warp_exchange[0, k]` at `σ` (`-1` if it holds none); `0` at an occurrence not reached. -/
def k23Q2Cell (C : Nat) (σ : DistState) (s bx : Nat) : Nat → Nat → Nat → Int := fun t _ k =>
  if t < 128 ∧ t / 32 + 4 * k < C then ((σ.cell (exA s bx t k)).readAs .int).getD (-1) else 0

/-- **Named premise `K23Q2Sum N C T σ` (DL-172 `SumUniform` at `DD:111`; for the owner).** On every
rank `s < N` and CTA `d + 1` (`d < N`), the `DD:111` `T.warp_reduce_sum` site `0` is warp-uniform
in the sense of `WarpShuffle.SumUniform`: at each occurrence a thread reaches, every lane's exchange
cell at the initial memory `σ` holds the sum of the 32 lanes' operands `cnt[0]` (`k23Q2Op`).
Nothing about the lane loops is assumed: their values are proved (`genK23Q2_iterC_operand`).

Limits-row draft (round 91H; not entered, the owner decides):
| row | kind | statement | why | where |
|---|---|---|---|---|
| K23 `DD:111` warp sum | named premise (declared) | `K23Q2Sum N C T σI`: DL-172 `SumUniform` at the K23 `DD:111` site: at each reached occurrence every lane's exchange cell holds the warp sum of the 32 lanes' `cnt[0]` | the shuffle reduction is not simulated (DL-158/DL-172); the lane counts and their sum to the channel count are proved (`genK23Q2_iterC_operand`, `genK23Q2_lane_sum`) | `GeneratedK23ChanPost2.lean` §1; `genK23Q2_chanOut` |
-/
def K23Q2Sum (N C T : Nat) (σ : DistState) : Prop :=
  ∀ s d, s < N → d < N → WarpShuffle.SumUniform (k23Q2Cell C σ s (d + 1)) (k23Q2Op N C T σ s d) 0

/-! ## 2. The lane loop from the code -/

open private intBound from VeriTile.TileLang.Exec.Stmt in
open private Expr.binary Expr.intOf Expr.signed Expr.int32 from VeriTile.TileLang.DSL.Expr in
/-- CANDIDATE (round 91H). **The lane loop `DD:109`–`DD:110` counts.** Under the premises of 86's
`lane_run`, the promoted lane loop succeeds, changes only the cell `A` of `cnt`, and leaves in it
`x` plus lane `l`'s count `k23Q2LaneAt N r d s l e` at the loop's first memory. -/
theorem genK23Q2_lane_run {ctx : Worker} {lib : Ops.Library} {G : Expr.Frame} {N T r d s l e : Nat} {A : Addr} {x : Int}
    (hcnt : G.names.lookup `cnt = some (.region ⟨A, Expr.denseAxes [1], .int, Bool.false⟩))
    (hit : G.names.lookup `is_token_in_rank = some (.region (view r "is_token_in_rank" [T, N] .bool)))
    (hd : G.names.lookup `dst_rank = some (.integer (d : Int)))
    (hts : G.names.lookup `token_start_idx = some (.integer (s : Int)))
    (hl : G.names.lookup `lane_id = some (.integer (l : Int)))
    (hte : G.names.lookup `token_end_idx = some (.integer (e : Int)))
    (hi : `i ∉ G.fixed) (hsl : s + l < 2^31) (he : e ≤ T) (hdN : d < N)
    (hx : G.memory.cell A = VeriTile.Triton.MemCell.of .int x) (hx0 : 0 ≤ x) (hxT : x + T < 2^31)
    (hA : ∀ j, itrAddr N r j d ≠ A)
    (hb : ∀ j < T, ∃ b, (G.memory.cell (itrAddr N r j d)).readAs .bool = some b) :
    ∃ m, (stmtFx ctx lane110P lib).run G = .ok {G with memory := m} ∧
      (∀ q, q ≠ A → m.cell q = G.memory.cell q) ∧
      m.cell A = VeriTile.Triton.MemCell.of .int (x + ((k23Q2LaneAt N r d s l e G.memory : Nat) : Int)) := by
  have c0 : (-2147483648 : Int) ≤ (s : Int) + l := by omega
  have c1 : (s : Int) + l < 2147483648 := by omega
  have h1 : intBound G (.binary .add (.ident `token_start_idx) (.ident `lane_id)) = .ok ((s + l : Nat) : Int) := by
    have : Expr.eval G (.binary .add (.ident `token_start_idx) (.ident `lane_id)) = .ok (.integer ((s : Int) + l)) := by
      rw [eval_add, eval_ident hts, eval_ident hl, ok_bind', ok_bind']; exact binary_add c0 c1
    simp [intBound, this, bind, Except.bind, pure, Except.pure]
  have h2 : intBound G (.ident `token_end_idx) = .ok (e : Int) := by
    simp [intBound, Expr.eval, hte, bind, Except.bind, pure, Except.pure]
  have h3 : intBound G (.integer 32) = .ok ((32 : Nat) : Int) := by
    have : Expr.eval G (.integer 32) = .ok (.integer ((32 : Nat) : Int)) := eval_int (by norm_num)
    simp [intBound, this, bind, Except.bind, pure, Except.pure]
  have hp := loopPlan_ser (B := [dd110P]) h1 h2 h3 (by norm_num) hi
  have hrun : (stmtFx ctx lane110P lib).run G =
      (Fx.iter (fun b => Fx.scope b (stmtsFx ctx [dd110P] lib))
        ((List.range ((e - (s + l) + 32 - 1) / 32)).map fun k =>
          [(`i, Expr.Scalar.integer ((s + l + 32 * k : Nat) : Int))])).run G := by
    show (match lane110P.loopForm with
      | .ok l => Fx.cond (loopPlan · l) (planReads · l) fun plan =>
          Fx.iter (fun b => Fx.scope b (stmtsFx ctx [dd110P] lib)) plan
      | .error e => Fx.fail e).run G = _
    rw [lane_lf]
    show loopPlan G _ >>= _ = _
    rw [hp]
    rfl
  let f : Nat → Nat := fun k =>
    if EndToEndK22Extended.readBoolCell (G.memory.cell (itrAddr N r (s + l + 32 * k) d)) then 1 else 0
  let P : Nat → Expr.Frame → Prop := fun i F => ∃ m, F = {G with memory := m} ∧
    (∀ q, q ≠ A → m.cell q = G.memory.cell q) ∧
    m.cell A = VeriTile.Triton.MemCell.of .int (x + ((∑ k ∈ Finset.range i, f k : Nat) : Int))
  have hstep : ∀ i, 0 ≤ i → i < 0 + (e - (s + l) + 32 - 1) / 32 → ∀ F, P i F →
      ∃ F', (Fx.scope [(`i, Expr.Scalar.integer ((s + l + 32 * i : Nat) : Int))]
        (stmtsFx ctx [dd110P] lib)).run F = .ok F' ∧ P (i + 1) F' := by
    rintro i - hiK F ⟨m, rfl, hq, hy⟩
    have hv : s + l + 32 * i < T := by omega
    obtain ⟨b, hb'⟩ := hb _ hv
    have hb'' : (m.cell (itrAddr N r (s + l + 32 * i) d)).readAs .bool = some b := by
      rw [hq _ (hA _)]; exact hb'
    have hfi : f i = if b then 1 else 0 := by
      simp only [f, EndToEndK22Extended.readBoolCell, hb', Option.getD_some]
    have hsle : ∑ k ∈ Finset.range i, f k ≤ i := by
      calc _ ≤ ∑ _k ∈ Finset.range i, 1 := Finset.sum_le_sum fun k _ => by simp only [f]; split <;> omega
        _ = i := by simp
    have hK : (e - (s + l) + 32 - 1) / 32 ≤ T := by omega
    have hy0 : 0 ≤ x + ((∑ k ∈ Finset.range i, f k : Nat) : Int) := by omega
    have hy1 : x + ((∑ k ∈ Finset.range i, f k : Nat) : Int) + 1 < 2^31 := by omega
    refine ⟨_, iterL_step hcnt hit hd hv hdN hy hy0 hy1 hb'', _, rfl,
      fun q hqA => by rw [DistState.cell_putCell_ne _ hqA, hq q hqA], ?_⟩
    rw [DistState.cell_putCell, Finset.sum_range_succ, hfi]
    cases b <;> simp [add_assoc]
  obtain ⟨g', hg', m, rfl, hq, hy⟩ := fxIter_idx (fun b => Fx.scope b (stmtsFx ctx [dd110P] lib))
    (fun k => [(`i, Expr.Scalar.integer ((s + l + 32 * k : Nat) : Int))]) P
    ((e - (s + l) + 32 - 1) / 32) 0 G hstep ⟨G.memory, rfl, fun _ _ => rfl, by simpa using hx⟩
  refine ⟨m, hrun.trans (by rw [List.range_eq_range']; exact hg'), hq, ?_⟩
  rw [hy, Nat.zero_add]
  rfl

/-- CANDIDATE (round 91H). **The operand of the `DD:111` site, from the code.** In the iteration of
channel `c` of the channel loop, `DD:103`–`DD:110` (the first six statements of `chanBody`) run, and
at the `DD:111` site `cnt[0]` holds lane `l`'s count `k23Q2Lane … m r d c l` of the channel's token
range `[k23TokenStart C T c, k23TokenEnd C T c)` at the iteration's memory `m`. -/
theorem genK23Q2_iterC_operand {N E C T r bx tx w l d c : Nat} {lib : Ops.Library} {g : Expr.Frame} {m : DistState}
    (hg : ChanFrame g N C T r bx tx w l d) (hc : c < C) (hTC : T + C + 32 < 2^31) (hdN : d < N) (hl32 : l < 32)
    (hb : ∀ j < T, ∃ b, (m.cell (itrAddr N r j d)).readAs .bool = some b) :
    ∃ m6, (stmtsFx (genArgs N E C T r bx tx).worker ((chanBody tx).take 6) lib).run (cE0 g m c) =
        .ok {cE4 N E C T r bx tx g m c (MemoryRoutedK23K25.k23TokensPerChannel C T)
          (MemoryRoutedK23K25.k23TokenStart C T c) (MemoryRoutedK23K25.k23TokenEnd C T c) with memory := m6} ∧
      m6.cell (cntRegion N E C T r bx tx).base =
        VeriTile.Triton.MemCell.of .int ((k23Q2Lane N C T m r d c l : Nat) : Int) := by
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
  have e1 : MemoryRoutedK23K25.k23TokensPerChannel C T = q := by rw [hq]; rfl
  have e2 : MemoryRoutedK23K25.k23TokenStart C T c = s0 := by
    rw [hs0, ← e1]; rfl
  have e3 : MemoryRoutedK23K25.k23TokenEnd C T c = e0 := by
    rw [he0, ← e2, ← e1]; rfl
  rw [e1, e2]
  unfold k23Q2Lane
  rw [e2, e3]
  have hA : ∀ j, itrAddr N r j d ≠ (cntRegion N E C T r bx tx).base := fun j => by simp [itrAddr, cntRegion]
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
  obtain ⟨m6, h6, -, hy6⟩ := genK23Q2_lane_run (ctx := (genArgs N E C T r bx tx).worker) (lib := lib)
    (G := {cE4 N E C T r bx tx g m c q s0 e0 with
      memory := m.putCell (cntRegion N E C T r bx tx).base (VeriTile.Triton.MemCell.of .int 0)})
    (A := (cntRegion N E C T r bx tx).base) (x := 0)
    lk_head (lk rfl (lk rfl (lk rfl (lk rfl (lk rfl hg.itr))))) (lk rfl (lk rfl (lk rfl (lk rfl (lk rfl hg.dst)))))
    (lk rfl (lk rfl lk_head)) (lk rfl (lk rfl (lk rfl (lk rfl (lk rfl hg.lane))))) (lk rfl lk_head)
    (nfx_cons rfl (nfx_cons rfl hg.fxi)) (by omega) he0T hdN (DistState.cell_putCell _ _ _) le_rfl (by omega) hA
    (fun j hj => by rw [DistState.cell_putCell_ne _ (hA j)]; exact hb j hj)
  have hlane : k23Q2LaneAt N r d s0 l e0 (m.putCell (cntRegion N E C T r bx tx).base (VeriTile.Triton.MemCell.of .int 0)) =
      k23Q2LaneAt N r d s0 l e0 m := by
    unfold k23Q2LaneAt
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [DistState.cell_putCell_ne _ (hA _)]
  refine ⟨m6, ?_, ?_⟩
  · show (stmtsFx (genArgs N E C T r bx tx).worker [s103, s104, s105, cntAlloc, s106, lane110P] lib).run (cE0 g m c) = _
    rw [stmtsFx_cons_run, r1, ok_bind', stmtsFx_cons_run, r2, ok_bind', stmtsFx_cons_run, r3, ok_bind',
      stmtsFx_cons_run, r4, ok_bind', stmtsFx_cons_run, r5, ok_bind', stmts_single, h6]
  · rw [hy6, zero_add, ← hlane]

/-! ## 3. The 32 lane counts sum to the channel count -/

/-- Round 91H. Lane `l`'s loop count is the count over the tokens `t` of `[s, e)` with
`(t - s) % 32 = l`. -/
theorem genK23Q2_laneAt_filter (N r d s l e : Nat) (σ : DistState) (hl : l < 32) :
    k23Q2LaneAt N r d s l e σ = ∑ t ∈ (Finset.Ico s e).filter (fun t => (t - s) % 32 = l),
      if EndToEndK22Extended.readBoolCell (σ.cell (itrAddr N r t d)) then 1 else 0 := by
  unfold k23Q2LaneAt
  apply Finset.sum_nbij' (fun k => s + l + 32 * k) (fun t => (t - s) / 32)
  · intro k hk
    simp only [Finset.mem_range, Finset.mem_filter, Finset.mem_Ico] at hk ⊢
    omega
  · intro t ht
    simp only [Finset.mem_range, Finset.mem_filter, Finset.mem_Ico] at ht ⊢
    omega
  · intro k _
    show (s + l + 32 * k - s) / 32 = k
    omega
  · intro t ht
    simp only [Finset.mem_filter, Finset.mem_Ico] at ht
    show s + l + 32 * ((t - s) / 32) = t
    omega
  · intro k _
    rfl

/-- CANDIDATE (round 91H). **The lane counts sum to the channel count**: the 32 lanes' `DD:104`–`DD:110`
counts of channel `c` add up to `k23IChCount … c`, the count of `is_token_in_rank[t, d]` over the
channel's token range. -/
theorem genK23Q2_lane_sum (N C T : Nat) (σ : DistState) (s d c : Nat) :
    ∑ l ∈ Finset.range 32, k23Q2Lane N C T σ s d c l = k23IChCount N C T σ s d c := by
  unfold k23Q2Lane
  rw [Finset.sum_congr rfl fun l hl => genK23Q2_laneAt_filter _ _ _ _ _ _ _ (Finset.mem_range.1 hl)]
  rw [Finset.sum_fiberwise_of_maps_to (g := fun t => (t - MemoryRoutedK23K25.k23TokenStart C T c) % 32)
    (fun t _ => Finset.mem_range.2 (Nat.mod_lt _ (by norm_num)))]
  rfl

theorem genK23Q2_finRange_sum (g : Nat → Int) :
    ((List.finRange 32).map fun j : Fin 32 => g (j : Nat)).sum = ∑ j ∈ Finset.range 32, g j := by
  rw [← Fin.sum_univ_eq_sum_range, ← List.ofFn_eq_map, List.sum_ofFn]

/-- Round 91H. The warp sum of the operands of warp `w` at occurrence `k` is the count of channel
`w + 4 k` when the warp reaches it, and `0` otherwise. -/
theorem genK23Q2_op_sum (N C T : Nat) (σ : DistState) (s d w k : Nat) :
    ∑ j ∈ Finset.range 32, k23Q2Op N C T σ s d (32 * w + j) 0 k =
      if w < 4 ∧ w + 4 * k < C then ((k23IChCount N C T σ s d (w + 4 * k) : Nat) : Int) else 0 := by
  have hw : ∀ j ∈ Finset.range 32, (32 * w + j) / 32 = w ∧ (32 * w + j) % 32 = j ∧ (32 * w + j < 128 ↔ w < 4) :=
    fun j hj => by have := Finset.mem_range.1 hj; omega
  split_ifs with h
  · rw [← genK23Q2_lane_sum, Nat.cast_sum]
    refine Finset.sum_congr rfl fun j hj => ?_
    obtain ⟨h1, h2, h3⟩ := hw j hj
    simp only [k23Q2Op, h1, h2]
    rw [if_pos ⟨h3.2 h.1, h.2⟩]
  · refine Finset.sum_eq_zero fun j hj => ?_
    obtain ⟨h1, -, h3⟩ := hw j hj
    simp only [k23Q2Op, h1]
    rw [if_neg (fun h' => h ⟨h3.1 h'.1, h'.2⟩)]

/-! ## 4. `K23QShfl` from `SumUniform`, and `hch` -/

/-- CANDIDATE (round 91H). **`SumUniform` gives round 90H's `K23QShfl`**: with the lane sum
(`genK23Q2_op_sum`), the elected lane `32 (c % 4)`'s exchange cell at occurrence `c / 4` holds the
int of the channel count. -/
theorem genK23Q2_shfl {N C T : Nat} {σ : DistState} (h : K23Q2Sum N C T σ) : K23QShfl N C T σ := by
  intro s d c hs hd hc
  have e := (h s d hs hd (c % 4) ⟨0, by norm_num⟩ (c / 4)).trans
    (genK23Q2_finRange_sum (fun n => k23Q2Op N C T σ s d (32 * (c % 4) + n) 0 (c / 4)))
  rw [genK23Q2_op_sum, if_pos ⟨Nat.mod_lt _ (by norm_num), by omega⟩,
    show c % 4 + 4 * (c / 4) = c by omega] at e
  simp only [k23Q2Cell, Nat.add_zero] at e
  rw [if_pos (show 32 * (c % 4) < 128 ∧ 32 * (c % 4) / 32 + 4 * (c / 4) < C by omega)] at e
  cases hv : (σ.cell (exA s (d + 1) (32 * (c % 4)) (c / 4))).readAs .int with
  | none => rw [hv] at e; simp at e
  | some v => rw [hv] at e; simp only [Option.getD_some] at e; rw [e]

/-- CANDIDATE (round 91H). **`hch` (`K23IChanOut`) under DL-172 `SumUniform` alone**: the twin of
`genK23Q_chanOut` with `K23Q2Sum` in place of `K23QShfl`. Premises: `K23Q2Sum` (named, DL-172), the
`is_token_in_rank` boolean cells `hb`, `K23Sizes`, `hTC`, `hσ`, `K23Plan`, `N ≤ E`, `K23Roster`,
`K23Range` (all as in `genK23Q_chanOut`). -/
theorem genK23Q2_chanOut (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hS : K23Sizes N E C A T) (hσ : σ₀.numRanks = N) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) (hTC : T + C + 32 < 2^31)
    {σI : DistState} (hR : K23Range N E A B σI) (hsu : K23Q2Sum N C T σI)
    (hb : ∀ s d, s < N → d < N → ∀ j < T, ∃ b, (σI.cell (itrAddr N s j d)).readAs .bool = some b) :
    K23IChanOut plan env σ₀ N E C A T σI :=
  genK23Q_chanOut plan env σ₀ hS hσ hP hNE hro hTC hR (genK23Q2_shfl hsu) hb

/-- CANDIDATE (round 91H). **`k23Wrap_implementsAll_mapped` without `hch`, under `K23Q2Sum`**: the
twin of `genK23Q_implementsAll_mapped` with `K23Q2Sum` in place of `K23QShfl` (`hros`, `hd`, `hf`,
`hin`, `hout` stay open). -/
theorem genK23Q2_implementsAll_mapped (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (R : MoERouting N T) (hC : 0 < C) {σI : DistState} (hg : K23GridRank env N)
    (hros : ∀ s sched f, Run (genK23Launch plan env σ₀ N E C A T)
      ((genK23Launch plan env σ₀ N E C A T).initial s) sched f →
      RosterDiscipline (genK23Launch plan env σ₀ N E C A T) f.trace)
    (hd : DRF (genK23Launch plan env σ₀ N E C A T) σI)
    (hf : ∀ sched f, Run (genK23Launch plan env σ₀ N E C A T)
      ((genK23Launch plan env σ₀ N E C A T).initial σI) sched f →
      ¬ Fault (genK23Launch plan env σ₀ N E C A T) f)
    (hin : K23IInput N (k23ICount R) σI)
    (hout : K23ICta0Out plan env σ₀ N E C A T (k23ICount R) σI)
    (hS : K23Sizes N E C A T) (hσ : σ₀.numRanks = N) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) (hTC : T + C + 32 < 2^31)
    (hR : K23Range N E A B σI) (hsu : K23Q2Sum N C T σI)
    (hb : ∀ s d, s < N → d < N → ∀ j < T, ∃ b, (σI.cell (itrAddr N s j d)).readAs .bool = some b) :
    ImplementsAll (k23WrapLaunch plan env σ₀ N E C A T) σI (fun f =>
      NotifyRepairContract.AfterNotifyDispatchState N T R (k23IView (k23IAddr N C) f.mem) ∧
      ∀ (c : Fin C) (s d : Fin N),
        (k23IView (MemoryRoutedK23K25.deepepChainAddrMap N C) f.mem).cell
            (MemoryRoutedK23K25.chPrefixAddr s.val d.val c.val) =
          .of .nat (MemoryRoutedK23K25.memK23ChPrefixSum
            (k23IView (MemoryRoutedK23K25.deepepChainAddrMap N C) σI) C T s.val d.val c.val)) :=
  genK23Q_implementsAll_mapped plan env σ₀ R hC hg hros hd hf hin hout hS hσ hP hNE hro hTC hR
    (genK23Q2_shfl hsu) hb

/-! ## 5. Witnesses -/

/-- Round 91H. `K23Q2Sum` holds when every reached exchange cell holds the int of its channel's
count (the lane sum, `genK23Q2_op_sum`). -/
theorem genK23Q2_sum_of {N C T : Nat} {σ : DistState}
    (h : ∀ s d t k, s < N → d < N → t < 128 → t / 32 + 4 * k < C →
      (σ.cell (exA s (d + 1) t k)).readAs .int = some ((k23IChCount N C T σ s d (t / 32 + 4 * k) : Nat) : Int)) :
    K23Q2Sum N C T σ := by
  intro s d hs hd w l k
  refine Eq.trans ?_ (genK23Q2_finRange_sum (fun n => k23Q2Op N C T σ s d (32 * w + n) 0 k)).symm
  rw [genK23Q2_op_sum]
  have h1 : (32 * w + l) / 32 = w := by omega
  simp only [k23Q2Cell, h1]
  by_cases hg : w < 4 ∧ w + 4 * k < C
  · rw [if_pos ⟨by omega, hg.2⟩, if_pos hg, h s d _ k hs hd (by omega) (by rw [h1]; exact hg.2), h1]
    rfl
  · rw [if_neg (fun h' => hg ⟨by omega, h'.2⟩), if_neg hg]

/-- Round 91H. At `N = 2` (`C = T = 1`) the count of channel `0` is the boolean of the one cell
`is_token_in_rank[0, d]`. -/
theorem genK23Q2_count21 (σ : DistState) (s d : Nat) :
    k23IChCount 2 1 1 σ s d 0 =
      if EndToEndK22Extended.readBoolCell (σ.cell (itrAddr 2 s 0 d)) then 1 else 0 := by
  unfold k23IChCount
  rw [show MemoryRoutedK23K25.k23TokenStart 1 1 0 = 0 from rfl, show MemoryRoutedK23K25.k23TokenEnd 1 1 0 = 1 from rfl,
    Nat.Ico_zero_eq_range, Finset.range_one, Finset.sum_singleton]
  rfl

/-- Round 91H (reviewer's scratch witness of review 8184272938). **`K23QShfl` holds at
`itrBool oneMem`** (`N = 2`, `C = T = 1`): the count of channel `0` is `1` and the exchange cells
hold int `1`. -/
theorem rvH_shfl : K23QShfl 2 1 1 (itrBool oneMem) := by
  intro s d c hs hd hc
  obtain rfl : c = 0 := by omega
  rw [genK23Q2_count21, itrBool_ne _ (by simp [exA])]
  simp [itrBool, itrAddr, oneMem]

/-- Round 91H (reviewer's scratch witness of review 8184272938). **`genK23Q_done` fires at
`N = 2`**: on round 89F's completion run from `itrBool oneMem`, every thread of the CTAs `bx ≥ 1`
finishes, so `K23QDone` gives `channel_prefix_matrix[bx - 1, 0] = 1` on both ranks. -/
theorem rvH_witness (e : Dist.Launch Unit) :
    ∃ sched f, Run (k23L2 e) ((k23L2 e).initial (itrBool oneMem)) sched f ∧
      ∀ r bx, r < 2 → 1 ≤ bx → bx < 2 + 1 →
        f.mem.cell (cpmA 1 r (bx - 1) 0) = VeriTile.Triton.MemCell.of .int 1 := by
  obtain ⟨sched, f, run, -, hfin, -⟩ := genK23F_N2_complete e
  refine ⟨sched, f, run, fun r bx hr h1 hbx => ?_⟩
  have h := (genK23Q_done k23N2Plan (k23N2Env e) k23Mem2 k23N2_sizes k23Mem2_ranks (k23Plan_sat 2 1 1) le_rfl
    (k23N2_roster_sat e k23Mem2) (by norm_num) k23N2_itrOneRange rvH_shfl run hr h1 hbx
    (itrBool_hb _ _ _ _ _) (hfin r bx 0 hr h1 hbx (by norm_num))).2 0 (by norm_num)
  rw [h]
  unfold k23IChPrefix
  rw [Finset.sum_range_one, genK23Q2_count21]
  simp [itrBool, itrAddr]

/-! ### Round 89F's completion run from a memory parameter -/

/-- Round 91H. Phase A of round 89F (`genK23F_phaseA`) with the initial memory `σW` as a parameter;
the proof is 89F's, with `hbW`/`hxW` in place of `itrBool_hb`/`itrBool_oneMem_hx`. -/
theorem genK23Q2F_phaseA (e : Dist.Launch Unit) (σW : DistState)
    (hbW : ∀ r j d, j < 1 → ∃ b, (σW.cell (itrAddr 2 r j d)).readAs .bool = some b)
    (hxW : ∀ r bx tx k, ∃ z, (σW.cell (exA r bx tx k)).readAs .int = some z) : ∀ xs : List (Nat × Nat × Nat), xs.Nodup → (∀ x ∈ xs, x ∈ k23FAll) →
    ∃ sched c, Run (k23L2 e) ((k23L2 e).initial σW) sched c ∧ c.trace = (xs.map k23FArr).reverse ∧
      (∀ x ∈ xs, c.pc (k23FAg x) = some (.ready (.ok (qB114 2 2 1 1 1 x.1 x.2.1 x.2.2)))) ∧
      (∀ b, (∀ x ∈ xs, b ≠ k23FAg x) → c.pc b = ((k23L2 e).initial σW).pc b) ∧
      (∀ q, (∀ x ∈ xs, ¬ StartW 1 x.1 x.2.1 x.2.2 q) → c.mem.cell q = σW.cell q) ∧
      ∀ x ∈ xs, K23FArrPos c.history x
  | [], _, _ => ⟨[], _, .nil _, rfl, fun _ h => absurd h List.not_mem_nil, fun _ _ => rfl, fun _ _ => rfl,
      fun _ h => absurd h List.not_mem_nil⟩
  | x :: xs, hd, hall => by
    obtain ⟨hx, hd'⟩ := List.nodup_cons.1 hd
    obtain ⟨sched, c, run, htr, hq, ho, hm, hpos⟩ :=
      genK23Q2F_phaseA e σW hbW hxW xs hd' (fun y hy => hall y (List.mem_cons_of_mem _ hy))
    have hxA := hall x List.mem_cons_self
    obtain ⟨hr, h1, hbx, htx⟩ := mem_k23FAll.1 hxA
    obtain ⟨p, hs⟩ := k23F_start e hxA
    have hne : ∀ y ∈ xs, k23FAg x ≠ k23FAg y := fun y hy => k23FAg_ne (fun h => hx (h ▸ hy))
    have hpc : c.pc (k23FAg x) = some (.ready (.ok p)) := by
      rw [ho _ hne]
      show Option.map Cursor.ready ((k23L2 e).start _) = _
      rw [hs]; rfl
    have hb : ∀ j < 1, ∃ b, (c.mem.cell (itrAddr 2 x.1 j (x.2.1 - 1))).readAs .bool = some b := by
      intro j hj
      rw [hm _ (fun y _ hw => by
        rcases hw with hw | ⟨-, cc, -, -, hw⟩
        · simp [LocT, itrAddr] at hw
        · simp [itrAddr, cpmA] at hw)]
      exact hbW x.1 j (x.2.1 - 1) hj
    have hxx : ∀ k, ∃ z, (c.mem.cell (exA x.1 x.2.1 x.2.2 k)).readAs .int = some z := by
      intro k
      rw [hm _ (fun y hy hw => by
        rcases hw with hw | ⟨-, cc, -, -, hw⟩
        · have hw' : Space.«local» ⟨x.1, [x.2.1]⟩ x.2.2 = Space.«local» ⟨y.1, [y.2.1]⟩ y.2.2 := hw
          simp only [Space.local.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at hw'
          exact hne y hy (by simp only [k23FAg, hw'.1.1, hw'.1.2, hw'.2])
        · simp [exA, cpmA] at hw)]
      exact hxW _ _ _ k
    obtain ⟨sched', c', run', ht, hp, ho', hm', ⟨ext, hext⟩, i, ia, -, hlt, hi, hia⟩ :=
      genK23F_arrive e run hr h1 hbx htx hs hpc hb hxx
    refine ⟨sched', c', run', ?_, ?_, ?_, ?_, ?_⟩
    · rw [ht, htr, List.map_cons, List.reverse_cons]; rfl
    · intro y hy
      rcases List.mem_cons.1 hy with rfl | hy
      · exact hp
      · rw [ho' _ (hne y hy).symm]; exact hq y hy
    · intro b hb'
      rw [ho' b (hb' x List.mem_cons_self)]
      exact ho b (fun y hy => hb' y (List.mem_cons_of_mem _ hy))
    · intro q hq'
      rw [hm' q (hq' x List.mem_cons_self)]
      exact hm q (fun y hy => hq' y (List.mem_cons_of_mem _ hy))
    · intro y hy
      rcases List.mem_cons.1 hy with rfl | hy
      · exact ⟨i, ia, hlt, hi, hia⟩
      · rw [hext]; exact k23FArrPos_ext (hpos y hy)

/-- Round 91H. Phase B of round 89F (`genK23F_phaseB`) with the initial memory `σW` as a parameter;
the proof is 89F's, with `hbW`/`hxW` in place of `itrBool_hb`/`itrBool_oneMem_hx`. -/
theorem genK23Q2F_phaseB (e : Dist.Launch Unit) (σW : DistState)
    (hbW : ∀ r j d, j < 1 → ∃ b, (σW.cell (itrAddr 2 r j d)).readAs .bool = some b)
    (hxW : ∀ r bx tx k, ∃ z, (σW.cell (exA r bx tx k)).readAs .int = some z) : ∀ ys : List (Nat × Nat × Nat), ys.Nodup → (∀ y ∈ ys, y ∈ k23FAll) →
    ∃ sched c, Run (k23L2 e) ((k23L2 e).initial σW) sched c ∧
      c.trace = k23FArrs ++ (ys.map k23FRet).reverse ∧
      (∀ y ∈ ys, c.pc (k23FAg y) = some (.ready (.ok (qB115 2 2 1 1 1 y.1 y.2.1 y.2.2)))) ∧
      (∀ x ∈ k23FAll, x ∉ ys → c.pc (k23FAg x) = some (.ready (.ok (qB114 2 2 1 1 1 x.1 x.2.1 x.2.2)))) ∧
      (∀ b, (∀ x ∈ k23FAll, b ≠ k23FAg x) → c.pc b = ((k23L2 e).initial σW).pc b) ∧
      (∀ x ∈ k23FAll, K23FArrPos c.history x) ∧ ∀ y ∈ ys, K23FRetPos c.history y
  | [], _, _ => by
    obtain ⟨sched, c, run, htr, hq, ho, -, hpos⟩ := genK23Q2F_phaseA e σW hbW hxW k23FAll k23FAll_nodup (fun x hx => hx)
    exact ⟨sched, c, run, by rw [htr, List.map_nil, List.reverse_nil, List.append_nil],
      fun _ h => absurd h List.not_mem_nil, fun x hx _ => hq x hx, ho, hpos, fun _ h => absurd h List.not_mem_nil⟩
  | y :: ys, hd, hall => by
    obtain ⟨hy, hd'⟩ := List.nodup_cons.1 hd
    obtain ⟨sched, c, run, htr, hq, hw, ho, hpos, hret⟩ :=
      genK23Q2F_phaseB e σW hbW hxW ys hd' (fun z hz => hall z (List.mem_cons_of_mem _ hz))
    have hyA := hall y List.mem_cons_self
    obtain ⟨hr, h1, hbx, htx⟩ := mem_k23FAll.1 hyA
    have hcnt : 128 ≤ Counter.value (k23L2 e).initialCount c.trace (c114 y.1 y.2.1) := by
      rw [htr, k23F_count128 e hr h1 hbx]
    obtain ⟨sched', c', run', ht, hp, ho', ⟨ext, hext⟩, jr, -, hjr⟩ :=
      genK23F_return e run hr hbx htx (hw y hyA hy) hcnt
    have hne : ∀ z : Nat × Nat × Nat, z ≠ y → k23FAg z ≠ k23FAg y := fun z hz => k23FAg_ne hz
    refine ⟨sched', c', run', ?_, ?_, ?_, ?_, ?_, ?_⟩
    · rw [ht, htr, List.map_cons, List.reverse_cons, List.append_assoc]; rfl
    · intro z hz
      rcases List.mem_cons.1 hz with rfl | hz
      · exact hp
      · rw [ho' _ (hne z (fun h => hy (h ▸ hz)))]; exact hq z hz
    · intro x hx hxn
      rw [ho' _ (hne x (fun h => hxn (h ▸ List.mem_cons_self)))]
      exact hw x hx (fun h => hxn (List.mem_cons_of_mem _ h))
    · intro b hb
      rw [ho' b (hb y hyA)]
      exact ho b hb
    · intro x hx; rw [hext]; exact k23FArrPos_ext (hpos x hx)
    · intro z hz
      rcases List.mem_cons.1 hz with rfl | hz
      · exact ⟨jr, hjr⟩
      · rw [hext]; exact k23FRetPos_ext (hret z hz)

/-- Round 91H. Phase C of round 89F (`genK23F_phaseC`) with the initial memory `σW` as a parameter;
the proof is 89F's, with `hbW`/`hxW` in place of `itrBool_hb`/`itrBool_oneMem_hx`. -/
theorem genK23Q2F_phaseC (e : Dist.Launch Unit) (σW : DistState)
    (hbW : ∀ r j d, j < 1 → ∃ b, (σW.cell (itrAddr 2 r j d)).readAs .bool = some b)
    (hxW : ∀ r bx tx k, ∃ z, (σW.cell (exA r bx tx k)).readAs .int = some z) : ∀ zs : List (Nat × Nat × Nat), zs.Nodup → (∀ z ∈ zs, z ∈ k23FAll) →
    ∃ sched c, Run (k23L2 e) ((k23L2 e).initial σW) sched c ∧
      c.trace = k23FArrs ++ k23FRets ∧
      (∀ z ∈ zs, c.pc (k23FAg z) = none) ∧
      (∀ x ∈ k23FAll, x ∉ zs → c.pc (k23FAg x) = some (.ready (.ok (qB115 2 2 1 1 1 x.1 x.2.1 x.2.2)))) ∧
      (∀ b, (∀ x ∈ k23FAll, b ≠ k23FAg x) → c.pc b = ((k23L2 e).initial σW).pc b) ∧
      (∀ x ∈ k23FAll, K23FArrPos c.history x) ∧ (∀ x ∈ k23FAll, K23FRetPos c.history x) ∧
      ∀ z ∈ zs, K23FFinPos c.history z
  | [], _, _ => by
    obtain ⟨sched, c, run, htr, hq, -, ho, hpos, hret⟩ := genK23Q2F_phaseB e σW hbW hxW k23FAll k23FAll_nodup (fun x hx => hx)
    exact ⟨sched, c, run, htr, fun _ h => absurd h List.not_mem_nil, fun x hx _ => hq x hx, ho, hpos, hret,
      fun _ h => absurd h List.not_mem_nil⟩
  | z :: zs, hd, hall => by
    obtain ⟨hz, hd'⟩ := List.nodup_cons.1 hd
    obtain ⟨sched, c, run, htr, hq, hw, ho, hpos, hret, hfin⟩ :=
      genK23Q2F_phaseC e σW hbW hxW zs hd' (fun y hy => hall y (List.mem_cons_of_mem _ hy))
    have hzA := hall z List.mem_cons_self
    obtain ⟨hr, -, hbx, htx⟩ := mem_k23FAll.1 hzA
    obtain ⟨c', run', hp, ht, -, ho', ⟨ext, hext⟩, hj⟩ := genK23F_finish e run hr hbx htx (hw z hzA hz)
    have hne : ∀ y : Nat × Nat × Nat, y ≠ z → k23FAg y ≠ k23FAg z := fun y hy => k23FAg_ne hy
    refine ⟨_, c', run', by rw [ht, htr], ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro y hy
      rcases List.mem_cons.1 hy with rfl | hy
      · exact hp
      · rw [ho' _ (hne y (fun h => hz (h ▸ hy)))]; exact hq y hy
    · intro x hx hxn
      rw [ho' _ (hne x (fun h => hxn (h ▸ List.mem_cons_self)))]
      exact hw x hx (fun h => hxn (List.mem_cons_of_mem _ h))
    · intro b hb
      rw [ho' b (hb z hzA)]
      exact ho b hb
    · intro x hx; rw [hext]; exact k23FArrPos_ext (hpos x hx)
    · intro x hx; rw [hext]; exact k23FRetPos_ext (hret x hx)
    · intro y hy
      rcases List.mem_cons.1 hy with rfl | hy
      · obtain ⟨jr, hjr⟩ := hret y hzA
        exact ⟨jr, c.history.length, k23F_pos_lt hjr, by rw [hext]; exact k23F_bind_ext hjr, hj⟩
      · rw [hext]; exact k23FFinPos_ext (hfin y hy)

/-- Round 91H. The completion run of round 89F (`genK23F_N2_complete`) with the initial memory `σW` as a parameter;
the proof is 89F's, with `hbW`/`hxW` in place of `itrBool_hb`/`itrBool_oneMem_hx`. -/
theorem genK23Q2F_N2_complete (e : Dist.Launch Unit) (σW : DistState)
    (hbW : ∀ r j d, j < 1 → ∃ b, (σW.cell (itrAddr 2 r j d)).readAs .bool = some b)
    (hxW : ∀ r bx tx k, ∃ z, (σW.cell (exA r bx tx k)).readAs .int = some z) :
    ∃ sched f, Run (k23L2 e) ((k23L2 e).initial σW) sched f ∧
      f.trace = k23FArrs ++ k23FRets ∧
      (∀ r bx tx, r < 2 → 1 ≤ bx → bx < 2 + 1 → tx < 128 → f.pc (genAgent r bx tx) = none) ∧
      ∀ tx, tx < 128 → ∀ r, f.pc (genAgent r 0 tx) = ((k23L2 e).initial σW).pc (genAgent r 0 tx) := by
  obtain ⟨sched, f, run, htr, hfin, -, ho, -⟩ := genK23Q2F_phaseC e σW hbW hxW k23FAll k23FAll_nodup (fun x hx => hx)
  refine ⟨sched, f, run, htr, fun r bx tx hr h1 hbx htx => hfin (r, bx, tx) (mem_k23FAll.2 ⟨hr, h1, hbx, htx⟩),
    fun tx _ r => ho _ (fun x hx he => ?_)⟩
  have := (genAgent_inj he).2.1
  have := (mem_k23FAll.1 hx).2.1
  omega

/-! ### A memory whose channel count differs from the cells' default -/

/-- Round 91H. `zeroMem` with every `is_token_in_rank` cell `true` and every exchange cell int `1`:
the count of channel `0` is `1`, while every other cell (`channel_prefix_matrix` included) is int `0`. -/
def k23Q2MemZ : DistState :=
  {itrBool zeroMem with cell := fun a => if a.region = ⟨"#warp_exchange"⟩ then VeriTile.Triton.MemCell.of .int 1
    else (itrBool zeroMem).cell a}

theorem k23Q2MemZ_ne {a : Addr} (h : a.region ≠ ⟨"#warp_exchange"⟩) : k23Q2MemZ.cell a = (itrBool zeroMem).cell a := by
  simp [k23Q2MemZ, h]

theorem k23Q2MemZ_hb (N r T d : Nat) :
    ∀ j < T, ∃ b, (k23Q2MemZ.cell (itrAddr N r j d)).readAs .bool = some b := fun j hj => by
  rw [k23Q2MemZ_ne (by simp [itrAddr])]; exact itrBool_hb zeroMem N r T d j hj

theorem k23Q2MemZ_hx (r bx tx : Nat) : ∀ k, ∃ z, (k23Q2MemZ.cell (exA r bx tx k)).readAs .int = some z :=
  fun _ => ⟨1, by simp [k23Q2MemZ, exA]⟩

/-- Round 91H. The int32 range holds of `k23Q2MemZ` at `N = 2` with `B = 0`. -/
theorem k23Q2MemZ_range : K23Range 2 2 1 0 k23Q2MemZ := by
  have hc : ∀ p : Addr, p.region ≠ ⟨"is_token_in_rank"⟩ → p.region ≠ ⟨"#warp_exchange"⟩ →
      (k23Q2MemZ.cell p).readAs .int = some (0 : Int) :=
    fun p hp hx => by rw [k23Q2MemZ_ne hx, itrBool_ne _ hp]; simp [zeroMem]
  have hcol : ∀ {a : Addr}, a.region ∈ k23ColRegions → a.region ≠ ⟨"#warp_exchange"⟩ := fun h he => by
    rw [he] at h; simp [k23ColRegions] at h
  have hnt : ∀ {a : Addr}, ¬ NotNT a → a.region ≠ ⟨"#warp_exchange"⟩ := fun h he =>
    h (.inr (by rw [he]; simp [k23NT]))
  have h0 : nw 0 = 0 := by decide
  exact ⟨fun _ _ q _ _ hq => ⟨0, hc q (itr_ne_col (k23Col_region hq)) (hcol (k23Col_region hq)),
      by rw [h0]; norm_num, by rw [h0]; norm_num⟩,
    fun q hq => ⟨0, hc q (itr_ne_nt hq) (hnt hq), by rw [h0]; norm_num, by rw [h0]; norm_num⟩, by norm_num, by norm_num⟩

theorem k23Q2MemZ_count (s d : Nat) : k23IChCount 2 1 1 k23Q2MemZ s d 0 = 1 := by
  rw [genK23Q2_count21, k23Q2MemZ_ne (by simp [itrAddr])]
  simp [itrBool, itrAddr]

/-- CANDIDATE (round 91H). **`K23Q2Sum` holds at `k23Q2MemZ`** (`N = 2`, `C = T = 1`): the 32 lanes
of warp `0` at occurrence `0` hold the warp sum `1` of their counts (lane `0` counts token `0`). -/
theorem genK23Q2_sumZ : K23Q2Sum 2 1 1 k23Q2MemZ :=
  genK23Q2_sum_of fun s d t k _ _ _ h => by
    obtain ⟨h1, h2⟩ : t / 32 = 0 ∧ k = 0 := by omega
    rw [h1, h2, Nat.mul_zero, Nat.add_zero, k23Q2MemZ_count]
    simp [k23Q2MemZ, exA]

/-- CANDIDATE (round 91H). **`K23Q2Sum` holds at `itrBool oneMem`** (`N = 2`, `C = T = 1`). -/
theorem genK23Q2_sumOne : K23Q2Sum 2 1 1 (itrBool oneMem) :=
  genK23Q2_sum_of fun s d t k _ _ _ h => by
    obtain ⟨h1, h2⟩ : t / 32 = 0 ∧ k = 0 := by omega
    rw [h1, h2, Nat.mul_zero, Nat.add_zero, genK23Q2_count21, itrBool_ne _ (by simp [exA])]
    simp [itrBool, itrAddr, oneMem]

/-- CANDIDATE (round 91H). **`genK23Q_done` fires at `k23Q2MemZ`, through `K23Q2Sum`**: on the
completion run from `k23Q2MemZ` (`genK23Q2F_N2_complete`), every thread of the CTAs `bx ≥ 1`
finishes, and `channel_prefix_matrix[bx - 1, 0]` goes from int `0` at the start to int `1`, the
channel count, on both ranks. The count differs from the cells' default, so the instance shows the
`DD:113`/`DD:116` write. -/
theorem genK23Q2_witness (e : Dist.Launch Unit) :
    ∃ sched f, Run (k23L2 e) ((k23L2 e).initial k23Q2MemZ) sched f ∧
      ∀ r bx, r < 2 → 1 ≤ bx → bx < 2 + 1 →
        k23Q2MemZ.cell (cpmA 1 r (bx - 1) 0) = VeriTile.Triton.MemCell.of .int 0 ∧
        f.mem.cell (cpmA 1 r (bx - 1) 0) = VeriTile.Triton.MemCell.of .int 1 := by
  obtain ⟨sched, f, run, -, hfin, -⟩ :=
    genK23Q2F_N2_complete e k23Q2MemZ (fun r j d hj => k23Q2MemZ_hb 2 r 1 d j hj) k23Q2MemZ_hx
  refine ⟨sched, f, run, fun r bx hr h1 hbx => ⟨?_, ?_⟩⟩
  · rw [k23Q2MemZ_ne (by simp [cpmA]), itrBool_ne _ (by simp [cpmA])]
    rfl
  · have h := (genK23Q_done k23N2Plan (k23N2Env e) k23Mem2 k23N2_sizes k23Mem2_ranks (k23Plan_sat 2 1 1) le_rfl
      (k23N2_roster_sat e k23Mem2) (by norm_num) k23Q2MemZ_range (genK23Q2_shfl genK23Q2_sumZ) run hr h1 hbx
      (k23Q2MemZ_hb _ _ _ _) (hfin r bx 0 hr h1 hbx (by norm_num))).2 0 (by norm_num)
    rw [h]
    unfold k23IChPrefix
    rw [Finset.sum_range_one, k23Q2MemZ_count]
    rfl

/-! ## Axioms -/

#axiomsClean genK23Q2_lane_run
#axiomsClean genK23Q2_iterC_operand
#axiomsClean genK23Q2_laneAt_filter
#axiomsClean genK23Q2_lane_sum
#axiomsClean genK23Q2_finRange_sum
#axiomsClean genK23Q2_op_sum
#axiomsClean genK23Q2_shfl
#axiomsClean genK23Q2_chanOut
#axiomsClean genK23Q2_implementsAll_mapped
#axiomsClean genK23Q2_sum_of
#axiomsClean genK23Q2_count21
#axiomsClean rvH_shfl
#axiomsClean rvH_witness
#axiomsClean k23Q2MemZ_ne
#axiomsClean k23Q2MemZ_hb
#axiomsClean k23Q2MemZ_hx
#axiomsClean k23Q2MemZ_range
#axiomsClean k23Q2MemZ_count
#axiomsClean genK23Q2_sumZ
#axiomsClean genK23Q2_sumOne
#axiomsClean genK23Q2F_phaseA
#axiomsClean genK23Q2F_phaseB
#axiomsClean genK23Q2F_phaseC
#axiomsClean genK23Q2F_N2_complete
#axiomsClean genK23Q2_witness

end VeriTile.Bench.DeepEP.GeneratedK23
