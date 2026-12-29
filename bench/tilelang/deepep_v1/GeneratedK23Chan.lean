import bench.tilelang.deepep_v1.GeneratedK23Rest

/-! # #2597 K23, round 86: the channel loop `DD:102`–`DD:113` of a CTA `bx ≥ 1` runs

UNSIGNED, CANDIDATE, NO CLAIM. It states no ledger result, changes no signed statement and no
frozen definition. A new module so that `GeneratedK23Rest` stays small.

Round 85 showed that main's walk of a `bx ≥ 1` thread runs the channel loop `chanLoopW tx` as one
plain step, a single `stmtFx` run (`walkS_chanLoopW`, `walkL_bxRestW`). This module proves that run
returns `.ok` (`chanLoopW_run`), on any frame with the names the loop reads (`ChanFrame`), under the
int32 size bound `T + C + 32 < 2^31` and three state premises: the cells `is_token_in_rank[j, d]`
(`j < T`) hold booleans, the thread's exchange cells at occurrences below `WarpShuffle.occurrenceBound` hold integers, and the site-0 counter holds `o`
with `o + C < 2^31`.

- The header (`warp_id`, `num_channels`, `num_warps`) gives the serial plan `loopPlan_ser`.
- Each channel iteration (`iterC_step`): `DD:103` `T.truncdiv` (`s103_step`), `DD:104`/`DD:105`
  `T.min` (`s104_step`, `s105_step`), the `T.alloc_var` of `cnt` (`cnt_run`), `cnt[0] = 0`, the lane
  loop (`lane_run`, one `dd110P_step` per step, `iterL_step`), the `DD:111` exchange read
  (`s111_step`), the counter advance (`adv_step`) and the elected `DD:113` store. It writes only the
  `cnt` cell, the counter cell and `channel_prefix_matrix[d, c]`.

Not proved here: that the frame a `bx ≥ 1` thread reaches before `DD:102` satisfies `ChanFrame`
(the `bx ≥ 1` analogue of `factFrame` and `genK23_facts_run`), and the three state premises.
-/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale

theorem fxIter_ok {β : Type} (k : β → Fx) (P : Nat → Expr.Frame → Prop) :
    ∀ (xs : List β) (f : Expr.Frame),
      (∀ x ∈ xs, ∀ n g, P (n + 1) g → ∃ g', (k x).run g = .ok g' ∧ P n g') →
      P xs.length f → ∃ g', (Fx.iter k xs).run f = .ok g' ∧ P 0 g'
  | [], f, _, h => ⟨f, rfl, h⟩
  | x :: xs, f, hk, h => by
    obtain ⟨g, hg, hP⟩ := hk x (by simp) xs.length f h
    obtain ⟨g', hg', hP'⟩ := fxIter_ok k P xs g (fun y hy => hk y (by simp [hy])) hP
    exact ⟨g', by show (k x).run f >>= (Fx.iter k xs).run = _; rw [hg]; exact hg', hP'⟩

open private intBound from VeriTile.TileLang.Exec.Stmt in
theorem loopPlan_ser {f : Expr.Frame} {i : Name} {s e st : Value} {B : List Statement} {a b c : Nat}
    (hs : intBound f s = .ok (a : Int)) (he : intBound f e = .ok (b : Int)) (hc : intBound f st = .ok (c : Int))
    (hc0 : 0 < c) (hi : i ∉ f.fixed) :
    loopPlan f ⟨.serial, [⟨i, s, e, st⟩], B⟩ =
      .ok ((List.range ((b - a + c - 1) / c)).map fun k => [(i, Expr.Scalar.integer ((a + c * k : Nat) : Int))]) := by
  have hc1 : ((c : Int) == 0) = Bool.false := by simp; omega
  have hc2 : (0 : Int) < (c : Int) := by omega
  have hd : ((b : Int) - a).toNat = b - a := by omega
  have hfm : ∀ l : List Nat, List.flatMap (fun (a : Nat) => [(a : Int)]) l = l.map (fun (a : Nat) => (a : Int)) := by
    intro l; induction l <;> simp_all
  simp [loopPlan, loopPlanWith, hs, he, hc, hi, hc1, hfm, bind, Except.bind, pure, Except.pure]
  rw [if_pos hc0, hd]
  rfl

theorem lt_of_range {d c k : Nat} (hc : 0 < c) (hk : k < (d + c - 1) / c) : c * k < d := by
  have h := (Nat.le_div_iff_mul_le hc).1 hk
  rw [Nat.succ_mul] at h
  rw [Nat.mul_comm]
  omega

open private Expr.narrow from VeriTile.TileLang.DSL.Expr in
theorem narrow_small {v : Int} (h0 : 0 ≤ v) (hv : v < 2 ^ 31) : Expr.narrow v = v := by
  unfold Expr.narrow
  rw [Int32.toInt_ofInt]
  have hsize : (Int32.size : Int) = 2 ^ 32 := by decide
  exact Int.bmod_eq_of_le_mul_two (by omega) (by omega)


/-- The `cnt` allocation (`DD:107`) of thread `tx` of CTA `bx`. -/
def cntRegion (N E C T r bx tx : Nat) : Expr.Region :=
  { base := ⟨.local ⟨r, [bx]⟩ tx, ⟨(genArgs N E C T r bx tx).worker.storage `cnt⟩, 0⟩,
    axes := Expr.denseAxes [1], dtype := .int, int64 := Bool.false }

def cntAlloc : Statement := .assign (.variable `cnt) (.call `T.alloc_var [.pos (.string "int32")])

theorem cnt_run {N E C T r bx tx : Nat} (lib : Ops.Library) (F : Expr.Frame) :
    (stmtFx (genArgs N E C T r bx tx).worker cntAlloc lib).run F =
      .ok ⟨F.memory, (`cnt, .region (cntRegion N E C T r bx tx)) :: F.names, `cnt :: F.fixed, F.floats⟩ := rfl

theorem lane_lf : lane110P.loopForm = .ok ⟨.serial, [⟨`i, .binary .add (.ident `token_start_idx) (.ident `lane_id),
    .ident `token_end_idx, .integer 32⟩], [dd110P]⟩ := rfl


def itrAddr (N r j d : Nat) : Addr := ⟨.global r, ⟨"is_token_in_rank"⟩, j * N + d⟩

open private Expr.read Expr.lookupView Expr.integer from VeriTile.TileLang.DSL.Expr in
theorem eval_idx2b {g : Expr.Frame} {n : Name} {v : Expr.Region} {R C i j : Nat} {iv jv : Value} {b : Bool}
    (hb : g.names.lookup n = some (.region v)) (hax : v.axes = Expr.denseAxes [R, C])
    (hd : v.dtype = .bool)
    (hi : Expr.eval g iv = .ok (.integer (i : Int))) (hj : Expr.eval g jv = .ok (.integer (j : Int)))
    (hiR : i < R) (hjC : j < C)
    (hz : (g.memory.cell {v.base with offset := v.base.offset + i * C + j}).readAs .bool = some b) :
    Expr.eval g (.index n [.atIndex iv, .atIndex jv]) = .ok (.boolean b) := by
  obtain ⟨b0, ax, dt, i64⟩ := v
  simp only at hax hd hz
  subst hax hd
  have hiR' : (i : Int) < R := by exact_mod_cast hiR
  have hjC' : (j : Int) < C := by exact_mod_cast hjC
  simp only [Expr.eval, Expr.subscripts, hi, hj]
  simp [Expr.lookupView, hb, Expr.integer, Expr.Region.select, Expr.denseAxes, hiR', hjC',
    bind, Except.bind, pure, Except.pure]
  unfold Expr.read
  simp [hz, bind, Except.bind, pure, Except.pure]

/-- One iteration of the lane loop `DD:109`: `cnt[0] += T.if_then_else(is_token_in_rank[v, dst_rank], 1, 0)`. -/
theorem iterL_step {ctx : Worker} {lib : Ops.Library} {G : Expr.Frame} {N T r d v : Nat} {A : Addr}
    {m : DistState} {y : Int} {b : Bool}
    (hcnt : G.names.lookup `cnt = some (.region ⟨A, Expr.denseAxes [1], .int, Bool.false⟩))
    (hit : G.names.lookup `is_token_in_rank = some (.region (view r "is_token_in_rank" [T, N] .bool)))
    (hd : G.names.lookup `dst_rank = some (.integer (d : Int)))
    (hv : v < T) (hdN : d < N)
    (hy : m.cell A = VeriTile.Triton.MemCell.of .int y) (hy0 : 0 ≤ y) (hy1 : y + 1 < 2^31)
    (hb : (m.cell (itrAddr N r v d)).readAs .bool = some b) :
    (Fx.scope [(`i, Expr.Scalar.integer (v : Int))] (stmtsFx ctx [dd110P] lib)).run {G with memory := m} =
      .ok {G with memory := m.putCell A (VeriTile.Triton.MemCell.of .int (y + if b then 1 else 0))} := by
  rw [Unroll.scope_run]
  have hcnt' : (Unroll.enter {G with memory := m} `i v).names.lookup `cnt =
      some (.region ⟨A, Expr.denseAxes [1], .int, Bool.false⟩) := (lookup_i (l := G.names) rfl).trans hcnt
  have hit' : (Unroll.enter {G with memory := m} `i v).names.lookup `is_token_in_rank =
      some (.region (view r "is_token_in_rank" [T, N] .bool)) := (lookup_i (l := G.names) rfl).trans hit
  have hd' : (Unroll.enter {G with memory := m} `i v).names.lookup `dst_rank = some (.integer (d : Int)) :=
    (lookup_i (l := G.names) rfl).trans hd
  have hi' : (Unroll.enter {G with memory := m} `i v).names.lookup `i = some (.integer (v : Int)) := by
    simp [Unroll.enter]
  have e1 := eval_idx1 (g := Unroll.enter {G with memory := m} `i v) (L := 1) (i := 0) (z := y) hcnt' rfl rfl rfl
    (eval_int (n := 0) (by norm_num)) (by norm_num) (by simp [Unroll.enter, hy])
  have e2 := eval_idx2b (g := Unroll.enter {G with memory := m} `i v) (R := T) (C := N) (i := v) (j := d)
    (b := b) hit' rfl rfl (eval_ident hi') (eval_ident hd') hv hdN (by simpa [view, itrAddr, Unroll.enter] using hb)
  have hny : nw y = y := nw_of (by omega) (by omega)
  rw [hny] at e1
  have hx0 : (-2147483648 : Int) ≤ y + (if b then 1 else 0) := by split <;> omega
  have hx1 : y + (if b then 1 else 0) < 2147483648 := by split <;> omega
  have e3 := assign_idx1 (g := Unroll.enter {G with memory := m} `i v) (L := 1) (i := 0)
    (x := y + if b then 1 else 0) hcnt' rfl rfl rfl (eval_int (n := 0) (by norm_num)) (by norm_num)
  rw [stmts_single, show stmtFx ctx dd110P lib = stepFx dd110P from rfl, stepFx_run', dd110P_step e1 e2]
  simp only [bind, Except.bind, binary_add hx0 hx1, e3]
  simp [Unroll.enter, nw_of (x := y + if b then 1 else 0) (by split <;> omega) (by split <;> omega)]


open private intBound from VeriTile.TileLang.Exec.Stmt in
open private Expr.binary Expr.intOf Expr.signed Expr.int32 from VeriTile.TileLang.DSL.Expr in
/-- CANDIDATE (round 86, Step 1). **The lane loop `DD:109`–`DD:110` runs.** In a frame where
`token_start_idx = s`, `lane_id = l`, `token_end_idx = e ≤ T`, `dst_rank = d < N`, `cnt` is a
one-cell int32 region at `A` holding `x`, and every cell `is_token_in_rank[j, d]` with `j < T`
holds a boolean, the one `stmtFx` run of the promoted lane loop succeeds; it changes only the
cell `A`, which ends at a value between `0` and `x + T`. -/
theorem lane_run {ctx : Worker} {lib : Ops.Library} {G : Expr.Frame} {N T r d s l e : Nat} {A : Addr} {x : Int}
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
      ∃ y, m.cell A = VeriTile.Triton.MemCell.of .int y ∧ 0 ≤ y ∧ y ≤ x + T := by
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
  have hKT : (((e - (s + l) + 32 - 1) / 32 : Nat) : Int) ≤ T := by
    have : (e - (s + l) + 32 - 1) / 32 ≤ T := by omega
    exact_mod_cast this
  have hstep := fun xb (hxb : xb ∈ (List.range ((e - (s + l) + 32 - 1) / 32)).map fun k =>
          [(`i, Expr.Scalar.integer ((s + l + 32 * k : Nat) : Int))]) (n : Nat) (F : Expr.Frame)
      (hP : ∃ m, F = {G with memory := m} ∧ (∀ q, q ≠ A → m.cell q = G.memory.cell q) ∧
        ∃ y, m.cell A = VeriTile.Triton.MemCell.of .int y ∧ 0 ≤ y ∧
          y + ((n + 1 : Nat) : Int) ≤ x + (((e - (s + l) + 32 - 1) / 32 : Nat) : Int)) =>
    show ∃ g', (Fx.scope xb (stmtsFx ctx [dd110P] lib)).run F = .ok g' ∧
      ∃ m, g' = {G with memory := m} ∧ (∀ q, q ≠ A → m.cell q = G.memory.cell q) ∧
        ∃ y, m.cell A = VeriTile.Triton.MemCell.of .int y ∧ 0 ≤ y ∧
          y + (n : Int) ≤ x + (((e - (s + l) + 32 - 1) / 32 : Nat) : Int) by
    obtain ⟨m, hF, hq, y, hy, hy0, hyn⟩ := hP
    obtain ⟨k, hk, rfl⟩ := List.mem_map.1 hxb
    have hk' := lt_of_range (by norm_num) (List.mem_range.1 hk)
    have hv : s + l + 32 * k < T := by omega
    obtain ⟨b, hb'⟩ := hb (s + l + 32 * k) hv
    have hb'' : (m.cell (itrAddr N r (s + l + 32 * k) d)).readAs .bool = some b := by
      rw [hq _ (hA _)]; exact hb'
    subst hF
    simp only [Nat.cast_add, Nat.cast_one] at hyn
    refine ⟨_, iterL_step hcnt hit hd hv hdN hy hy0 (by linarith [Int.natCast_nonneg n]) hb'', _, rfl, ?_, _, DistState.cell_putCell _ _ _, ?_, ?_⟩
    · intro q hqA; rw [DistState.cell_putCell_ne _ hqA, hq q hqA]
    · split <;> linarith
    · split <;> linarith [Int.natCast_nonneg n]
  obtain ⟨g', hg', m, rfl, hq, y, hy, hy0, hyK⟩ := fxIter_ok (fun b => Fx.scope b (stmtsFx ctx [dd110P] lib))
    (fun n F => ∃ m, F = {G with memory := m} ∧ (∀ q, q ≠ A → m.cell q = G.memory.cell q) ∧
      ∃ y, m.cell A = VeriTile.Triton.MemCell.of .int y ∧ 0 ≤ y ∧
        y + (n : Int) ≤ x + (((e - (s + l) + 32 - 1) / 32 : Nat) : Int))
    ((List.range ((e - (s + l) + 32 - 1) / 32)).map fun k =>
          [(`i, Expr.Scalar.integer ((s + l + 32 * k : Nat) : Int))]) G hstep
    ⟨G.memory, rfl, fun _ _ => rfl, x, hx, hx0, by simp⟩
  exact ⟨m, hrun.trans hg', hq, y, hy, hy0, by simp only [Nat.cast_zero, add_zero] at hyK; linarith⟩


theorem stmtsFx_cons_run {ctx : Worker} {lib : Ops.Library} (s : Statement) (ss : List Statement) (f : Expr.Frame) :
    (stmtsFx ctx (s :: ss) lib).run f = (stmtFx ctx s lib).run f >>= (stmtsFx ctx ss lib).run := rfl

open private Expr.binary Expr.intOf Expr.signed Expr.int32 from VeriTile.TileLang.DSL.Expr in
theorem binary_sub {fl : Option Expr.Floats} {a b : Int} (h1 : -2147483648 ≤ a - b) (h2 : a - b < 2147483648) :
    Expr.binary fl .sub (.integer a) (.integer b) = .ok (.integer (a - b)) := by
  simp [Expr.binary, Expr.intOf, Expr.signed, Expr.int32, h1, h2, pure, Except.pure, bind, Except.bind]

open private Expr.extreme Expr.intOf Expr.signed Expr.int32 from VeriTile.TileLang.DSL.Expr in
theorem eval_min_nat {f : Expr.Frame} {x y : Value} {a b : Nat}
    (ha : Expr.eval f x = .ok (.integer (a : Int))) (hb : Expr.eval f y = .ok (.integer (b : Int)))
    (h : min a b < 2^31) :
    Expr.eval f (.call `T.min [.pos x, .pos y]) = .ok (.integer ((min a b : Nat) : Int)) := by
  have c0 : (-2147483648 : Int) ≤ min (a : Int) (b : Int) := by omega
  have c1 : min (a : Int) (b : Int) < 2147483648 := by omega
  simp [Expr.eval, ha, hb, Expr.extreme, Expr.intOf, Expr.signed, Expr.int32, c0, c1,
    bind, Except.bind, pure, Except.pure]

open private Expr.assign from VeriTile.TileLang.DSL.Expr in
theorem step_var_nat {f : Expr.Frame} {x : Name} {v : Value} {n : Nat}
    (hv : Expr.eval f v = .ok (.integer (n : Int))) (hm : decide (x ∈ f.fixed) = Bool.false)
    (hl : f.names.lookup x = none) :
    Expr.step f (.assign (.variable x) v) = .ok {f with names := (x, .integer (n : Int)) :: f.names} := by
  simp only [Expr.step, hv, ok_bind']
  exact assign_int hm hl

/-- `DD:103` `num_tokens_per_channel = T.truncdiv(num_tokens + num_channels - 1, num_channels)`. -/
def s103 : Statement := .assign (.variable `num_tokens_per_channel) (.call `T.truncdiv
  [.pos (.binary .sub (.binary .add (.ident `num_tokens) (.ident `num_channels)) (.integer 1)), .pos (.ident `num_channels)])
/-- `DD:104` `token_start_idx = T.min(num_tokens_per_channel * channel_id, num_tokens)`. -/
def s104 : Statement := .assign (.variable `token_start_idx) (.call `T.min
  [.pos (.binary .mul (.ident `num_tokens_per_channel) (.ident `channel_id)), .pos (.ident `num_tokens)])
/-- `DD:105` `token_end_idx = T.min(token_start_idx + num_tokens_per_channel, num_tokens)`. -/
def s105 : Statement := .assign (.variable `token_end_idx) (.call `T.min
  [.pos (.binary .add (.ident `token_start_idx) (.ident `num_tokens_per_channel)), .pos (.ident `num_tokens)])

theorem s103_step {f : Expr.Frame} {T C : Nat}
    (hT : f.names.lookup `num_tokens = some (.integer (T : Int)))
    (hC : f.names.lookup `num_channels = some (.integer (C : Int))) (hC0 : 0 < C) (hTC : T + C < 2^31)
    (hm : decide (`num_tokens_per_channel ∈ f.fixed) = Bool.false)
    (hl : f.names.lookup `num_tokens_per_channel = none) :
    Expr.step f s103 = .ok {f with names := (`num_tokens_per_channel, .integer (((T + C - 1) / C : Nat) : Int)) :: f.names} := by
  have c0 : (-2147483648 : Int) ≤ (T : Int) + C := by omega
  have c1 : (T : Int) + C < 2147483648 := by omega
  have c2 : (-2147483648 : Int) ≤ (T : Int) + C - 1 := by omega
  have c3 : (T : Int) + C - 1 < 2147483648 := by omega
  have ha : Expr.eval f (.binary .sub (.binary .add (.ident `num_tokens) (.ident `num_channels)) (.integer 1)) =
      .ok (.integer ((T + C - 1 : Nat) : Int)) := by
    rw [Expr.eval]
    · rw [eval_add, eval_ident hT, eval_ident hC, ok_bind', ok_bind', binary_add c0 c1, ok_bind',
        eval_int (n := 1) (by norm_num), ok_bind', Nat.cast_one, binary_sub c2 c3]
      congr 2; omega
    all_goals (intro h; cases h)
  have hq : Expr.eval f (.call `T.truncdiv [.pos (.binary .sub (.binary .add (.ident `num_tokens) (.ident `num_channels)) (.integer 1)),
      .pos (.ident `num_channels)]) = .ok (.integer (((T + C - 1) / C : Nat) : Int)) := by
    have hd := Nat.div_le_self (T + C - 1) C
    have htd : ((T + C - 1 : Nat) : Int).tdiv (C : Int) = (((T + C - 1) / C : Nat) : Int) := rfl
    have b0 : (-2^31 : Int) ≤ ((T + C - 1 : Nat) : Int).tdiv (C : Int) := by
      rw [htd]; exact le_trans (by norm_num) (Int.natCast_nonneg _)
    have b1 : ((T + C - 1 : Nat) : Int).tdiv (C : Int) < 2^31 := by
      rw [htd]; have : (T + C - 1) / C < 2^31 := by omega
      exact_mod_cast this
    rw [truncdiv_eval ha (eval_ident hC) (by omega) b0 b1, htd]
  exact step_var_nat hq hm hl

theorem s104_step {f : Expr.Frame} {T q c : Nat}
    (hq : f.names.lookup `num_tokens_per_channel = some (.integer (q : Int)))
    (hc : f.names.lookup `channel_id = some (.integer (c : Int)))
    (hT : f.names.lookup `num_tokens = some (.integer (T : Int))) (hqc : q * c < 2^31)
    (hm : decide (`token_start_idx ∈ f.fixed) = Bool.false)
    (hl : f.names.lookup `token_start_idx = none) :
    Expr.step f s104 = .ok {f with names := (`token_start_idx, .integer ((min (q * c) T : Nat) : Int)) :: f.names} := by
  have c0 : (-2147483648 : Int) ≤ (q : Int) * c := by
    have := Int.mul_nonneg (Int.natCast_nonneg q) (Int.natCast_nonneg c); omega
  have c1 : (q : Int) * c < 2147483648 := by exact_mod_cast hqc
  have ha : Expr.eval f (.binary .mul (.ident `num_tokens_per_channel) (.ident `channel_id)) = .ok (.integer ((q * c : Nat) : Int)) := by
    rw [eval_mul, eval_ident hq, eval_ident hc, ok_bind', ok_bind', binary_mul c0 c1]; push_cast; rfl
  exact step_var_nat (eval_min_nat ha (eval_ident hT) (by omega)) hm hl

theorem s105_step {f : Expr.Frame} {T q s : Nat}
    (hs : f.names.lookup `token_start_idx = some (.integer (s : Int)))
    (hq : f.names.lookup `num_tokens_per_channel = some (.integer (q : Int)))
    (hT : f.names.lookup `num_tokens = some (.integer (T : Int))) (hsq : s + q < 2^31)
    (hm : decide (`token_end_idx ∈ f.fixed) = Bool.false)
    (hl : f.names.lookup `token_end_idx = none) :
    Expr.step f s105 = .ok {f with names := (`token_end_idx, .integer ((min (s + q) T : Nat) : Int)) :: f.names} := by
  have c0 : (-2147483648 : Int) ≤ (s : Int) + q := by omega
  have c1 : (s : Int) + q < 2147483648 := by omega
  have ha : Expr.eval f (.binary .add (.ident `token_start_idx) (.ident `num_tokens_per_channel)) = .ok (.integer ((s + q : Nat) : Int)) := by
    rw [eval_add, eval_ident hs, eval_ident hq, ok_bind', ok_bind', binary_add c0 c1]; push_cast; rfl
  exact step_var_nat (eval_min_nat ha (eval_ident hT) (by omega)) hm hl


/-- The exchange and counter regions of `wxs r bx tx`. -/
def exR (r bx tx : Nat) : Expr.Region :=
  ⟨⟨.«local» ⟨r, [bx]⟩ tx, ⟨"#warp_exchange"⟩, 0⟩, Expr.denseAxes [1, WarpShuffle.occurrenceBound], .int, Bool.false⟩
def ocR (r bx tx : Nat) : Expr.Region :=
  ⟨⟨.«local» ⟨r, [bx]⟩ tx, ⟨"#warp_occurrence"⟩, 0⟩, Expr.denseAxes [1], .int, Bool.false⟩

theorem wxs_eq (r bx tx : Nat) : wxs r bx tx =
    [(WarpShuffle.exchangeName, .region (exR r bx tx)), (WarpShuffle.occurrenceName, .region (ocR r bx tx))] := rfl

def exA (r bx tx k : Nat) : Addr := ⟨.«local» ⟨r, [bx]⟩ tx, ⟨"#warp_exchange"⟩, k⟩
def occA (r bx tx : Nat) : Addr := ⟨.«local» ⟨r, [bx]⟩ tx, ⟨"#warp_occurrence"⟩, 0⟩
def cpmA (C r d c : Nat) : Addr := ⟨.global r, ⟨"channel_prefix_matrix"⟩, d * C + c⟩

/-- `DD:111` after `WarpShuffle.rewrite`. -/
def s111 : Statement := .assign (.index `cnt [.atIndex (.integer 0)]) (WarpShuffle.received 0)

theorem eval_occ {F : Expr.Frame} {r bx tx o : Nat}
    (hoc : F.names.lookup WarpShuffle.occurrenceName = some (.region (ocR r bx tx)))
    (ho : F.memory.cell (occA r bx tx) = VeriTile.Triton.MemCell.of .int (o : Int)) (ho1 : o < 2^31) :
    Expr.eval F (WarpShuffle.occurrence 0) = .ok (.integer (o : Int)) := by
  have e := eval_idx1 (g := F) (L := 1) (i := 0) (z := (o : Int)) hoc rfl rfl rfl
    (eval_int (n := 0) (by norm_num)) (by norm_num) (by simp [ocR, occA] at ho ⊢; simp [ho])
  rw [nw_of (by omega) (by omega)] at e
  exact e

/-- CANDIDATE (round 86). **The `DD:111` exchange read runs**: it reads this thread's exchange cell
for the current occurrence `o` of site 0 and stores its int32 value into `cnt[0]`. -/
theorem s111_step {F : Expr.Frame} {r bx tx o : Nat} {A : Addr} {z : Int}
    (hcnt : F.names.lookup `cnt = some (.region ⟨A, Expr.denseAxes [1], .int, Bool.false⟩))
    (hex : F.names.lookup WarpShuffle.exchangeName = some (.region (exR r bx tx)))
    (hoc : F.names.lookup WarpShuffle.occurrenceName = some (.region (ocR r bx tx)))
    (ho : F.memory.cell (occA r bx tx) = VeriTile.Triton.MemCell.of .int (o : Int)) (ho1 : o < 2^31)
    (hz : (F.memory.cell (exA r bx tx o)).readAs .int = some z) :
    Expr.step F s111 = .ok {F with memory := F.memory.putCell A (VeriTile.Triton.MemCell.of .int (nw (nw z)))} := by
  have e1 := eval_idx2 (g := F) (R := 1) (C := WarpShuffle.occurrenceBound) (i := 0) (j := o) (z := z) hex rfl rfl rfl
    (eval_int (n := 0) (by norm_num)) (eval_occ hoc ho ho1) (by norm_num) (by simpa [WarpShuffle.occurrenceBound] using ho1)
    (by simpa [exR, exA] using hz)
  have e3 := assign_idx1 (g := F) (L := 1) (i := 0) (x := nw z) hcnt rfl rfl rfl (eval_int (n := 0) (by norm_num)) (by norm_num)
  simp only [s111, WarpShuffle.received, Expr.step, e1, ok_bind', e3]
  simp

/-- CANDIDATE (round 86). **The site-0 counter advances**: `#warp_occurrence[0] += 1`, from `o` to `o + 1`. -/
theorem adv_step {F : Expr.Frame} {r bx tx o : Nat}
    (hoc : F.names.lookup WarpShuffle.occurrenceName = some (.region (ocR r bx tx)))
    (ho : F.memory.cell (occA r bx tx) = VeriTile.Triton.MemCell.of .int (o : Int)) (ho1 : o + 1 < 2^31) :
    Expr.step F (WarpShuffle.advance 0) =
      .ok {F with memory := F.memory.putCell (occA r bx tx) (VeriTile.Triton.MemCell.of .int ((o + 1 : Nat) : Int))} := by
  have c0 : (-2147483648 : Int) ≤ (o : Int) + ((1 : Nat) : Int) := by omega
  have c1 : (o : Int) + ((1 : Nat) : Int) < 2147483648 := by omega
  have e1 : Expr.eval F (.binary .add (WarpShuffle.occurrence 0) (.integer 1)) = .ok (.integer ((o : Int) + ((1 : Nat) : Int))) := by
    rw [eval_add, eval_occ hoc ho (by omega), ok_bind', eval_int (n := 1) (by norm_num), ok_bind', binary_add c0 c1]
  have e3 := assign_idx1 (g := F) (L := 1) (i := 0) (x := (o : Int) + ((1 : Nat) : Int)) hoc rfl rfl rfl
    (eval_int (n := 0) (by norm_num)) (by norm_num)
  simp only [WarpShuffle.advance, Expr.step, e1, ok_bind', e3]
  simp [ocR, occA, nw_of (x := (o : Int) + 1) (by omega) (by omega)]


theorem lk {n m : Name} {s : Expr.Scalar} {l : List (Name × Expr.Scalar)} {v : Option Expr.Scalar}
    (h : (n == m) = Bool.false) (h' : l.lookup n = v) : ((m, s) :: l).lookup n = v := by
  simp [List.lookup, h, h']

theorem cnt_storage (N E C T r bx tx : Nat) : (genArgs N E C T r bx tx).worker.storage `cnt = "cnt" := rfl

/-- `DD:106` `cnt[0] = 0`. -/
def s106 : Statement := .assign (.index `cnt [.atIndex (.integer 0)]) (.integer 0)
/-- `DD:113` `channel_prefix_matrix[dst_rank, channel_id] = cnt[0]`. -/
def s113 : Statement :=
  .assign (.index `channel_prefix_matrix [.atIndex (.ident `dst_rank), .atIndex (.ident `channel_id)])
    (.index `cnt [.atIndex (.integer 0)])
/-- `DD:112`–`DD:113` with the elected-lane literal `b`. -/
def s112 (b : Bool) : Statement := .branch (.boolean b) [s113] []

/-- The body of the channel loop `DD:102`–`DD:113` of thread `tx`. -/
def chanBody (tx : Nat) : List Statement :=
  [s103, s104, s105, cntAlloc, s106, lane110P, s111, WarpShuffle.advance 0, s112 (WarpOps.elected 32 0 tx)]

theorem chanLoopW_eq (tx : Nat) : chanLoopW tx = .loop [`channel_id] `T.serial
    [.pos (.ident `warp_id), .pos (.ident `num_channels), .pos (.ident `num_warps)] (chanBody tx) := rfl

/-- Round 86. **What the channel loop reads from its frame** (all of it holds on the frame a `bx ≥ 1`
thread reaches before `DD:102`): the loop header names, the sizes, `lane_id`, `dst_rank`, the two
tensors it touches, the exchange cells of `wxs r bx tx`, and the loop temporaries are free. -/
structure ChanFrame (g : Expr.Frame) (N C T r bx tx w l d : Nat) : Prop where
  warp : g.names.lookup `warp_id = some (.integer (w : Int))
  chans : g.names.lookup `num_channels = some (.integer (C : Int))
  warps : g.names.lookup `num_warps = some (.integer ((4 : Nat) : Int))
  toks : g.names.lookup `num_tokens = some (.integer (T : Int))
  lane : g.names.lookup `lane_id = some (.integer (l : Int))
  dst : g.names.lookup `dst_rank = some (.integer (d : Int))
  itr : g.names.lookup `is_token_in_rank = some (.region (view r "is_token_in_rank" [T, N] .bool))
  cpm : g.names.lookup `channel_prefix_matrix = some (.region (view r "channel_prefix_matrix" [N, C]))
  ex : g.names.lookup WarpShuffle.exchangeName = some (.region (exR r bx tx))
  oc : g.names.lookup WarpShuffle.occurrenceName = some (.region (ocR r bx tx))
  fxc : `channel_id ∉ g.fixed
  fxi : `i ∉ g.fixed
  fxq : `num_tokens_per_channel ∉ g.fixed
  fxs : `token_start_idx ∉ g.fixed
  fxe : `token_end_idx ∉ g.fixed
  frq : g.names.lookup `num_tokens_per_channel = none
  frs : g.names.lookup `token_start_idx = none
  fre : g.names.lookup `token_end_idx = none

def cE0 (g : Expr.Frame) (m : DistState) (c : Nat) : Expr.Frame := Unroll.enter {g with memory := m} `channel_id c
def cE1 (g : Expr.Frame) (m : DistState) (c q : Nat) : Expr.Frame :=
  {cE0 g m c with names := (`num_tokens_per_channel, .integer (q : Int)) :: (cE0 g m c).names}
def cE2 (g : Expr.Frame) (m : DistState) (c q s0 : Nat) : Expr.Frame :=
  {cE1 g m c q with names := (`token_start_idx, .integer (s0 : Int)) :: (cE1 g m c q).names}
def cE3 (g : Expr.Frame) (m : DistState) (c q s0 e0 : Nat) : Expr.Frame :=
  {cE2 g m c q s0 with names := (`token_end_idx, .integer (e0 : Int)) :: (cE2 g m c q s0).names}
def cE4 (N E C T r bx tx : Nat) (g : Expr.Frame) (m : DistState) (c q s0 e0 : Nat) : Expr.Frame :=
  ⟨m, (`cnt, .region (cntRegion N E C T r bx tx)) :: (cE3 g m c q s0 e0).names, `cnt :: (cE3 g m c q s0 e0).fixed,
    g.floats⟩

theorem lk_head {n : Name} {s : Expr.Scalar} {l : List (Name × Expr.Scalar)} : ((n, s) :: l).lookup n = some s := by
  simp [List.lookup]

theorem fx_cons {x y : Name} {l : List Name} (h : (x == y) = Bool.false) (h' : x ∉ l) :
    decide (x ∈ y :: l) = Bool.false := by
  have : x ≠ y := fun e => by subst e; simp at h
  simp [this, h']

theorem nfx_cons {x y : Name} {l : List Name} (h : (x == y) = Bool.false) (h' : x ∉ l) : x ∉ y :: l := by
  have : x ≠ y := fun e => by subst e; simp at h
  simp [this, h']

theorem eval_bool (f : Expr.Frame) (b : Bool) : Expr.eval f (.boolean b) = .ok (.boolean b) := by
  simp [Expr.eval]; rfl

/-- CANDIDATE (round 86, Step 1). **One iteration of the channel loop `DD:102`–`DD:113` runs.** -/
theorem iterC_step {N E C T r bx tx w l d c o : Nat} {lib : Ops.Library} {g : Expr.Frame} {m : DistState}
    (hg : ChanFrame g N C T r bx tx w l d) (hc : c < C) (hTC : T + C + 32 < 2^31) (hdN : d < N) (hl32 : l < 32)
    (hb : ∀ j < T, ∃ b, (m.cell (itrAddr N r j d)).readAs .bool = some b)
    (hx : ∀ k < WarpShuffle.occurrenceBound, ∃ z, (m.cell (exA r bx tx k)).readAs .int = some z)
    (ho : m.cell (occA r bx tx) = VeriTile.Triton.MemCell.of .int (o : Int)) (ho1 : o + 1 < 2^31) :
    ∃ m', (Fx.scope [(`channel_id, Expr.Scalar.integer (c : Int))]
        (stmtsFx (genArgs N E C T r bx tx).worker (chanBody tx) lib)).run {g with memory := m} =
        .ok {g with memory := m'} ∧
      m'.cell (occA r bx tx) = VeriTile.Triton.MemCell.of .int ((o + 1 : Nat) : Int) ∧
      ∀ p, p ≠ (cntRegion N E C T r bx tx).base → p ≠ occA r bx tx → p ≠ cpmA C r d c → m'.cell p = m.cell p := by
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
  obtain ⟨z, hz⟩ := hx o (by show o < 2^31; omega)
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
      ∀ p, p ≠ cpmA C r d c → m9.cell p =
        ((m6.putCell (cntRegion N E C T r bx tx).base (VeriTile.Triton.MemCell.of .int (nw (nw z)))).putCell
          (occA r bx tx) (VeriTile.Triton.MemCell.of .int ((o + 1 : Nat) : Int))).cell p := by
    rw [s112, branch_run (eval_bool _ _)]
    cases WarpOps.elected 32 0 tx
    · exact ⟨_, rfl, fun _ _ => rfl⟩
    · refine ⟨_, ?_, fun p hp => DistState.cell_putCell_ne _ hp
        (VeriTile.Triton.MemCell.of .int (nw (nw (nw (nw z)))))⟩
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
  obtain ⟨m9, h9, hm9⟩ := r9
  refine ⟨m9, ?_, ?_, ?_⟩
  · rw [Unroll.scope_run]
    show (stmtsFx (genArgs N E C T r bx tx).worker (chanBody tx) lib).run (cE0 g m c) >>= _ = _
    rw [chanBody, stmtsFx_cons_run, r1, ok_bind', stmtsFx_cons_run, r2, ok_bind', stmtsFx_cons_run, r3, ok_bind',
      stmtsFx_cons_run, r4, ok_bind', stmtsFx_cons_run, r5, ok_bind', stmtsFx_cons_run, h6, ok_bind',
      stmtsFx_cons_run, r7, ok_bind', stmtsFx_cons_run, r8, ok_bind', stmts_single, h9, ok_bind']
  · rw [hm9 _ (by simp [occA, cpmA]), DistState.cell_putCell]
  · intro p h1 h2 h3
    rw [hm9 p h3, DistState.cell_putCell_ne _ h2, DistState.cell_putCell_ne _ h1, hm6 p h1]

open private intBound from VeriTile.TileLang.Exec.Stmt in
/-- CANDIDATE (round 86, Step 1). **The single `stmtFx` run of the channel loop `chanLoopW tx`
(`DD:102`–`DD:113`) returns `.ok`.** On a frame with the names of `ChanFrame` (the loop header
`warp_id`, `num_channels`, `num_warps = 4`, the sizes, `lane_id < 32`, `dst_rank = d < N`, the two
tensors and the exchange cells of `wxs r bx tx`), under the int32 size bound `T + C + 32 < 2^31`,
if every cell `is_token_in_rank[j, d]` with `j < T` holds a boolean, every exchange cell of the
thread at an occurrence `k < WarpShuffle.occurrenceBound` holds an integer and the site-0 counter holds `o` with `o + C < 2^31` (state premises), the
run evaluates the header, then in each channel iteration `T.truncdiv` (`DD:103`), the two `T.min`
(`DD:104`, `DD:105`), the `T.alloc_var` of `cnt`, the lane loop (`dd110P_step` per step), the
`DD:111` exchange read and the elected store, and it succeeds; only memory changes. -/
theorem chanLoopW_run {N E C T r bx tx w l d o : Nat} {lib : Ops.Library} {g : Expr.Frame}
    (hg : ChanFrame g N C T r bx tx w l d) (hTC : T + C + 32 < 2^31) (hdN : d < N) (hl32 : l < 32)
    (hb : ∀ j < T, ∃ b, (g.memory.cell (itrAddr N r j d)).readAs .bool = some b)
    (hx : ∀ k < WarpShuffle.occurrenceBound, ∃ z, (g.memory.cell (exA r bx tx k)).readAs .int = some z)
    (ho : g.memory.cell (occA r bx tx) = VeriTile.Triton.MemCell.of .int (o : Int)) (ho1 : o + C < 2^31) :
    ∃ m', (stmtFx (genArgs N E C T r bx tx).worker (chanLoopW tx) lib).run g = .ok {g with memory := m'} := by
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
  have hK : (C - w + 4 - 1) / 4 ≤ C := by omega
  have hstep := fun xb (hxb : xb ∈ (List.range ((C - w + 4 - 1) / 4)).map fun k =>
          [(`channel_id, Expr.Scalar.integer ((w + 4 * k : Nat) : Int))]) (n : Nat) (F : Expr.Frame)
      (hP : ∃ m, F = {g with memory := m} ∧ (∀ j < T, ∃ b, (m.cell (itrAddr N r j d)).readAs .bool = some b) ∧
        (∀ k < WarpShuffle.occurrenceBound, ∃ z, (m.cell (exA r bx tx k)).readAs .int = some z) ∧
        ∃ o' : Nat, m.cell (occA r bx tx) = VeriTile.Triton.MemCell.of .int (o' : Int) ∧ o' + (n + 1) = o + (C - w + 4 - 1) / 4) =>
    show ∃ g', (Fx.scope xb (stmtsFx (genArgs N E C T r bx tx).worker (chanBody tx) lib)).run F = .ok g' ∧
      ∃ m, g' = {g with memory := m} ∧ (∀ j < T, ∃ b, (m.cell (itrAddr N r j d)).readAs .bool = some b) ∧
        (∀ k < WarpShuffle.occurrenceBound, ∃ z, (m.cell (exA r bx tx k)).readAs .int = some z) ∧
        ∃ o' : Nat, m.cell (occA r bx tx) = VeriTile.Triton.MemCell.of .int (o' : Int) ∧ o' + n = o + (C - w + 4 - 1) / 4 by
    obtain ⟨m, hF, hbm, hxm, o', hom, hon⟩ := hP
    obtain ⟨k, hk, rfl⟩ := List.mem_map.1 hxb
    have hk' := lt_of_range (by norm_num) (List.mem_range.1 hk)
    subst hF
    obtain ⟨m', hr, ho', hkeep⟩ := iterC_step (E := E) (lib := lib) (c := w + 4 * k) (o := o') hg (by omega) hTC hdN hl32 hbm hxm hom
      (by omega)
    have hiA : ∀ j, itrAddr N r j d ≠ (cntRegion N E C T r bx tx).base := fun j => by simp [itrAddr, cntRegion]
    have hxA : ∀ j, exA r bx tx j ≠ (cntRegion N E C T r bx tx).base := fun j => by simp [exA, cntRegion, cnt_storage]
    refine ⟨_, hr, m', rfl, fun j hj => ?_, fun j hj => ?_, o' + 1, by simpa using ho', by omega⟩
    · rw [hkeep _ (hiA j) (by simp [itrAddr, occA]) (by simp [itrAddr, cpmA])]; exact hbm j hj
    · rw [hkeep _ (hxA j) (by simp [exA, occA]) (by simp [exA, cpmA])]; exact hxm j hj
  obtain ⟨g', hg', m', rfl, -⟩ := fxIter_ok (fun b => Fx.scope b (stmtsFx (genArgs N E C T r bx tx).worker (chanBody tx) lib))
    (fun n F => ∃ m, F = {g with memory := m} ∧ (∀ j < T, ∃ b, (m.cell (itrAddr N r j d)).readAs .bool = some b) ∧
        (∀ k < WarpShuffle.occurrenceBound, ∃ z, (m.cell (exA r bx tx k)).readAs .int = some z) ∧
        ∃ o' : Nat, m.cell (occA r bx tx) = VeriTile.Triton.MemCell.of .int (o' : Int) ∧ o' + n = o + (C - w + 4 - 1) / 4)
    ((List.range ((C - w + 4 - 1) / 4)).map fun k =>
          [(`channel_id, Expr.Scalar.integer ((w + 4 * k : Nat) : Int))]) g hstep
    ⟨g.memory, rfl, hb, hx, o, ho, by simp only [List.length_map, List.length_range]⟩
  exact ⟨m', hrun.trans hg'⟩

#axiomsClean fxIter_ok
#axiomsClean loopPlan_ser
#axiomsClean lt_of_range
#axiomsClean narrow_small
#axiomsClean cnt_run
#axiomsClean lane_lf
#axiomsClean eval_idx2b
#axiomsClean iterL_step
#axiomsClean lane_run
#axiomsClean stmtsFx_cons_run
#axiomsClean binary_sub
#axiomsClean eval_min_nat
#axiomsClean step_var_nat
#axiomsClean s103_step
#axiomsClean s104_step
#axiomsClean s105_step
#axiomsClean wxs_eq
#axiomsClean eval_occ
#axiomsClean s111_step
#axiomsClean adv_step
#axiomsClean lk
#axiomsClean cnt_storage
#axiomsClean chanLoopW_eq
#axiomsClean lk_head
#axiomsClean fx_cons
#axiomsClean nfx_cons
#axiomsClean eval_bool
#axiomsClean iterC_step
#axiomsClean chanLoopW_run

end VeriTile.Bench.DeepEP.GeneratedK23
