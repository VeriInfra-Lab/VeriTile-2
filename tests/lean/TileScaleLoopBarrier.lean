import VeriTile.TileLang.Scale.LoopBarrier
import VeriTile.TileLang.Scale.Scoped
import VeriTile.TileLang.DSL.Syntax
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.tilelang.deepep_v1.TokenLoopBarrierExec

/-! # Tests & `≥ 1`-round witnesses for `#3031` F1 (`Scale.LoopBarrier` & `TokenLoopBarrierExec`)

1. Imports `execBarrierReading` and `execBarrierFresh` from `bench.tilelang.deepep_v1.TokenLoopBarrierExec`
   (the reading itself lives in `bench/`, not `tests/`, per review F1-e) with `GuardedStep` wired
   directly into `BarrierExecLeaf.step` (review F1-a).
2. Verifies all five DeepEP token loops WITH their `while` headers (`k25Outer`, `k26Outer`,
   `k28Loop`, `k25Recv`, `k26Recv`) pass `checkLoopBarriers` under their named barrier-group specs
   (`responsible_rank` / `send_rank_id`), and proves **concrete `≥ 1`-round `TokenLoops.Run`
   witnesses** on all four loops under `execBarrierReading` recording exact named group barriers:
   - `k25Outer_ge_one_round`: 1 round of `DD:332`, `token_idx : 0 → 1`, barrier trace `[.named 0 96]`
     (`DD:410`, `responsible_rank = 0`, `num_threads_per_rank = 96`). Narrow path note (F1-g):
     `is_token_in_rank[0, 0] = false`, taking the `continue` path at `DD:352–354`.
   - `k26Outer_ge_one_round`: 1 round of `DD:601`, `token_idx : 0 → 1`, barrier trace `[.named 0 96]`
     (`DD:652`). Same `is_token_in_rank = false` continue path (F1-g).
   - `k28Loop_ge_one_round`: 1 round of `DC:171`, `token_idx : 0 → 1`, barrier trace `[.named 0 96]`
     (`DC:216`, `send_rank_id = 0`, `threads_per_rank = 96`).
   - `k25Recv_ge_one_round`: 1 round of `DD:451`, `num_tokens_to_recv : 1 → 0`, barrier trace
     `[.named 0 96, .named 0 96]` (`DD:461` and `DD:509`). Narrow path note (F1-g):
     `recv_thread_id_in_rank = 32`, skipping the thread-0 poll at `DD:452`.
   - `k26_uniform_rounds_ge_one_witness`: instantiates `execBarrier_k26_uniform_rounds_proved` at
     `Rounds = 1` (proving `hsend` is non-vacuously inhabited for `Rounds ≥ 1`, unlike `execReading`).
   - `k25_to_rewritten_ge_one_witness`, `k26_to_rewritten_ge_one_witness`,
     `k28_to_rewritten_ge_one_witness` (review R4): lift the `N ≥ 1` runs to `k25Fresh`,
     `k26Fresh`, and `k28Fresh` via `run_lift_fresh_K`, discharge `SendChunk`, and instantiate
     `execBarrier_k25_to_rewritten`, `execBarrier_k26_to_rewritten`, and
     `execBarrier_k28_to_rewritten` directly.
3. Verifies that divergent and scope-mismatched barriers stay **REFUSED RED** both by
   `checkLoopBarriers` AND on `execBarrierReading` itself (`divergent_body_no_sync_run`):
   - `[if tx == 0: T.sync_threads()]`, `[if lane_id == 0: ...]`, `[if T.shuffle_elect(32): ...]`,
     `[if is_token_in_rank[...]: ...]` (under `defaultGroupConfig`), `[while recv_thread_id_in_rank == 0: ...]`;
   - `[if tx == 0: break, T.sync_threads()]` and `[if tx == 0: continue, T.sync_threads()]` (F1-b);
   - R1(a) thread-dependent `break` AFTER a barrier inside `while` and `for` loops (including
     appending `if tx == 0: break` to `k25Outer`, `k26Outer`, `k28Loop`, `k25Recv`, plus minimal
     `while True: [sync, if tx == 0: break]` and `for i in T.serial(4): [sync, if tx == 0: break]`);
   - R1(b) nested divergent `break` inside a uniform `if True:` branch before a barrier (bare and
     prefixed to `k25Outer`);
   - R1(c) CTA-wide 0-arg `T.sync_threads()` under a group-uniform `BarrierGroupConfig` (bare
     `if responsible_rank == 0: T.sync_threads()` and prefixed to `k25Outer` under `k25SenderConfig`);
   - `[T.sync_threads(tx, lane_id)]`, `[T.sync_threads(responsible_rank, lane_id)]`, and
     `[T.sync_threads(tx, num_threads_per_rank)]` (F1-b named-barrier operand checks);
   - `[.whileLoop outerC k25Outer]` when `is_token_in_rank` is omitted from `groupUniformRegions`.
4. Audits all top theorems with `#axiomsClean`. -/

namespace VeriTile.Tests.TileScaleLoopBarrier
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec
open VeriTile.TileLang.Scale.LoopBarrier
open VeriTile.Bench.TileScaleDeepEPV1.TokenLoops
open VeriTile.Bench.TileScaleDeepEPV1.TokenLoopBarrierExec

/-! ## 1. Whole-loop barrier counts & `while`-header checks -/

#guard topLevelBarrierCount k25Outer == 1
#guard topLevelBarrierCount k26Outer == 1
#guard topLevelBarrierCount k28Loop == 1
#guard topLevelBarrierCount k25Recv == 2
#guard topLevelBarrierCount k26Recv == 2

/-! ## 2. Concrete `≥ 1`-round `TokenLoops.Run` witnesses on `execBarrierReading` -/

private def scaleCtx (R : VeriTile.Triton.RoundingModel) : Exec.Context :=
  { mode := .tileScale
    rounding := R
    support := Ops.supportConservative
    allocs := []
    cta := ⟨0, [0]⟩ }

private def isInRankReg : Expr.Region :=
  ⟨⟨.global 0, ⟨"is_token_in_rank"⟩, 0⟩, Expr.denseAxes [1, 1], .bool, Bool.false⟩

private def sharedTailReg : Expr.Region :=
  ⟨⟨.shared ⟨0, [0]⟩, ⟨"shared_channel_tail_idx"⟩, 0⟩, Expr.denseAxes [1], .int, Bool.false⟩

private def k25Mem : DistState :=
  (DistState.single default).putCell isInRankReg.base (VeriTile.Triton.MemCell.of .bool Bool.false)

private def k25StartFrame : Expr.Frame :=
  ⟨k25Mem,
    [(`token_idx, .integer 0),
     (`token_end_idx, .integer 1),
     (`num_max_send_tokens, .integer 1),
     (`num_warps_per_rank, .integer 3),
     (`num_threads_per_rank, .integer 96),
     (`send_warp_id_in_rank, .integer 1),
     (`responsible_rank, .integer 0),
     (`cached_channel_tail_idx, .integer 0),
     (`is_token_in_rank, .region isInRankReg),
     (Expr.threadIdxName, .integer 1),
     (Expr.electLaneName, .integer 0),
     (Expr.blockThreadsName, .integer 256)],
    [], none⟩

private def k28StartFrame : Expr.Frame :=
  ⟨DistState.single default,
    [(`token_idx, .integer 0),
     (`token_end_idx, .integer 1),
     (`num_max_send_tokens, .integer 1),
     (`send_warp_id_in_rank, .integer 1),
     (`warps_per_rank, .integer 3),
     (`send_rank_id, .integer 0),
     (`threads_per_rank, .integer 96),
     (`current_channel_tail_idx, .integer 0),
     (`num_round_tokens, .integer 0),
     (Expr.threadIdxName, .integer 1),
     (Expr.electLaneName, .integer 0),
     (Expr.blockThreadsName, .integer 256)],
    [], none⟩

private def k25RecvMem : DistState :=
  (DistState.single default).putCell sharedTailReg.base (VeriTile.Triton.MemCell.of .int 1)

private def k25RecvStartFrame : Expr.Frame :=
  ⟨k25RecvMem,
    [(`num_tokens_to_recv, .integer 1),
     (`recv_thread_id_in_rank, .integer 32),
     (`recv_warp_id_in_rank, .integer 1),
     (`num_warps_per_rank, .integer 3),
     (`num_threads_per_rank, .integer 96),
     (`responsible_rank, .integer 0),
     (`cached_channel_head_idx, .integer 0),
     (`cached_channel_tail_idx, .integer 0),
     (`total_offset, .integer 0),
     (`num_cur_recv_tokens, .integer 0),
     (`num_topk, .integer 1),
     (`shared_channel_tail_idx, .region sharedTailReg),
     (Expr.threadIdxName, .integer 32),
     (Expr.electLaneName, .integer 0),
     (Expr.blockThreadsName, .integer 256)],
    [], none⟩

/-- Helper: `BarrierLawStep` for `T.sync_warp()` in `.tileScale` mode. -/
private theorem sync_warp_barrierLawStep (R : VeriTile.Triton.RoundingModel)
    (spec : BarrierGroupConfig) (body : List Statement) (hok : checkLoopBarriers spec body = .ok ())
    (f : Expr.Frame) (tr : List BarrierEvent) :
    BarrierLawStep (scaleCtx R) spec body (f, tr) (.invoke `T.sync_warp []) (f, tr) := by
  apply barrierLawStep_of_lawStep (scaleCtx R) spec body hok rfl rfl
  exact invoke_lawStep (scaleCtx R) (Exec.execStmt_sync_warp (scaleCtx R) rfl f)

private theorem step_var_assign_lawStep (R : VeriTile.Triton.RoundingModel)
    {f f' : Expr.Frame} {x : Name} {v : Value} {z : Int}
    (hstep : Expr.step f (.assign (.variable x) v) = .ok f')
    (hframe : ∀ y, y ≠ x → ival f' y = ival f y)
    (hval : ival f' x = z)
    (heval : ∀ i, ievalG (ival f) v = some i → i = z) :
    LawStep (scaleCtx R) f (.assign (.variable x) v) f' := by
  have hexec : Exec.execStmt (scaleCtx R) f (.assign (.variable x) v) = .ok f' := by
    rw [Exec.execStmt_assign]
    cases v with
    | call _ _ => simp [scaleCtx, hstep]
    | _ => exact hstep
  refine ⟨hexec, ?_, ?_, ?_, ?_⟩
  · intro y hy; exact hframe y (fun h => hy (by subst h; exact written_assign_self y v))
  · intro x' v' i hEq hv
    injection hEq with hpx hvEq; injection hpx with hx; subst hx; subst hvEq
    rw [heval i hv, hval]
  · intro _ _ _ h; cases h
  · intro _ _ _ h; cases h

private theorem step_var_add_lawStep (R : VeriTile.Triton.RoundingModel)
    {f f' : Expr.Frame} {x : Name} {v : Value} {z : Int}
    (hstep : Expr.step f (.update (.variable x) .add v) = .ok f')
    (hframe : ∀ y, y ≠ x → ival f' y = ival f y)
    (hval : ival f' x = ival f x + z)
    (heval : ∀ i, ievalG (ival f) v = some i → i = z) :
    LawStep (scaleCtx R) f (.update (.variable x) .add v) f' := by
  have hexec : Exec.execStmt (scaleCtx R) f (.update (.variable x) .add v) = .ok f' := by
    rw [Exec.execStmt_update]; exact hstep
  refine ⟨hexec, ?_, ?_, ?_, ?_⟩
  · intro y hy; exact hframe y (fun h => hy (by subst h; exact written_update_self y .add v))
  · intro _ _ _ h; cases h
  · intro x' v' i hEq hv
    injection hEq with hpx _ hvEq; injection hpx with hx; subst hx; subst hvEq
    rw [heval i hv, hval]
  · intro _ _ _ h; cases h

private theorem step_var_sub_lawStep (R : VeriTile.Triton.RoundingModel)
    {f f' : Expr.Frame} {x : Name} {v : Value} {z : Int}
    (hstep : Expr.step f (.update (.variable x) .sub v) = .ok f')
    (hframe : ∀ y, y ≠ x → ival f' y = ival f y)
    (hval : ival f' x = ival f x - z)
    (heval : ∀ i, ievalG (ival f) v = some i → i = z) :
    LawStep (scaleCtx R) f (.update (.variable x) .sub v) f' := by
  have hexec : Exec.execStmt (scaleCtx R) f (.update (.variable x) .sub v) = .ok f' := by
    rw [Exec.execStmt_update]; exact hstep
  refine ⟨hexec, ?_, ?_, ?_, ?_⟩
  · intro y hy; exact hframe y (fun h => hy (by subst h; exact written_update_self y .sub v))
  · intro _ _ _ h; cases h
  · intro _ _ _ h; cases h
  · intro x' v' i hEq hv
    injection hEq with hpx _ hvEq; injection hpx with hx; subst hx; subst hvEq
    rw [heval i hv, hval]

private theorem zero_serial_loop_barrierLawStep (R : VeriTile.Triton.RoundingModel)
    (spec : BarrierGroupConfig) (body : List Statement) (hok : checkLoopBarriers spec body = .ok ())
    {f : Expr.Frame} {tr : List BarrierEvent}
    {ns : List Name} {args : List Argument} {code : List Statement}
    (hexec : Exec.execStmt (scaleCtx R) f (.loop ns `T.serial args code) = .ok f) :
    BarrierLawStep (scaleCtx R) spec body (f, tr) (.loop ns `T.serial args code) (f, tr) := by
  apply barrierLawStep_of_lawStep (scaleCtx R) spec body hok rfl rfl
  refine ⟨hexec, fun _ _ => rfl, ?_, ?_, ?_⟩
  · intro _ _ _ h; cases h
  · intro _ _ _ h; cases h
  · intro _ _ _ h; cases h

private theorem free_nil (st : Statement) : Free [] [st] := fun _ h => nomatch h

/-! ### Small `Expr.eval` / `Expr.step` / `Exec.runLoop` reduction helpers -/

private theorem eval_shuffle_elect (f : Expr.Frame) (n : Nat) :
    Expr.eval f (.call `T.shuffle_elect [.pos (.integer n)]) =
      Expr.shuffleElect f.names [.pos (.integer n)] := by
  rw [VeriTile.TileLang.Expr.eval]

private theorem eval_ident_int (f : Expr.Frame) (x : Name) (z : Int)
    (h : f.names.lookup x = some (.integer z)) :
    Expr.eval f (.ident x) = .ok (.integer z) := by
  rw [VeriTile.TileLang.Expr.eval]
  simp [h, Pure.pure, Except.pure]

private theorem eval_nat_lit (f : Expr.Frame) (k : Nat) (hk : k < 2 ^ 31) :
    Expr.eval f (.integer k) = .ok (.integer k) := by
  rw [VeriTile.TileLang.Expr.eval]
  have hlt : k < 2147483648 := by omega
  simp [hlt, Bind.bind, Except.bind, Pure.pure, Except.pure]

open private Expr.assign from VeriTile.TileLang.DSL.Expr in
private theorem step_assign_var_int (f : Expr.Frame) (x : Name) (v : Value) (z : Int)
    (hfix : x ∉ f.fixed)
    (he : Expr.eval f v = .ok (.integer z))
    (hold : match f.names.lookup x with | none => True | some (.integer _) => True | _ => False) :
    Expr.step f (.assign (.variable x) v) = .ok { f with names := (x, .integer z) :: f.names } := by
  simp only [VeriTile.TileLang.Expr.step, he, Bind.bind, Except.bind, Expr.assign, hfix, ↓reduceIte,
    Pure.pure, Except.pure]
  cases hlu : f.names.lookup x with
  | none => rfl
  | some s =>
    rw [hlu] at hold
    cases s with
    | integer _ => rfl
    | _ => exact False.elim hold

open private Expr.assign Expr.binary Expr.signed Expr.int32 Expr.intOf from VeriTile.TileLang.DSL.Expr in
private theorem step_update_var_add_int (f : Expr.Frame) (x : Name) (v : Value) (a b : Int)
    (hfix : x ∉ f.fixed)
    (ha : f.names.lookup x = some (.integer a))
    (hb : Expr.eval f v = .ok (.integer b))
    (hlo : -(2 ^ 31 : Int) ≤ a + b) (hhi : a + b < 2 ^ 31) :
    Expr.step f (.update (.variable x) .add v) =
      .ok { f with names := (x, .integer (a + b)) :: f.names } := by
  have heOld := eval_ident_int f x a ha
  have hbin : Expr.binary f.floats .add (.integer a) (.integer b) = .ok (.integer (a + b)) := by
    simp only [Expr.binary, Expr.intOf, Expr.signed, Expr.int32, Bool.false_or, Bool.false_eq_true, ↓reduceIte]
    have h1 : (-2147483648 : Int) ≤ a + b := by omega
    have h2 : a + b < 2147483648 := by omega
    simp [h1, h2, Bind.bind, Except.bind, Pure.pure, Except.pure]
  simp only [VeriTile.TileLang.Expr.step, heOld, hb, hbin, Bind.bind, Except.bind,
    Expr.assign, hfix, ha, ↓reduceIte, Pure.pure, Except.pure]

open private Expr.assign Expr.binary Expr.signed Expr.int32 Expr.intOf from VeriTile.TileLang.DSL.Expr in
private theorem step_update_var_sub_int (f : Expr.Frame) (x : Name) (v : Value) (a b : Int)
    (hfix : x ∉ f.fixed)
    (ha : f.names.lookup x = some (.integer a))
    (hb : Expr.eval f v = .ok (.integer b))
    (hlo : -(2 ^ 31 : Int) ≤ a - b) (hhi : a - b < 2 ^ 31) :
    Expr.step f (.update (.variable x) .sub v) =
      .ok { f with names := (x, .integer (a - b)) :: f.names } := by
  have heOld := eval_ident_int f x a ha
  have hbin : Expr.binary f.floats .sub (.integer a) (.integer b) = .ok (.integer (a - b)) := by
    simp only [Expr.binary, Expr.intOf, Expr.signed, Expr.int32, Bool.false_or, Bool.false_eq_true, ↓reduceIte]
    have h1 : (-2147483648 : Int) ≤ a - b := by omega
    have h2 : a - b < 2147483648 := by omega
    simp [h1, h2, Bind.bind, Except.bind, Pure.pure, Except.pure]
  simp only [VeriTile.TileLang.Expr.step, heOld, hb, hbin, Bind.bind, Except.bind,
    Expr.assign, hfix, ha, ↓reduceIte, Pure.pure, Except.pure]

open private Expr.binary Expr.signed Expr.int32 Expr.intOf from VeriTile.TileLang.DSL.Expr in
private theorem eval_binary_sub_int (f : Expr.Frame) (x y : Value) (a b : Int)
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b))
    (hlo : -(2 ^ 31 : Int) ≤ a - b) (hhi : a - b < 2 ^ 31) :
    Expr.eval f (.binary .sub x y) = .ok (.integer (a - b)) := by
  rw [VeriTile.TileLang.Expr.eval] <;> try (intro h; cases h)
  simp only [hx, hy, Bind.bind, Except.bind, Expr.binary, Expr.intOf, Expr.signed, Expr.int32,
    Bool.false_or, Bool.false_eq_true, ↓reduceIte]
  have h1 : (-2147483648 : Int) ≤ a - b := by omega
  have h2 : a - b < 2147483648 := by omega
  simp [h1, h2, Pure.pure, Except.pure]

open private Expr.binary Expr.signed Expr.int32 Expr.intOf from VeriTile.TileLang.DSL.Expr in
private theorem eval_binary_add_int (f : Expr.Frame) (x y : Value) (a b : Int)
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b))
    (hlo : -(2 ^ 31 : Int) ≤ a + b) (hhi : a + b < 2 ^ 31) :
    Expr.eval f (.binary .add x y) = .ok (.integer (a + b)) := by
  rw [VeriTile.TileLang.Expr.eval] <;> try (intro h; cases h)
  simp only [hx, hy, Bind.bind, Except.bind, Expr.binary, Expr.intOf, Expr.signed, Expr.int32,
    Bool.false_or, Bool.false_eq_true, ↓reduceIte]
  have h1 : (-2147483648 : Int) ≤ a + b := by omega
  have h2 : a + b < 2147483648 := by omega
  simp [h1, h2, Pure.pure, Except.pure]

open private Expr.binary Expr.signed Expr.int32 Expr.intOf from VeriTile.TileLang.DSL.Expr in
private theorem eval_binary_mul_int (f : Expr.Frame) (x y : Value) (a b : Int)
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b))
    (hlo : -(2 ^ 31 : Int) ≤ a * b) (hhi : a * b < 2 ^ 31) :
    Expr.eval f (.binary .mul x y) = .ok (.integer (a * b)) := by
  rw [VeriTile.TileLang.Expr.eval] <;> try (intro h; cases h)
  simp only [hx, hy, Bind.bind, Except.bind, Expr.binary, Expr.intOf, Expr.signed, Expr.int32,
    Bool.false_or, Bool.false_eq_true, ↓reduceIte]
  have h1 : (-2147483648 : Int) ≤ a * b := by omega
  have h2 : a * b < 2147483648 := by omega
  simp [h1, h2, Pure.pure, Except.pure]

open private Expr.binary Expr.signed Expr.int32 Expr.intOf from VeriTile.TileLang.DSL.Expr in
private theorem eval_binary_mod_0_3 (f : Expr.Frame) (x y : Value)
    (hx : Expr.eval f x = .ok (.integer 0)) (hy : Expr.eval f y = .ok (.integer 3)) :
    Expr.eval f (.binary .mod x y) = .ok (.integer 0) := by
  rw [VeriTile.TileLang.Expr.eval] <;> try (intro h; cases h)
  simp only [hx, hy, Bind.bind, Except.bind, Expr.binary, Expr.intOf, Expr.signed, Expr.int32,
    Pure.pure, Except.pure]
  rfl

open private Expr.binary Expr.intOf from VeriTile.TileLang.DSL.Expr in
private theorem eval_binary_eq_0_1 (f : Expr.Frame) (x y : Value)
    (hx : Expr.eval f x = .ok (.integer 0)) (hy : Expr.eval f y = .ok (.integer 1)) :
    Expr.eval f (.binary .eq x y) = .ok (.boolean Bool.false) := by
  rw [VeriTile.TileLang.Expr.eval] <;> try (intro h; cases h)
  simp only [hx, hy, Bind.bind, Except.bind, Expr.binary, Expr.intOf, Pure.pure, Except.pure]
  rfl

open private Expr.extreme Expr.signed Expr.int32 Expr.intOf from VeriTile.TileLang.DSL.Expr in
private theorem eval_min_int (f : Expr.Frame) (x y : Value) (a b : Int)
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b))
    (hlo : -(2 ^ 31 : Int) ≤ min a b) (hhi : min a b < 2 ^ 31) :
    Expr.eval f (.call `T.min [.pos x, .pos y]) = .ok (.integer (min a b)) := by
  rw [VeriTile.TileLang.Expr.eval]
  simp only [hx, hy, Bind.bind, Except.bind, Expr.extreme, Expr.intOf, Expr.signed, Expr.int32,
    Bool.false_or, Bool.false_eq_true, ↓reduceIte]
  have h1 : (-2147483648 : Int) ≤ min a b := by omega
  have h2 : min a b < 2147483648 := by omega
  simp [h1, h2, Pure.pure, Except.pure]

open private Expr.integer Expr.lookupView Expr.read Expr.narrow from VeriTile.TileLang.DSL.Expr in
private theorem eval_index_1d_zero_int (f : Expr.Frame) (nm : Name) (r : Expr.Region) (idx : Value)
    (z : Int) (hr : f.names.lookup nm = some (.region r))
    (haxes : r.axes = Expr.denseAxes [1]) (hdtype : r.dtype = .int) (hi64 : r.int64 = Bool.false)
    (hidx : Expr.eval f idx = .ok (.integer 0))
    (hcell : (f.memory.cell r.base).readAs .int = some z) :
    Expr.eval f (.index nm [.atIndex idx]) = .ok (.integer (Int32.ofInt z).toInt) := by
  have hsub : Expr.subscripts f [.atIndex idx] = .ok [.point 0] := by
    simp only [VeriTile.TileLang.Expr.subscripts, hidx, Expr.integer,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
  have hsel : r.select [.point 0] = .ok ⟨r.base, [], .int, Bool.false⟩ := by
    cases r with
    | mk base axes dtype int64 =>
      simp only at haxes hdtype hi64; subst haxes; subst hdtype; subst hi64
      unfold Expr.Region.select
      simp [Expr.denseAxes, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rw [VeriTile.TileLang.Expr.eval]
  simp only [Expr.lookupView, hr, hsub, hsel, Expr.read, List.isEmpty_nil, ↓reduceIte,
    hcell, Bool.false_eq_true, Expr.narrow, Bind.bind, Except.bind, Pure.pure, Except.pure]

open private Expr.integer Expr.lookupView Expr.read Expr.boolean from VeriTile.TileLang.DSL.Expr in
private theorem eval_not_index_2d_zero_bool_false (f : Expr.Frame) (nm : Name) (r : Expr.Region)
    (i0 i1 : Value) (hr : f.names.lookup nm = some (.region r))
    (haxes : r.axes = Expr.denseAxes [1, 1]) (hdtype : r.dtype = .bool) (hi64 : r.int64 = Bool.false)
    (hi0 : Expr.eval f i0 = .ok (.integer 0)) (hi1 : Expr.eval f i1 = .ok (.integer 0))
    (hcell : (f.memory.cell r.base).readAs .bool = some Bool.false) :
    Expr.eval f (.not (.index nm [.atIndex i0, .atIndex i1])) = .ok (.boolean Bool.true) := by
  have hsub : Expr.subscripts f [.atIndex i0, .atIndex i1] = .ok [.point 0, .point 0] := by
    simp only [VeriTile.TileLang.Expr.subscripts, hi0, hi1, Expr.integer,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
  have hsel : r.select [.point 0, .point 0] = .ok ⟨r.base, [], .bool, Bool.false⟩ := by
    cases r with
    | mk base axes dtype int64 =>
      simp only at haxes hdtype hi64; subst haxes; subst hdtype; subst hi64
      unfold Expr.Region.select
      simp [Expr.denseAxes, Bind.bind, Except.bind, Pure.pure, Except.pure]
  have hind : Expr.eval f (.index nm [.atIndex i0, .atIndex i1]) = .ok (.boolean Bool.false) := by
    rw [VeriTile.TileLang.Expr.eval]
    simp only [Expr.lookupView, hr, hsub, hsel, Expr.read, List.isEmpty_nil, ↓reduceIte,
      hcell, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rw [VeriTile.TileLang.Expr.eval]
  simp only [hind, Expr.boolean, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rfl

open private Exec.intBound Exec.runSerial from VeriTile.TileLang.Exec.Stmt in
private theorem execStmt_zero_serial3 (R : VeriTile.Triton.RoundingModel)
    (f : Expr.Frame) (b : Name) (loV hiV stepV : Value)
    (lo hi stp : Int) (code : List Statement)
    (hfix : f.fixed.contains b = Bool.false)
    (hlo : Expr.eval f loV = .ok (.integer lo))
    (hhi : Expr.eval f hiV = .ok (.integer hi))
    (hstp : Expr.eval f stepV = .ok (.integer stp))
    (hloNotCeil : ∀ args, loV ≠ .call `T.ceildiv args)
    (hhiNotCeil : ∀ args, hiV ≠ .call `T.ceildiv args)
    (hstpNotCeil : ∀ args, stepV ≠ .call `T.ceildiv args)
    (hpos : 0 < stp) (hge : hi ≤ lo) :
    Exec.execStmt (scaleCtx R) f (.loop [b] `T.serial [.pos loV, .pos hiV, .pos stepV] code) = .ok f := by
  have hib : ∀ (v : Value) (z : Int), Expr.eval f v = .ok (.integer z) →
      (∀ args, v ≠ .call `T.ceildiv args) → Exec.intBound f v = .ok z := by
    intro v z hv hnc
    unfold Exec.intBound
    cases v with
    | call c args =>
      by_cases hc : c = `T.ceildiv
      · subst hc; exact absurd rfl (hnc args)
      · simp [hv, Bind.bind, Except.bind, Pure.pure, Except.pure]
    | _ => simp [hv, Bind.bind, Except.bind, Pure.pure, Except.pure]
  have hbLo := hib loV lo hlo hloNotCeil
  have hbHi := hib hiV hi hhi hhiNotCeil
  have hbStp := hib stepV stp hstp hstpNotCeil
  have hform : (Statement.loop [b] `T.serial [.pos loV, .pos hiV, .pos stepV] code).loopForm =
      .ok ⟨.serial, [⟨b, loV, hiV, stepV⟩], code⟩ := rfl
  rw [Exec.execStmt_loopForm, hform]
  simp only [Bind.bind, Except.bind, Pure.pure, Except.pure, Exec.runLoop, List.map,
    List.nodup_cons, List.not_mem_nil, not_false_eq_true, List.nodup_nil, and_self, List.all_cons,
    hfix, Bool.not_false, List.all_nil, Bool.and_self, Exec.runSerial, hbLo, hbHi, hbStp]
  have hne0 : (stp == 0) = Bool.false := by
    have : stp ≠ 0 := by omega
    exact beq_false_of_ne this
  have hgt0 : stp > 0 := hpos
  have hdist : (hi - lo).toNat = 0 := by omega
  have hcnt : (stp.natAbs - 1) / stp.natAbs = 0 := by
    have hna : 1 ≤ stp.natAbs := by omega
    exact Nat.div_eq_of_lt (by omega)
  simp [hne0, hgt0, hdist, hcnt, Pure.pure, Except.pure]

private theorem k25_inner_one_round (R : VeriTile.Triton.RoundingModel)
    (outerBody : List Statement) (hok : checkLoopBarriers k25SenderConfig outerBody = .ok ())
    (memRel : DistState → DistState → Prop)
    (f1 : Expr.Frame)
    (hf1 : f1 = { k25StartFrame with
      names := (`chunk_token_idx, .integer 0) :: (`chunk_token_idx, .integer 42) :: k25StartFrame.names })
    (inner tail : List Statement) {sEnd : BarrierState} {ex : Exit}
    (hInner : inner = k25Inner ∨ inner = k26Inner)
    (htail : Run (execBarrierReadingWith (scaleCtx R) k25SenderConfig outerBody [] memRel).toReading
      (({ f1 with names := (`token_idx, .integer 1) :: f1.names }, []), fun _ => 0) tail sEnd ex) :
    Run (execBarrierReadingWith (scaleCtx R) k25SenderConfig outerBody [] memRel).toReading ((f1, []), fun _ => 0)
      (.whileLoop innerC inner :: tail) sEnd ex := by
  let f2 : Expr.Frame := { f1 with names := (`token_idx, .integer 1) :: f1.names }
  have hcond1 : (execBarrierReadingWith (scaleCtx R) k25SenderConfig outerBody [] memRel).test ((f1, []), fun _ => 0) innerC Bool.true := by
    subst hf1; show itestBarrier (valPB [] ((_, []), fun _ => 0)) (frameTest _) innerC = some Bool.true; decide
  have hcond2 : (execBarrierReadingWith (scaleCtx R) k25SenderConfig outerBody [] memRel).test ((f2, []), fun _ => 0) innerC Bool.false := by
    subst hf1; show itestBarrier (valPB [] ((_, []), fun _ => 0)) (frameTest _) innerC = some Bool.false; decide
  have hbr1 : (execBarrierReadingWith (scaleCtx R) k25SenderConfig outerBody [] memRel).test ((f1, []), fun _ => 0)
      (.binary .and
        (.binary .eq (.binary .mod (.ident `token_idx) (.ident `num_warps_per_rank))
          (.ident `send_warp_id_in_rank))
        (.call `T.shuffle_elect [.pos (.integer 32)])) Bool.false := by
    subst hf1
    show itestBarrier (valPB [] ((_, []), fun _ => 0)) (frameTest _) _ = some Bool.false
    have hleft : Expr.eval
        { k25StartFrame with names := (`chunk_token_idx, .integer 0) :: (`chunk_token_idx, .integer 42) :: k25StartFrame.names }
        (.binary .eq (.binary .mod (.ident `token_idx) (.ident `num_warps_per_rank))
          (.ident `send_warp_id_in_rank)) = .ok (.boolean Bool.false) :=
      eval_binary_eq_0_1 _ _ _
        (eval_binary_mod_0_3 _ _ _
          (eval_ident_int _ `token_idx 0 rfl)
          (eval_ident_int _ `num_warps_per_rank 3 rfl))
        (eval_ident_int _ `send_warp_id_in_rank 1 rfl)
    simp only [itestBarrier, ievalG, valPB, ival, List.not_mem_nil, ↓reduceIte, frameTest, hleft, eval_shuffle_elect]
    decide
  have hbr2 : (execBarrierReadingWith (scaleCtx R) k25SenderConfig outerBody [] memRel).test ((f1, []), fun _ => 0)
      (.not (.index `is_token_in_rank [.atIndex (.ident `token_idx), .atIndex (.ident `responsible_rank)]))
      Bool.true := by
    subst hf1
    show itestBarrier _ (frameTest _) _ = some Bool.true
    have he := eval_not_index_2d_zero_bool_false
      { k25StartFrame with names := (`chunk_token_idx, .integer 0) :: (`chunk_token_idx, .integer 42) :: k25StartFrame.names }
      `is_token_in_rank isInRankReg (.ident `token_idx) (.ident `responsible_rank)
      rfl rfl rfl rfl
      (eval_ident_int _ `token_idx 0 rfl)
      (eval_ident_int _ `responsible_rank 0 rfl)
      (by simp [k25StartFrame, k25Mem, DistState.putCell, Function.update])
    simp only [itestBarrier, frameTest, he]
  have hstepInc : Expr.step f1 (.update (.variable `token_idx) .add (.integer 1)) = .ok f2 := by
    subst hf1
    exact step_update_var_add_int _ `token_idx (.integer 1) 0 1
      (by decide) rfl (eval_nat_lit _ 1 (by decide)) (by decide) (by decide)
  have hlawInc : BarrierLawStep (scaleCtx R) k25SenderConfig outerBody (f1, [])
      (.update (.variable `token_idx) .add (.integer 1)) (f2, []) := by
    apply barrierLawStep_of_lawStep (scaleCtx R) k25SenderConfig outerBody hok rfl rfl
    refine step_var_add_lawStep R (z := 1) hstepInc ?_ ?_ (by simp [ievalG])
    · intro y hy; have hb : (y == `token_idx) = Bool.false := beq_false_of_ne hy; simp [f2, ival, List.lookup, hb]
    · subst hf1; decide
  have hbodyRun : Run (execBarrierReadingWith (scaleCtx R) k25SenderConfig outerBody [] memRel).toReading ((f1, []), fun _ => 0)
      inner ((f2, []), fun _ => 0) .cont := by
    rcases hInner with rfl | rfl
    · change Run (execBarrierReadingWith (scaleCtx R) k25SenderConfig outerBody [] memRel).toReading ((f1, []), fun _ => 0)
        (.branch (.binary .and
          (.binary .eq (.binary .mod (.ident `token_idx) (.ident `num_warps_per_rank))
            (.ident `send_warp_id_in_rank))
          (.call `T.shuffle_elect [.pos (.integer 32)])) _ [] ::
         .branch (.not (.index `is_token_in_rank [.atIndex (.ident `token_idx), .atIndex (.ident `responsible_rank)]))
          [.update (.variable `token_idx) .add (.integer 1), .continueLoop] [] :: _)
        ((f2, []), fun _ => 0) .cont
      exact Run.branch Bool.false hbr1 (Run.nil _)
        (Run.branchJump Bool.true hbr2
          (Run.leaf rfl (BarrierExecLeafWith.step (free_nil _) hlawInc (fun h => by cases h)) Run.cont) (by decide))
    · change Run (execBarrierReadingWith (scaleCtx R) k25SenderConfig outerBody [] memRel).toReading ((f1, []), fun _ => 0)
        (.branch (.binary .and
          (.binary .eq (.binary .mod (.ident `token_idx) (.ident `num_warps_per_rank))
            (.ident `send_warp_id_in_rank))
          (.call `T.shuffle_elect [.pos (.integer 32)])) _ [] ::
         .branch (.not (.index `is_token_in_rank [.atIndex (.ident `token_idx), .atIndex (.ident `responsible_rank)]))
          [.update (.variable `token_idx) .add (.integer 1), .continueLoop] [] :: _)
        ((f2, []), fun _ => 0) .cont
      exact Run.branch Bool.false hbr1 (Run.nil _)
        (Run.branchJump Bool.true hbr2
          (Run.leaf rfl (BarrierExecLeafWith.step (free_nil _) hlawInc (fun h => by cases h)) Run.cont) (by decide))
  exact Run.whileRound hcond1 hbodyRun (by decide) (Run.whileDone hcond2 htail)

private theorem k25_or_k26_outer_one_body_round (R : VeriTile.Triton.RoundingModel) (isK25 : Bool)
    (memRel : DistState → DistState → Prop) (hRefl : ∀ σ, memRel σ σ) :
    let body := if isK25 then k25Outer else k26Outer
    let rd := execBarrierReadingWith (scaleCtx R) k25SenderConfig [.whileLoop outerC body] [] memRel
    ∃ s1, Run rd.toReading ((k25StartFrame, []), fun _ => 0) body s1 .normal ∧
      s1.1.2 = [.named 0 96] ∧
      rd.val s1 `token_idx = 1 ∧
      rd.val s1 `token_end_idx = 1 ∧
      rd.val s1 `cached_channel_tail_idx = 0 := by
  intro body rd
  have hok : checkLoopBarriers k25SenderConfig [.whileLoop outerC body] = .ok () := by
    cases isK25
    · exact k26Outer_while_checkLoopBarriers
    · exact k25Outer_while_checkLoopBarriers
  -- Notice `alloc_var` is relational: we instantiate with an arbitrary non-zero value `42` to
  -- exercise that `chunk_token_idx = 0` overwrites it (no `0`-pinning!).
  let fAlloc : Expr.Frame := { k25StartFrame with names := (`chunk_token_idx, .integer 42) :: k25StartFrame.names }
  let f1 : Expr.Frame := { k25StartFrame with
    names := (`chunk_token_idx, .integer 0) :: (`chunk_token_idx, .integer 42) :: k25StartFrame.names }
  let f2 : Expr.Frame := { f1 with names := (`token_idx, .integer 1) :: f1.names }
  refine ⟨((f2, [.named 0 96]), fun _ => 0), ?_, rfl, rfl, rfl, rfl⟩
  have helect32 : rd.test ((k25StartFrame, []), fun _ => 0)
      (.call `T.shuffle_elect [.pos (.integer 32)]) Bool.false := by
    show itestBarrier _ (frameTest k25StartFrame) _ = some Bool.false
    simp only [itestBarrier, frameTest, eval_shuffle_elect]; decide
  have helect96 : rd.test ((f2, [.named 0 96]), fun _ => 0)
      (.call `T.shuffle_elect [.pos (.integer 96)]) Bool.false := by
    show itestBarrier _ (frameTest f2) _ = some Bool.false
    simp only [itestBarrier, frameTest, eval_shuffle_elect]; decide
  have hk25TailCond : rd.test ((f2, [.named 0 96]), fun _ => 0)
      (.binary .and (.binary .eq (.ident `send_warp_id_in_rank) (.integer 0))
        (.call `T.shuffle_elect [.pos (.integer 32)])) Bool.false := by
    show itestBarrier _ (frameTest f2) _ = some Bool.false
    simp only [itestBarrier, ievalG, valPB, ival, List.not_mem_nil, ↓reduceIte, frameTest, eval_shuffle_elect]
    decide
  have hAlloc : BarrierLawStep (scaleCtx R) k25SenderConfig [.whileLoop outerC body] (k25StartFrame, [])
      (.assign (.variable `chunk_token_idx) (.call `T.alloc_var [.pos (.string "int32")])) (fAlloc, []) :=
    alloc_var_str_barrierLawStep (scaleCtx R) k25SenderConfig [.whileLoop outerC body] hok k25StartFrame [] `chunk_token_idx 42 rfl
  have hSetZeroStep : Expr.step fAlloc (.assign (.variable `chunk_token_idx) (.integer 0)) = .ok f1 :=
    step_assign_var_int fAlloc `chunk_token_idx (.integer 0) 0 (by decide)
      (eval_nat_lit fAlloc 0 (by decide)) (by show True; trivial)
  have hSetZero : BarrierLawStep (scaleCtx R) k25SenderConfig [.whileLoop outerC body] (fAlloc, [])
      (.assign (.variable `chunk_token_idx) (.integer 0)) (f1, []) := by
    apply barrierLawStep_of_lawStep (scaleCtx R) k25SenderConfig [.whileLoop outerC body] hok rfl rfl
    refine step_var_assign_lawStep R (z := 0) hSetZeroStep ?_ (by decide) (by simp [ievalG])
    intro y hy; have hb : (y == `chunk_token_idx) = Bool.false := beq_false_of_ne hy; simp [f1, fAlloc, ival, List.lookup, hb]
  have hSync : BarrierLawStep (scaleCtx R) k25SenderConfig [.whileLoop outerC body] (f2, [])
      (.invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)])
      (f2, [.named 0 96]) :=
    sync_threads_2_barrierLawStep (scaleCtx R) k25SenderConfig [.whileLoop outerC body] hok rfl f2 []
      (.ident `responsible_rank) (.ident `num_threads_per_rank) 0 96
      (eval_ident_int f2 `responsible_rank 0 rfl)
      (eval_ident_int f2 `num_threads_per_rank 96 rfl) (by decide)
  cases isK25
  · have htail : Run rd.toReading ((f2, []), fun _ => 0)
        (k26Outer.drop 5) ((f2, [.named 0 96]), fun _ => 0) .normal := by
      change Run rd.toReading ((f2, []), fun _ => 0)
        [.invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)],
         .branch (.call `T.shuffle_elect [.pos (.integer 96)]) _ []]
        ((f2, [.named 0 96]), fun _ => 0) .normal
      exact Run.leaf rfl (BarrierExecLeafWith.step (free_nil _) hSync (fun _ => hRefl _))
        (Run.branch Bool.false helect96 (Run.nil _) (Run.nil _))
    have hmid := k25_inner_one_round R [.whileLoop outerC k26Outer] hok memRel f1 rfl k26Inner (k26Outer.drop 5) (Or.inr rfl) htail
    change Run rd.toReading ((k25StartFrame, []), fun _ => 0)
      (.branch (.call `T.shuffle_elect [.pos (.integer 32)]) _ [] ::
       .invoke `T.sync_warp [] ::
       .assign (.variable `chunk_token_idx) (.call `T.alloc_var [.pos (.string "int32")]) ::
       .assign (.variable `chunk_token_idx) (.integer 0) ::
       .whileLoop innerC k26Inner :: k26Outer.drop 5)
      ((f2, [.named 0 96]), fun _ => 0) .normal
    exact Run.branch Bool.false helect32 (Run.nil _)
      (Run.leaf rfl (BarrierExecLeafWith.step (free_nil _) (sync_warp_barrierLawStep R k25SenderConfig _ hok k25StartFrame []) (fun h => by cases h))
        (Run.leaf rfl (BarrierExecLeafWith.step (free_nil _) hAlloc (fun h => by cases h))
          (Run.leaf rfl (BarrierExecLeafWith.step (free_nil _) hSetZero (fun h => by cases h)) hmid)))
  · have htail : Run rd.toReading ((f2, []), fun _ => 0)
        (k25Outer.drop 5) ((f2, [.named 0 96]), fun _ => 0) .normal := by
      change Run rd.toReading ((f2, []), fun _ => 0)
        [.invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)],
         .branch (.binary .and (.binary .eq (.ident `send_warp_id_in_rank) (.integer 0))
           (.call `T.shuffle_elect [.pos (.integer 32)])) _ []]
        ((f2, [.named 0 96]), fun _ => 0) .normal
      exact Run.leaf rfl (BarrierExecLeafWith.step (free_nil _) hSync (fun _ => hRefl _))
        (Run.branch Bool.false hk25TailCond (Run.nil _) (Run.nil _))
    have hmid := k25_inner_one_round R [.whileLoop outerC k25Outer] hok memRel f1 rfl k25Inner (k25Outer.drop 5) (Or.inl rfl) htail
    change Run rd.toReading ((k25StartFrame, []), fun _ => 0)
      (.branch (.call `T.shuffle_elect [.pos (.integer 32)]) _ [] ::
       .invoke `T.sync_warp [] ::
       .assign (.variable `chunk_token_idx) (.call `T.alloc_var [.pos (.string "int32")]) ::
       .assign (.variable `chunk_token_idx) (.integer 0) ::
       .whileLoop innerC k25Inner :: k25Outer.drop 5)
      ((f2, [.named 0 96]), fun _ => 0) .normal
    exact Run.branch Bool.false helect32 (Run.nil _)
      (Run.leaf rfl (BarrierExecLeafWith.step (free_nil _) (sync_warp_barrierLawStep R k25SenderConfig _ hok k25StartFrame []) (fun h => by cases h))
        (Run.leaf rfl (BarrierExecLeafWith.step (free_nil _) hAlloc (fun h => by cases h))
          (Run.leaf rfl (BarrierExecLeafWith.step (free_nil _) hSetZero (fun h => by cases h)) hmid)))

/-- **K25 `DD:332` (`k25Outer`) enters `execBarrierReading` with `≥ 1` round** (`DD:410` named
group barrier `[.named 0 96]`, `token_idx : 0 → 1`). Narrow path (F1-g): `is_token_in_rank = false`
takes the `continue` path at `DD:352–354`. -/
theorem k25Outer_ge_one_round (R : VeriTile.Triton.RoundingModel) :
    let rd := execBarrierReading (scaleCtx R) k25SenderConfig [.whileLoop outerC k25Outer] []
    ∃ s1, Run rd.toReading ((k25StartFrame, []), fun _ => 0) [.whileLoop outerC k25Outer] s1 .normal ∧
      s1.1.2 = [.named 0 96] ∧ rd.val s1 `token_idx = 1 := by
  intro rd
  obtain ⟨s1, hbody, htr, htok, hEnd, _⟩ :=
    k25_or_k26_outer_one_body_round R Bool.true (fun _ _ => True) (fun _ => trivial)
  have houter1 : rd.test ((k25StartFrame, []), fun _ => 0) outerC Bool.true := by
    show itestBarrier (valPB [] ((k25StartFrame, []), fun _ => 0)) (frameTest k25StartFrame) outerC = some Bool.true; decide
  have houter2 : rd.test s1 outerC Bool.false := by
    show itestBarrier (valPB [] s1) (frameTest s1.1.1) outerC = some Bool.false
    simp [itestBarrier, ievalG, outerC, show valPB [] s1 `token_idx = 1 from htok,
      show valPB [] s1 `token_end_idx = 1 from hEnd]
  exact ⟨s1, Run.whileRound houter1 hbody (by decide) (Run.whileDone houter2 (Run.nil _)), htr, htok⟩

/-- **K26 `DD:601` (`k26Outer`) enters `execBarrierReading` with `≥ 1` round** (`DD:652` named
group barrier `[.named 0 96]`, `token_idx : 0 → 1`). Narrow path (F1-g): `is_token_in_rank = false`. -/
theorem k26Outer_ge_one_round (R : VeriTile.Triton.RoundingModel) :
    let rd := execBarrierReading (scaleCtx R) k25SenderConfig [.whileLoop outerC k26Outer] []
    ∃ s1, Run rd.toReading ((k25StartFrame, []), fun _ => 0) [.whileLoop outerC k26Outer] s1 .normal ∧
      s1.1.2 = [.named 0 96] ∧ rd.val s1 `token_idx = 1 := by
  intro rd
  obtain ⟨s1, hbody, htr, htok, hEnd, _⟩ :=
    k25_or_k26_outer_one_body_round R Bool.false (fun _ _ => True) (fun _ => trivial)
  have houter1 : rd.test ((k25StartFrame, []), fun _ => 0) outerC Bool.true := by
    show itestBarrier (valPB [] ((k25StartFrame, []), fun _ => 0)) (frameTest k25StartFrame) outerC = some Bool.true; decide
  have houter2 : rd.test s1 outerC Bool.false := by
    show itestBarrier (valPB [] s1) (frameTest s1.1.1) outerC = some Bool.false
    simp [itestBarrier, ievalG, outerC, show valPB [] s1 `token_idx = 1 from htok,
      show valPB [] s1 `token_end_idx = 1 from hEnd]
  exact ⟨s1, Run.whileRound houter1 hbody (by decide) (Run.whileDone houter2 (Run.nil _)), htr, htok⟩

/-- **Non-vacuity of `execBarrier_k26_uniform_rounds_proved` at `Rounds = 1` (Option (a)):**
unlike `execReading` (where `exec_k26_rounds_zero` forced `Rounds = 0`), `hsend` is inhabited for
`Rounds = 1` across `DD:652` (`[.named 0 96]`) under `PreserveReadOnly isInRankReg`, and
`execBarrier_k26_uniform_rounds_proved` concludes uniform `cached_channel_tail_idx` at `k = 1`! -/
theorem k26_uniform_rounds_ge_one_witness (R : VeriTile.Triton.RoundingModel) :
    let rd := execBarrierReadingWith (scaleCtx R) k25SenderConfig [.whileLoop outerC k26Outer] []
      (PreserveReadOnly isInRankReg)
    ∃ w : Nat → Nat → BarrierState,
      (∀ a, ∀ k < 1, ∃ e, Run rd.toReading (w a k) k26Outer (w a (k + 1)) e) ∧
      (∀ a, (w a 1).1.2 = [.named 0 96]) ∧
      (∀ a b, ∀ k ≤ 1, rd.val (w a k) `cached_channel_tail_idx = rd.val (w b k) `cached_channel_tail_idx) := by
  intro rd
  obtain ⟨s1, hbody, htr, _, _, _⟩ :=
    k25_or_k26_outer_one_body_round R Bool.false (PreserveReadOnly isInRankReg) (fun _ _ _ _ => rfl)
  let w : Nat → Nat → BarrierState := fun _ k => if k = 0 then ((k25StartFrame, []), fun _ => 0) else s1
  have hsend : ∀ a, ∀ k < 1, ∃ e, Run rd.toReading (w a k) k26Outer (w a (k + 1)) e := by
    intro _ k hk
    have hk0 : k = 0 := by omega
    subst hk0
    exact ⟨.normal, hbody⟩
  have hInv0 : ∀ a, K26BarrierSenderInv isInRankReg k25Mem (w a 0) := by
    intro _
    have hNone : k25StartFrame.names.lookup `send_head = none := by decide
    refine ⟨⟨rfl, fun _ _ _ => rfl⟩, fun W hw => ?_⟩
    simp [w, hNone] at hw
  have hentry : ∀ a b, Agree rd.toReading k26U' (w a 0) (w b 0) := fun _ _ _ _ => rfl
  exact ⟨w, hsend, fun _ => htr,
    execBarrier_k26_uniform_rounds_proved (scaleCtx R) [] isInRankReg k25Mem
      (by simp) (by simp) 1 w hsend hInv0 hentry⟩

/-- **Option (a) necessity of `PreserveReadOnly isInRankReg` for K26:** under unrestricted
`execBarrierReading` (`memRel := fun _ _ => True`), `DD:652`'s `BarrierExecStep.sync2` CAN clobber
`is_token_in_rank[0, 0]` (`false → true`), violating `K26BarrierSenderInv isInRankReg k25Mem`.
This shows `PreserveReadOnly` is not vacuous and K26 sender uniformity genuinely depends on the
host read-only input invariant across the barrier. -/
theorem k26_unrestricted_sync2_can_clobber_is_token_in_rank (R : VeriTile.Triton.RoundingModel) :
    let rd := execBarrierReading (scaleCtx R) k25SenderConfig [.whileLoop outerC k26Outer] []
    let s0 : BarrierState := ((k25StartFrame, []), fun _ => 0)
    ∃ s1, rd.leaf s0
        (.invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)]) s1 ∧
      K26BarrierSenderInv isInRankReg k25Mem s0 ∧
      ¬ K26BarrierSenderInv isInRankReg k25Mem s1 := by
  intro rd s0
  let σClob : DistState :=
    (DistState.single default).putCell isInRankReg.base (VeriTile.Triton.MemCell.of .bool Bool.true)
  let s1 : BarrierState := (({ k25StartFrame with memory := σClob }, [.named 0 96]), fun _ => 0)
  have hok := k26Outer_while_checkLoopBarriers
  have hSync : BarrierLawStep (scaleCtx R) k25SenderConfig [.whileLoop outerC k26Outer] (k25StartFrame, [])
      (.invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)])
      ({ k25StartFrame with memory := σClob }, [.named 0 96]) :=
    sync_threads_2_barrierLawStep (scaleCtx R) k25SenderConfig [.whileLoop outerC k26Outer] hok rfl
      k25StartFrame [] (.ident `responsible_rank) (.ident `num_threads_per_rank) 0 96
      (eval_ident_int k25StartFrame `responsible_rank 0 rfl)
      (eval_ident_int k25StartFrame `num_threads_per_rank 96 rfl) (by decide) σClob
  have hInv0 : K26BarrierSenderInv isInRankReg k25Mem s0 := by
    have hNone : k25StartFrame.names.lookup `send_head = none := by decide
    refine ⟨⟨rfl, fun _ _ _ => rfl⟩, fun W hw => ?_⟩
    simp [s0, hNone] at hw
  have hNotInv1 : ¬ K26BarrierSenderInv isInRankReg k25Mem s1 := by
    intro hinv
    have hcell := hinv.1.2 isInRankReg.base rfl rfl
    have hread : (σClob.cell isInRankReg.base).readAs .bool = (k25Mem.cell isInRankReg.base).readAs .bool :=
      congrArg (fun c => c.readAs .bool) hcell
    simp [σClob, k25Mem, DistState.putCell, Function.update] at hread
  exact ⟨s1, BarrierExecLeafWith.step (free_nil _) hSync (fun _ => trivial), hInv0, hNotInv1⟩

/-- **K28 `DC:171` (`k28Loop`) enters `execBarrierReading` with `≥ 1` round** (`DC:216` named
group barrier `[.named 0 96]`, `send_rank_id = 0`, `threads_per_rank = 96`, `token_idx : 0 → 1`). -/
theorem k28Loop_ge_one_round (R : VeriTile.Triton.RoundingModel) :
    let rd := execBarrierReading (scaleCtx R) k28SenderConfig [.whileLoop outerC k28Loop] []
    ∃ s1, Run rd.toReading ((k28StartFrame, []), fun _ => 0) [.whileLoop outerC k28Loop] s1 .normal ∧
      s1.1.2 = [.named 0 96] ∧ rd.val s1 `token_idx = 1 := by
  intro rd
  have hok := k28Loop_while_checkLoopBarriers
  let f1 : Expr.Frame := { k28StartFrame with names := (`num_round_tokens, .integer 1) :: k28StartFrame.names }
  let f2 : Expr.Frame := { f1 with names := (`token_idx, .integer 1) :: f1.names }
  let f3 : Expr.Frame := { f2 with names := (`current_channel_tail_idx, .integer 1) :: f2.names }
  refine ⟨((f3, [.named 0 96]), fun _ => 0), ?_, rfl, rfl⟩
  have houter1 : rd.test ((k28StartFrame, []), fun _ => 0) outerC Bool.true := by
    show itestBarrier _ _ outerC = some Bool.true; decide
  have houter2 : rd.test ((f3, [.named 0 96]), fun _ => 0) outerC Bool.false := by
    show itestBarrier _ _ outerC = some Bool.false; decide
  have hMinEval : Expr.eval k28StartFrame
      (.call `T.min [.pos (.ident `num_max_send_tokens),
        .pos (.binary .sub (.ident `token_end_idx) (.ident `token_idx))]) = .ok (.integer 1) :=
    eval_min_int k28StartFrame _ _ 1 1
      (eval_ident_int k28StartFrame `num_max_send_tokens 1 rfl)
      (eval_binary_sub_int k28StartFrame _ _ 1 0
        (eval_ident_int k28StartFrame `token_end_idx 1 rfl)
        (eval_ident_int k28StartFrame `token_idx 0 rfl) (by decide) (by decide))
      (by decide) (by decide)
  have hMinStep : Expr.step k28StartFrame
      (.assign (.variable `num_round_tokens)
        (.call `T.min [.pos (.ident `num_max_send_tokens),
          .pos (.binary .sub (.ident `token_end_idx) (.ident `token_idx))])) = .ok f1 :=
    step_assign_var_int k28StartFrame `num_round_tokens _ 1 (by decide) hMinEval (by show True; trivial)
  have hMinLaw : BarrierLawStep (scaleCtx R) k28SenderConfig [.whileLoop outerC k28Loop] (k28StartFrame, [])
      (.assign (.variable `num_round_tokens)
        (.call `T.min [.pos (.ident `num_max_send_tokens),
          .pos (.binary .sub (.ident `token_end_idx) (.ident `token_idx))])) (f1, []) := by
    apply barrierLawStep_of_lawStep (scaleCtx R) k28SenderConfig _ hok rfl rfl
    refine step_var_assign_lawStep R (z := 1) hMinStep ?_ (by decide) ?_
    · intro y hy; have hb : (y == `num_round_tokens) = Bool.false := beq_false_of_ne hy; simp [f1, ival, List.lookup, hb]
    · intro i hi
      have h0 : ievalG (ival k28StartFrame) (.call `T.min [.pos (.ident `num_max_send_tokens),
          .pos (.binary .sub (.ident `token_end_idx) (.ident `token_idx))]) = some 1 := by decide
      rw [h0] at hi; exact (Option.some.inj hi).symm
  have helect32 : rd.test ((f1, []), fun _ => 0) (.call `T.shuffle_elect [.pos (.integer 32)]) Bool.false := by
    show itestBarrier _ (frameTest f1) _ = some Bool.false
    simp only [itestBarrier, frameTest, eval_shuffle_elect]; decide
  have helect96 : rd.test ((f3, [.named 0 96]), fun _ => 0) (.call `T.shuffle_elect [.pos (.integer 96)]) Bool.false := by
    show itestBarrier _ (frameTest f3) _ = some Bool.false
    simp only [itestBarrier, frameTest, eval_shuffle_elect]; decide
  have hLoopZero : ∀ code, Exec.execStmt (scaleCtx R) f1
      (.loop [`i] `T.serial
        [.pos (.ident `send_warp_id_in_rank), .pos (.ident `num_round_tokens), .pos (.ident `warps_per_rank)]
        code) = .ok f1 := fun code =>
    execStmt_zero_serial3 R f1 `i _ _ _ 1 1 3 code rfl
      (eval_ident_int f1 `send_warp_id_in_rank 1 rfl)
      (eval_ident_int f1 `num_round_tokens 1 rfl)
      (eval_ident_int f1 `warps_per_rank 3 rfl)
      (fun _ h => by cases h) (fun _ h => by cases h) (fun _ h => by cases h)
      (by decide) (by decide)
  have hTokStep : Expr.step f1 (.update (.variable `token_idx) .add (.ident `num_round_tokens)) = .ok f2 :=
    step_update_var_add_int f1 `token_idx (.ident `num_round_tokens) 0 1 (by decide) rfl
      (eval_ident_int f1 `num_round_tokens 1 rfl) (by decide) (by decide)
  have hTokLaw : BarrierLawStep (scaleCtx R) k28SenderConfig [.whileLoop outerC k28Loop] (f1, [])
      (.update (.variable `token_idx) .add (.ident `num_round_tokens)) (f2, []) := by
    apply barrierLawStep_of_lawStep (scaleCtx R) k28SenderConfig _ hok rfl rfl
    refine step_var_add_lawStep R (z := 1) hTokStep ?_ (by decide) ?_
    · intro y hy; have hb : (y == `token_idx) = Bool.false := beq_false_of_ne hy; simp [f2, ival, List.lookup, hb]
    · intro i hi; have h0 : ievalG (ival f1) (.ident `num_round_tokens) = some 1 := by decide
      rw [h0] at hi; exact (Option.some.inj hi).symm
  have hTailStep : Expr.step f2 (.update (.variable `current_channel_tail_idx) .add (.ident `num_round_tokens)) = .ok f3 :=
    step_update_var_add_int f2 `current_channel_tail_idx (.ident `num_round_tokens) 0 1 (by decide) rfl
      (eval_ident_int f2 `num_round_tokens 1 rfl) (by decide) (by decide)
  have hTailLaw : BarrierLawStep (scaleCtx R) k28SenderConfig [.whileLoop outerC k28Loop] (f2, [])
      (.update (.variable `current_channel_tail_idx) .add (.ident `num_round_tokens)) (f3, []) := by
    apply barrierLawStep_of_lawStep (scaleCtx R) k28SenderConfig _ hok rfl rfl
    refine step_var_add_lawStep R (z := 1) hTailStep ?_ (by decide) ?_
    · intro y hy; have hb : (y == `current_channel_tail_idx) = Bool.false := beq_false_of_ne hy; simp [f3, ival, List.lookup, hb]
    · intro i hi; have h0 : ievalG (ival f2) (.ident `num_round_tokens) = some 1 := by decide
      rw [h0] at hi; exact (Option.some.inj hi).symm
  have hSync : BarrierLawStep (scaleCtx R) k28SenderConfig [.whileLoop outerC k28Loop] (f3, [])
      (.invoke `T.sync_threads [.pos (.ident `send_rank_id), .pos (.ident `threads_per_rank)])
      (f3, [.named 0 96]) :=
    sync_threads_2_barrierLawStep (scaleCtx R) k28SenderConfig _ hok rfl f3 []
      (.ident `send_rank_id) (.ident `threads_per_rank) 0 96
      (eval_ident_int f3 `send_rank_id 0 rfl)
      (eval_ident_int f3 `threads_per_rank 96 rfl) (by decide)
  have hbody : Run rd.toReading ((k28StartFrame, []), fun _ => 0)
      k28Loop ((f3, [.named 0 96]), fun _ => 0) .normal := by
    change Run rd.toReading ((k28StartFrame, []), fun _ => 0)
      [.assign (.variable `num_round_tokens)
         (.call `T.min [.pos (.ident `num_max_send_tokens),
           .pos (.binary .sub (.ident `token_end_idx) (.ident `token_idx))]),
       .branch (.call `T.shuffle_elect [.pos (.integer 32)]) _ [],
       .invoke `T.sync_warp [],
       .loop [`i] `T.serial
         [.pos (.ident `send_warp_id_in_rank), .pos (.ident `num_round_tokens), .pos (.ident `warps_per_rank)] _,
       .update (.variable `token_idx) .add (.ident `num_round_tokens),
       .update (.variable `current_channel_tail_idx) .add (.ident `num_round_tokens),
       .invoke `T.sync_threads [.pos (.ident `send_rank_id), .pos (.ident `threads_per_rank)],
       .branch (.call `T.shuffle_elect [.pos (.integer 96)]) _ []]
      ((f3, [.named 0 96]), fun _ => 0) .normal
    exact Run.leaf rfl (BarrierExecLeafWith.step (free_nil _) hMinLaw (fun _ => trivial))
      (Run.branch Bool.false helect32 (Run.nil _)
        (Run.leaf rfl (BarrierExecLeafWith.step (free_nil _) (sync_warp_barrierLawStep R k28SenderConfig _ hok f1 []) (fun _ => trivial))
          (Run.leaf rfl (BarrierExecLeafWith.step (free_nil _) (zero_serial_loop_barrierLawStep R k28SenderConfig _ hok (hLoopZero _)) (fun _ => trivial))
            (Run.leaf rfl (BarrierExecLeafWith.step (free_nil _) hTokLaw (fun _ => trivial))
              (Run.leaf rfl (BarrierExecLeafWith.step (free_nil _) hTailLaw (fun _ => trivial))
                (Run.leaf rfl (BarrierExecLeafWith.step (free_nil _) hSync (fun _ => trivial))
                  (Run.branch Bool.false helect96 (Run.nil _) (Run.nil _))))))))
  exact Run.whileRound houter1 hbody (by decide) (Run.whileDone houter2 (Run.nil _))

private def k25RecvMemBefore : DistState :=
  (DistState.single default).putCell sharedTailReg.base (VeriTile.Triton.MemCell.of .int 0)

private theorem k25Recv_ge_one_round_from (R : VeriTile.Triton.RoundingModel) (σ0 : DistState) :
    let rd := execBarrierReading (scaleCtx R) k25RecvConfig [.whileLoop recvC k25Recv] []
    let f0 : Expr.Frame := { k25RecvStartFrame with memory := σ0 }
    ∃ s1, Run rd.toReading ((f0, []), fun _ => 0) [.whileLoop recvC k25Recv] s1 .normal ∧
      s1.1.2 = [.named 0 96, .named 0 96] ∧
      rd.val s1 `cached_channel_tail_idx = 1 ∧
      rd.val s1 `num_tokens_to_recv = 0 := by
  intro rd f0
  have hok := k25Recv_while_checkLoopBarriers
  let f1 : Expr.Frame := { k25RecvStartFrame with names := (`cached_channel_tail_idx, .integer 1) :: k25RecvStartFrame.names }
  let f2 : Expr.Frame := { f1 with names := (`num_cur_recv_tokens, .integer 1) :: f1.names }
  let f3 : Expr.Frame := { f2 with names := (`cached_channel_head_idx, .integer 1) :: f2.names }
  let f4 : Expr.Frame := { f3 with names := (`total_offset, .integer 1) :: f3.names }
  let f5 : Expr.Frame := { f4 with names := (`num_tokens_to_recv, .integer 0) :: f4.names }
  refine ⟨((f5, [.named 0 96, .named 0 96]), fun _ => 0), ?_, rfl, rfl, rfl⟩
  have hrecv1 : rd.test ((f0, []), fun _ => 0) recvC Bool.true := by
    show itestBarrier (valPB [] ((f0, []), fun _ => 0)) (frameTest f0) recvC = some Bool.true
    have hv : valPB [] ((f0, []), fun _ => 0) numN = 1 := rfl
    simp [itestBarrier, ievalG, recvC, hv]
  have hrecv2 : rd.test ((f5, [.named 0 96, .named 0 96]), fun _ => 0) recvC Bool.false := by
    show itestBarrier _ _ recvC = some Bool.false; decide
  have hpollFalse : rd.test ((f0, []), fun _ => 0)
      (.binary .eq (.ident `recv_thread_id_in_rank) (.integer 0)) Bool.false := by
    show itestBarrier (valPB [] ((f0, []), fun _ => 0)) (frameTest f0) _ = some Bool.false
    have hv : valPB [] ((f0, []), fun _ => 0) `recv_thread_id_in_rank = 32 := rfl
    simp [itestBarrier, ievalG, hv]
  have hSync1 : BarrierLawStep (scaleCtx R) k25RecvConfig [.whileLoop recvC k25Recv] (f0, [])
      (.invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)])
      (k25RecvStartFrame, [.named 0 96]) := by
    simpa [f0, k25RecvStartFrame] using
      sync_threads_2_barrierLawStep (scaleCtx R) k25RecvConfig _ hok rfl f0 []
        (.ident `responsible_rank) (.ident `num_threads_per_rank) 0 96
        (eval_ident_int f0 `responsible_rank 0 rfl)
        (eval_ident_int f0 `num_threads_per_rank 96 rfl) (by decide) k25RecvMem
  have hReadTailEval : Expr.eval k25RecvStartFrame
      (.index `shared_channel_tail_idx [.atIndex (.ident `responsible_rank)]) = .ok (.integer 1) := by
    simpa using eval_index_1d_zero_int k25RecvStartFrame `shared_channel_tail_idx sharedTailReg
      (.ident `responsible_rank) 1 rfl rfl rfl rfl
      (eval_ident_int k25RecvStartFrame `responsible_rank 0 rfl)
      (by simp [k25RecvStartFrame, k25RecvMem, DistState.putCell, Function.update])
  have hReadTailStep : Expr.step k25RecvStartFrame
      (.assign (.variable `cached_channel_tail_idx)
        (.index `shared_channel_tail_idx [.atIndex (.ident `responsible_rank)])) = .ok f1 :=
    step_assign_var_int k25RecvStartFrame `cached_channel_tail_idx _ 1 (by decide) hReadTailEval (by show True; trivial)
  have hReadTail : BarrierLawStep (scaleCtx R) k25RecvConfig [.whileLoop recvC k25Recv] (k25RecvStartFrame, [.named 0 96])
      (.assign (.variable `cached_channel_tail_idx)
        (.index `shared_channel_tail_idx [.atIndex (.ident `responsible_rank)])) (f1, [.named 0 96]) := by
    apply barrierLawStep_of_lawStep (scaleCtx R) k25RecvConfig _ hok rfl rfl
    refine step_var_assign_lawStep R (z := 1) hReadTailStep ?_ (by decide) (by simp [ievalG])
    intro y hy; have hb : (y == `cached_channel_tail_idx) = Bool.false := beq_false_of_ne hy; simp [f1, ival, List.lookup, hb]
  have hNumCurStep : Expr.step f1
      (.assign (.variable `num_cur_recv_tokens)
        (.binary .sub (.ident `cached_channel_tail_idx) (.ident `cached_channel_head_idx))) = .ok f2 :=
    step_assign_var_int f1 `num_cur_recv_tokens _ 1 (by decide)
      (eval_binary_sub_int f1 _ _ 1 0
        (eval_ident_int f1 `cached_channel_tail_idx 1 rfl)
        (eval_ident_int f1 `cached_channel_head_idx 0 rfl) (by decide) (by decide))
      (by show True; trivial)
  have hNumCur : BarrierLawStep (scaleCtx R) k25RecvConfig [.whileLoop recvC k25Recv] (f1, [.named 0 96])
      (.assign (.variable `num_cur_recv_tokens)
        (.binary .sub (.ident `cached_channel_tail_idx) (.ident `cached_channel_head_idx))) (f2, [.named 0 96]) := by
    apply barrierLawStep_of_lawStep (scaleCtx R) k25RecvConfig _ hok rfl rfl
    refine step_var_assign_lawStep R (z := 1) hNumCurStep ?_ (by decide) ?_
    · intro y hy; have hb : (y == `num_cur_recv_tokens) = Bool.false := beq_false_of_ne hy; simp [f2, ival, List.lookup, hb]
    · intro i hi
      have h0 : ievalG (ival f1) (.binary .sub (.ident `cached_channel_tail_idx) (.ident `cached_channel_head_idx)) = some 1 := by decide
      rw [h0] at hi; exact (Option.some.inj hi).symm
  have hLoop1 : ∀ code, Exec.execStmt (scaleCtx R) f2
      (.loop [`chunk_idx] `T.serial
        [.pos (.ident `recv_warp_id_in_rank), .pos (.ident `num_cur_recv_tokens), .pos (.ident `num_warps_per_rank)]
        code) = .ok f2 := fun code =>
    execStmt_zero_serial3 R f2 `chunk_idx _ _ _ 1 1 3 code rfl
      (eval_ident_int f2 `recv_warp_id_in_rank 1 rfl)
      (eval_ident_int f2 `num_cur_recv_tokens 1 rfl)
      (eval_ident_int f2 `num_warps_per_rank 3 rfl)
      (fun _ h => by cases h) (fun _ h => by cases h) (fun _ h => by cases h) (by decide) (by decide)
  have hLoop2 : ∀ code, Exec.execStmt (scaleCtx R) f2
      (.loop [`chunk_idx] `T.serial
        [.pos (.binary .add (.ident `cached_channel_head_idx) (.ident `recv_thread_id_in_rank)),
         .pos (.ident `cached_channel_tail_idx), .pos (.ident `num_threads_per_rank)]
        code) = .ok f2 := fun code =>
    execStmt_zero_serial3 R f2 `chunk_idx _ _ _ 32 1 96 code rfl
      (eval_binary_add_int f2 _ _ 0 32
        (eval_ident_int f2 `cached_channel_head_idx 0 rfl)
        (eval_ident_int f2 `recv_thread_id_in_rank 32 rfl) (by decide) (by decide))
      (eval_ident_int f2 `cached_channel_tail_idx 1 rfl)
      (eval_ident_int f2 `num_threads_per_rank 96 rfl)
      (fun _ h => by cases h) (fun _ h => by cases h) (fun _ h => by cases h) (by decide) (by decide)
  have hLoop3 : ∀ code, Exec.execStmt (scaleCtx R) f2
      (.loop [`idx] `T.serial
        [.pos (.ident `recv_thread_id_in_rank),
         .pos (.binary .mul (.ident `num_cur_recv_tokens) (.ident `num_topk)),
         .pos (.ident `num_threads_per_rank)]
        code) = .ok f2 := fun code =>
    execStmt_zero_serial3 R f2 `idx _ _ _ 32 1 96 code rfl
      (eval_ident_int f2 `recv_thread_id_in_rank 32 rfl)
      (eval_binary_mul_int f2 _ _ 1 1
        (eval_ident_int f2 `num_cur_recv_tokens 1 rfl)
        (eval_ident_int f2 `num_topk 1 rfl) (by decide) (by decide))
      (eval_ident_int f2 `num_threads_per_rank 96 rfl)
      (fun _ h => by cases h) (fun _ h => by cases h) (fun _ h => by cases h) (by decide) (by decide)
  have hHeadStep : Expr.step f2 (.update (.variable `cached_channel_head_idx) .add (.ident `num_cur_recv_tokens)) = .ok f3 :=
    step_update_var_add_int f2 `cached_channel_head_idx (.ident `num_cur_recv_tokens) 0 1 (by decide) rfl
      (eval_ident_int f2 `num_cur_recv_tokens 1 rfl) (by decide) (by decide)
  have hHeadLaw : BarrierLawStep (scaleCtx R) k25RecvConfig [.whileLoop recvC k25Recv] (f2, [.named 0 96])
      (.update (.variable `cached_channel_head_idx) .add (.ident `num_cur_recv_tokens)) (f3, [.named 0 96]) := by
    apply barrierLawStep_of_lawStep (scaleCtx R) k25RecvConfig _ hok rfl rfl
    refine step_var_add_lawStep R (z := 1) hHeadStep ?_ (by decide) ?_
    · intro y hy; have hb : (y == `cached_channel_head_idx) = Bool.false := beq_false_of_ne hy; simp [f3, ival, List.lookup, hb]
    · intro i hi; have h0 : ievalG (ival f2) (.ident `num_cur_recv_tokens) = some 1 := by decide
      rw [h0] at hi; exact (Option.some.inj hi).symm
  have hOffStep : Expr.step f3 (.update (.variable `total_offset) .add (.ident `num_cur_recv_tokens)) = .ok f4 :=
    step_update_var_add_int f3 `total_offset (.ident `num_cur_recv_tokens) 0 1 (by decide) rfl
      (eval_ident_int f3 `num_cur_recv_tokens 1 rfl) (by decide) (by decide)
  have hOffLaw : BarrierLawStep (scaleCtx R) k25RecvConfig [.whileLoop recvC k25Recv] (f3, [.named 0 96])
      (.update (.variable `total_offset) .add (.ident `num_cur_recv_tokens)) (f4, [.named 0 96]) := by
    apply barrierLawStep_of_lawStep (scaleCtx R) k25RecvConfig _ hok rfl rfl
    refine step_var_add_lawStep R (z := 1) hOffStep ?_ (by decide) ?_
    · intro y hy; have hb : (y == `total_offset) = Bool.false := beq_false_of_ne hy; simp [f4, ival, List.lookup, hb]
    · intro i hi; have h0 : ievalG (ival f3) (.ident `num_cur_recv_tokens) = some 1 := by decide
      rw [h0] at hi; exact (Option.some.inj hi).symm
  have hSync2 : BarrierLawStep (scaleCtx R) k25RecvConfig [.whileLoop recvC k25Recv] (f4, [.named 0 96])
      (.invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)])
      (f4, [.named 0 96, .named 0 96]) :=
    sync_threads_2_barrierLawStep (scaleCtx R) k25RecvConfig _ hok rfl f4 [.named 0 96]
      (.ident `responsible_rank) (.ident `num_threads_per_rank) 0 96
      (eval_ident_int f4 `responsible_rank 0 rfl)
      (eval_ident_int f4 `num_threads_per_rank 96 rfl) (by decide)
  have hStBranchFalse : rd.test ((f4, [.named 0 96, .named 0 96]), fun _ => 0)
      (.binary .and
        (.binary .eq (.ident `recv_warp_id_in_rank) (.binary .sub (.ident `num_warps_per_rank) (.integer 1)))
        (.call `T.shuffle_elect [.pos (.integer 32)])) Bool.false := by
    show itestBarrier _ (frameTest f4) _ = some Bool.false
    simp only [itestBarrier, ievalG, valPB, ival, List.not_mem_nil, ↓reduceIte, frameTest, eval_shuffle_elect]
    decide
  have hDecStep : Expr.step f4 (.update (.variable `num_tokens_to_recv) .sub (.ident `num_cur_recv_tokens)) = .ok f5 :=
    step_update_var_sub_int f4 `num_tokens_to_recv (.ident `num_cur_recv_tokens) 1 1 (by decide) rfl
      (eval_ident_int f4 `num_cur_recv_tokens 1 rfl) (by decide) (by decide)
  have hDecLaw : BarrierLawStep (scaleCtx R) k25RecvConfig [.whileLoop recvC k25Recv] (f4, [.named 0 96, .named 0 96])
      (.update (.variable `num_tokens_to_recv) .sub (.ident `num_cur_recv_tokens)) (f5, [.named 0 96, .named 0 96]) := by
    apply barrierLawStep_of_lawStep (scaleCtx R) k25RecvConfig _ hok rfl rfl
    refine step_var_sub_lawStep R (z := 1) hDecStep ?_ (by decide) ?_
    · intro y hy; have hb : (y == `num_tokens_to_recv) = Bool.false := beq_false_of_ne hy; simp [f5, ival, List.lookup, hb]
    · intro i hi; have h0 : ievalG (ival f4) (.ident `num_cur_recv_tokens) = some 1 := by decide
      rw [h0] at hi; exact (Option.some.inj hi).symm
  have hbody : Run rd.toReading ((f0, []), fun _ => 0)
      k25Recv ((f5, [.named 0 96, .named 0 96]), fun _ => 0) .normal := by
    change Run rd.toReading ((f0, []), fun _ => 0)
      [.whileLoop (.binary .eq (.ident `recv_thread_id_in_rank) (.integer 0)) _,
       .invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)],
       .assign (.variable `cached_channel_tail_idx)
         (.index `shared_channel_tail_idx [.atIndex (.ident `responsible_rank)]),
       .assign (.variable `num_cur_recv_tokens)
         (.binary .sub (.ident `cached_channel_tail_idx) (.ident `cached_channel_head_idx)),
       .loop [`chunk_idx] `T.serial
         [.pos (.ident `recv_warp_id_in_rank), .pos (.ident `num_cur_recv_tokens), .pos (.ident `num_warps_per_rank)] _,
       .loop [`chunk_idx] `T.serial
         [.pos (.binary .add (.ident `cached_channel_head_idx) (.ident `recv_thread_id_in_rank)),
          .pos (.ident `cached_channel_tail_idx), .pos (.ident `num_threads_per_rank)] _,
       .loop [`idx] `T.serial
         [.pos (.ident `recv_thread_id_in_rank),
          .pos (.binary .mul (.ident `num_cur_recv_tokens) (.ident `num_topk)),
          .pos (.ident `num_threads_per_rank)] _,
       .update (.variable `cached_channel_head_idx) .add (.ident `num_cur_recv_tokens),
       .update (.variable `total_offset) .add (.ident `num_cur_recv_tokens),
       .invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)],
       .branch (.binary .and
         (.binary .eq (.ident `recv_warp_id_in_rank) (.binary .sub (.ident `num_warps_per_rank) (.integer 1)))
         (.call `T.shuffle_elect [.pos (.integer 32)])) _ [],
       .update (.variable `num_tokens_to_recv) .sub (.ident `num_cur_recv_tokens)]
      ((f5, [.named 0 96, .named 0 96]), fun _ => 0) .normal
    exact Run.whileDone hpollFalse
      (Run.leaf rfl (BarrierExecLeafWith.step (free_nil _) hSync1 (fun _ => trivial))
        (Run.leaf rfl (BarrierExecLeafWith.step (free_nil _) hReadTail (fun _ => trivial))
          (Run.leaf rfl (BarrierExecLeafWith.step (free_nil _) hNumCur (fun _ => trivial))
            (Run.leaf rfl (BarrierExecLeafWith.step (free_nil _) (zero_serial_loop_barrierLawStep R k25RecvConfig _ hok (hLoop1 _)) (fun _ => trivial))
              (Run.leaf rfl (BarrierExecLeafWith.step (free_nil _) (zero_serial_loop_barrierLawStep R k25RecvConfig _ hok (hLoop2 _)) (fun _ => trivial))
                (Run.leaf rfl (BarrierExecLeafWith.step (free_nil _) (zero_serial_loop_barrierLawStep R k25RecvConfig _ hok (hLoop3 _)) (fun _ => trivial))
                  (Run.leaf rfl (BarrierExecLeafWith.step (free_nil _) hHeadLaw (fun _ => trivial))
                    (Run.leaf rfl (BarrierExecLeafWith.step (free_nil _) hOffLaw (fun _ => trivial))
                      (Run.leaf rfl (BarrierExecLeafWith.step (free_nil _) hSync2 (fun _ => trivial))
                        (Run.branch Bool.false hStBranchFalse (Run.nil _)
                          (Run.leaf rfl (BarrierExecLeafWith.step (free_nil _) hDecLaw (fun _ => trivial)) (Run.nil _))))))))))))
  exact Run.whileRound hrecv1 hbody (by decide) (Run.whileDone hrecv2 (Run.nil _))

/-- **K25 receiver `DD:451` (`k25Recv`) enters `execBarrierReading` with `≥ 1` round** (`DD:461` and
`DD:509` named group barriers `[.named 0 96, .named 0 96]`, `num_tokens_to_recv : 1 → 0`). Narrow
path (F1-g): `recv_thread_id_in_rank = 32` skips the thread-0 poll at `DD:452`. -/
theorem k25Recv_ge_one_round (R : VeriTile.Triton.RoundingModel) :
    let rd := execBarrierReading (scaleCtx R) k25RecvConfig [.whileLoop recvC k25Recv] []
    ∃ s1, Run rd.toReading ((k25RecvStartFrame, []), fun _ => 0) [.whileLoop recvC k25Recv] s1 .normal ∧
      s1.1.2 = [.named 0 96, .named 0 96] ∧ rd.val s1 `num_tokens_to_recv = 0 := by
  obtain ⟨s1, hrun, htr, _, hrem⟩ := k25Recv_ge_one_round_from R k25RecvMem
  exact ⟨s1, hrun, htr, hrem⟩

/-- **Option (a) peer-write visibility across `DD:461`:** starting from `shared_channel_tail_idx[0] = 0`
(before thread 0's broadcast write is visible), `BarrierExecStep.sync2` at `DD:461` transitions
memory to `k25RecvMem` (`shared_channel_tail_idx[0] = 1`), so `DD:463` reads
`cached_channel_tail_idx = 1` and the receiver completes the round. This cannot hold when
`BarrierExecStep.sync2` preserves `f.memory` unchanged. -/
theorem k25Recv_optionA_observes_peer_tail_write (R : VeriTile.Triton.RoundingModel) :
    let rd := execBarrierReading (scaleCtx R) k25RecvConfig [.whileLoop recvC k25Recv] []
    let fBefore : Expr.Frame := { k25RecvStartFrame with memory := k25RecvMemBefore }
    (fBefore.memory.cell sharedTailReg.base).readAs .int = some 0 ∧
    ∃ s1, Run rd.toReading ((fBefore, []), fun _ => 0) [.whileLoop recvC k25Recv] s1 .normal ∧
      s1.1.2 = [.named 0 96, .named 0 96] ∧
      rd.val s1 `cached_channel_tail_idx = 1 ∧
      rd.val s1 `num_tokens_to_recv = 0 := by
  refine ⟨by simp [k25RecvMemBefore, DistState.putCell, Function.update],
    k25Recv_ge_one_round_from R k25RecvMemBefore⟩

/-! ### R4 committed `N ≥ 1` instances of `execBarrier_k25/_k26/_k28_to_rewritten` at `k25Fresh`/`k26Fresh`/`k28Fresh` -/

/-- **K25 `execBarrier_k25_to_rewritten` instantiated at `N ≥ 1` rounds with `K = k25Fresh`**
(review R4): lifts `k25Outer_ge_one_round` via `run_lift_fresh_K`, discharges `SendChunk`, and
produces a matching `k25Rewritten` run with `[.named 0 96]`. -/
theorem k25_to_rewritten_ge_one_witness (R : VeriTile.Triton.RoundingModel) :
    let rd := execBarrierReading (scaleCtx R) k25SenderConfig [.whileLoop outerC k25Outer] k25Fresh
    ∃ s1 u', Run rd.toReading ((k25StartFrame, []), fun _ => 0) [.whileLoop outerC k25Outer] s1 .normal ∧
      Run rd.toReading ((k25StartFrame, []), fun _ => 0) k25Rewritten u' .normal ∧
      s1.1 = u'.1 ∧ u'.1.2 = [.named 0 96] ∧ rd.val s1 `token_idx = 1 := by
  intro rd
  obtain ⟨s1, hrun0, htr, htok⟩ := k25Outer_ge_one_round R
  have hFree : Free k25Fresh [.whileLoop outerC k25Outer] := by decide +kernel
  have hrun := run_lift_fresh_K (scaleCtx R) k25SenderConfig [.whileLoop outerC k25Outer] k25Fresh hFree hrun0
  have hM : SendChunk rd.toReading ((k25StartFrame, []), fun _ => 0) := by
    show (1 : Int) ≤ valPB k25Fresh ((k25StartFrame, []), fun _ => 0) `num_max_send_tokens
    decide
  obtain ⟨u', hrew, heq⟩ := execBarrier_k25_to_rewritten (scaleCtx R) hM hrun
  have htok' : rd.val s1 `token_idx = 1 := by
    show valPB k25Fresh s1 `token_idx = 1
    have hnot : (`token_idx : Name) ∉ k25Fresh := by decide
    simpa [valPB, hnot] using htok
  exact ⟨s1, u', hrun, hrew, heq, by rw [← heq]; exact htr, htok'⟩

/-- **K26 `execBarrier_k26_to_rewritten` instantiated at `N ≥ 1` rounds with `K = k26Fresh`**
(review R4). -/
theorem k26_to_rewritten_ge_one_witness (R : VeriTile.Triton.RoundingModel) :
    let rd := execBarrierReading (scaleCtx R) k25SenderConfig [.whileLoop outerC k26Outer] k26Fresh
    ∃ s1 u', Run rd.toReading ((k25StartFrame, []), fun _ => 0) [.whileLoop outerC k26Outer] s1 .normal ∧
      Run rd.toReading ((k25StartFrame, []), fun _ => 0) k26Rewritten u' .normal ∧
      s1.1 = u'.1 ∧ u'.1.2 = [.named 0 96] ∧ rd.val s1 `token_idx = 1 := by
  intro rd
  obtain ⟨s1, hrun0, htr, htok⟩ := k26Outer_ge_one_round R
  have hFree : Free k26Fresh [.whileLoop outerC k26Outer] := by decide +kernel
  have hrun := run_lift_fresh_K (scaleCtx R) k25SenderConfig [.whileLoop outerC k26Outer] k26Fresh hFree hrun0
  have hM : SendChunk rd.toReading ((k25StartFrame, []), fun _ => 0) := by
    show (1 : Int) ≤ valPB k26Fresh ((k25StartFrame, []), fun _ => 0) `num_max_send_tokens
    decide
  obtain ⟨u', hrew, heq⟩ := execBarrier_k26_to_rewritten (scaleCtx R) hM hrun
  have htok' : rd.val s1 `token_idx = 1 := by
    show valPB k26Fresh s1 `token_idx = 1
    have hnot : (`token_idx : Name) ∉ k26Fresh := by decide
    simpa [valPB, hnot] using htok
  exact ⟨s1, u', hrun, hrew, heq, by rw [← heq]; exact htr, htok'⟩

/-- **K28 `execBarrier_k28_to_rewritten` instantiated at `N ≥ 1` rounds with `K = k28Fresh`**
(review R4). -/
theorem k28_to_rewritten_ge_one_witness (R : VeriTile.Triton.RoundingModel) :
    let rd := execBarrierReading (scaleCtx R) k28SenderConfig [.whileLoop outerC k28Loop] k28Fresh
    ∃ s1 u', Run rd.toReading ((k28StartFrame, []), fun _ => 0) [.whileLoop outerC k28Loop] s1 .normal ∧
      Run rd.toReading ((k28StartFrame, []), fun _ => 0) k28Rewritten u' .normal ∧
      s1.1 = u'.1 ∧ u'.1.2 = [.named 0 96] ∧ rd.val s1 `token_idx = 1 := by
  intro rd
  obtain ⟨s1, hrun0, htr, htok⟩ := k28Loop_ge_one_round R
  have hFree : Free k28Fresh [.whileLoop outerC k28Loop] := by decide +kernel
  have hrun := run_lift_fresh_K (scaleCtx R) k28SenderConfig [.whileLoop outerC k28Loop] k28Fresh hFree hrun0
  have hM : SendChunk rd.toReading ((k28StartFrame, []), fun _ => 0) := by
    show (1 : Int) ≤ valPB k28Fresh ((k28StartFrame, []), fun _ => 0) `num_max_send_tokens
    decide
  obtain ⟨u', hrew, heq⟩ := execBarrier_k28_to_rewritten (scaleCtx R) hM hrun
  have htok' : rd.val s1 `token_idx = 1 := by
    show valPB k28Fresh s1 `token_idx = 1
    have hnot : (`token_idx : Name) ∉ k28Fresh := by decide
    simpa [valPB, hnot] using htok
  exact ⟨s1, u', hrun, hrew, heq, by rw [← heq]; exact htr, htok'⟩

/-! ## 3. Negative controls: divergent & malformed barriers refused RED on `execBarrierReading` itself -/

private def divTxBody : List Statement :=
  [.branch (.binary .eq (.ident `tx) (.integer 0)) [.invoke `T.sync_threads []] []]

private def divBreakBody : List Statement :=
  [.branch (.binary .eq (.ident `tx) (.integer 0)) [.breakLoop] [],
   .invoke `T.sync_threads []]

private def divContBody : List Statement :=
  [.branch (.binary .eq (.ident `tx) (.integer 0)) [.continueLoop] [],
   .invoke `T.sync_threads []]

private def badNamedTxLaneBody : List Statement :=
  [.invoke `T.sync_threads [.pos (.ident `tx), .pos (.ident `lane_id)]]

private def badNamedCntBody : List Statement :=
  [.invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `lane_id)]]

private def badNamedIdBody : List Statement :=
  [.invoke `T.sync_threads [.pos (.ident `tx), .pos (.ident `num_threads_per_rank)]]

private def divLaneNamedBody : List Statement :=
  [.branch (.binary .eq (.ident `lane_id) (.integer 0))
    [.invoke `T.sync_threads [.pos (.integer 0), .pos (.integer 96)]] []]

private def divElectBody : List Statement :=
  [.branch (.call `T.shuffle_elect [.pos (.integer 32)])
    [.invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)]] []]

private def divMemBody : List Statement :=
  [.branch (.index `is_token_in_rank [.atIndex (.ident `token_idx), .atIndex (.ident `responsible_rank)])
    [.invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)]] []]

private def divWhileBody : List Statement :=
  [.whileLoop (.binary .eq (.ident `recv_thread_id_in_rank) (.integer 0))
    [.invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)]]]

private def badArityBody : List Statement :=
  [.invoke `T.sync_threads [.pos (.integer 0)]]

-- R1(a): thread-dependent `break` AFTER a barrier inside `while` and `for` loops.
private def txBreakStmt : Statement :=
  .branch (.binary .eq (.ident `tx) (.integer 0)) [.breakLoop] []

private def divWhileSyncThenBreakBody : List Statement :=
  [.whileLoop (.boolean Bool.true) [.invoke `T.sync_threads [], txBreakStmt]]

private def divForSyncThenBreakBody : List Statement :=
  [.loop [`i] `T.serial [.pos (.integer 0), .pos (.integer 4)]
    [.invoke `T.sync_threads [], txBreakStmt]]

private def k25OuterTrailingBreakBody : List Statement :=
  [.whileLoop outerC (k25Outer ++ [txBreakStmt])]

private def k26OuterTrailingBreakBody : List Statement :=
  [.whileLoop outerC (k26Outer ++ [txBreakStmt])]

private def k28LoopTrailingBreakBody : List Statement :=
  [.whileLoop outerC (k28Loop ++ [txBreakStmt])]

private def k25RecvTrailingBreakBody : List Statement :=
  [.whileLoop recvC (k25Recv ++ [txBreakStmt])]

-- R1(b): nested divergent `break` inside a uniform `if True:` branch before a barrier.
private def nestedUniformBreakStmt : Statement :=
  .branch (.boolean Bool.true) [txBreakStmt] []

private def divNestedBreakBody : List Statement :=
  [nestedUniformBreakStmt, .invoke `T.sync_threads []]

private def k25OuterNestedBreakBody : List Statement :=
  [.whileLoop outerC (nestedUniformBreakStmt :: k25Outer)]

-- R1(c): CTA-wide 0-arg `T.sync_threads()` under a group-uniform `BarrierGroupConfig`.
private def ctaSyncUnderGroupCondStmt : Statement :=
  .branch (.binary .eq (.ident `responsible_rank) (.integer 0))
    [.invoke `T.sync_threads []] []

private def divCtaInGroupSpecBody : List Statement :=
  [ctaSyncUnderGroupCondStmt]

private def k25OuterCtaInGroupSpecBody : List Statement :=
  [.whileLoop outerC (ctaSyncUnderGroupCondStmt :: k25Outer)]

-- R1(d): thread-dependent `return` (bare, in `while True`, and appended to `k25Outer`).
private def txReturnStmt : Statement :=
  .branch (.binary .eq (.ident `tx) (.integer 0)) [.ret (.integer 0)] []

private def divReturnBareBody : List Statement :=
  [txReturnStmt, .invoke `T.sync_threads []]

private def divWhileSyncThenReturnBody : List Statement :=
  [.whileLoop (.boolean Bool.true) [.invoke `T.sync_threads [], txReturnStmt]]

private def k25OuterTrailingReturnBody : List Statement :=
  [.whileLoop outerC (k25Outer ++ [txReturnStmt])]

-- R1(e): `break` inside a `.role` body reaching the enclosing loop's divergence check.
private def roleBreakStmt : Statement :=
  .role (.integer 1) [.breakLoop]

private def divWhileSyncThenRoleBreakBody : List Statement :=
  [.whileLoop (.boolean Bool.true) [.invoke `T.sync_threads [], roleBreakStmt]]

private def k25OuterRoleBreakBody : List Statement :=
  [.whileLoop outerC (k25Outer ++ [roleBreakStmt])]

-- R6(b): named barrier with a constant id under a group spec (`groupId = some gid`).
private def constIdInGroupSpecBody : List Statement :=
  [.invoke `T.sync_threads [.pos (.integer 1), .pos (.integer 96)]]

private def constIdUnderGroupCondBody : List Statement :=
  [.branch (.binary .eq (.ident `responsible_rank) (.integer 0))
    [.invoke `T.sync_threads [.pos (.integer 1), .pos (.ident `num_threads_per_rank)]] []]

-- R6(c): reassigning the group-id name (`responsible_rank`) in the body before a named barrier
-- (direct assignment or appended to `k25Outer` so the next round sees the rewritten `gid`).
private def reassignedGidDirectBody : List Statement :=
  [.assign (.variable `responsible_rank) (.ident `tx),
   .invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)]]

private def reassignedGidConstBody : List Statement :=
  [.assign (.variable `responsible_rank) (.integer 1),
   .invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)]]

private def k25OuterReassignedGidBody : List Statement :=
  [.whileLoop outerC (k25Outer ++ [.assign (.variable `responsible_rank) (.ident `tx)])]

-- R6(c) loop-binder and uniform-RHS update/unpack guards (blocking loop binder + Mutations H & I)
private def reassignedGidLoopBinderBody : List Statement :=
  [.loop [`responsible_rank] `T.serial [.pos (.integer 4)]
    [.invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)]]]

private def reassignedGidUpdateUniformBody : List Statement :=
  [.update (.variable `responsible_rank) .add (.integer 1),
   .invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)]]

private def reassignedGidUnpackUniformBody : List Statement :=
  [.assign (.unpack [`responsible_rank, `token_idx]) (.tuple [.ident `token_idx, .ident `token_idx]),
   .invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)]]

-- Same-round Mutation E guards: `continue` inside `.role` before a barrier (sets no `divBreak`,
-- relies on `checkS .role` propagating `exitR` into `uni`).
private def divForRoleContinueSyncBody : List Statement :=
  [.loop [`i] `T.serial [.pos (.integer 4)] [.role (.integer 1) [.continueLoop], .invoke `T.sync_threads []]]

private def divWhileRoleContinueSyncBody : List Statement :=
  [.whileLoop (.boolean Bool.true) [.role (.integer 1) [.continueLoop], .invoke `T.sync_threads []]]

#guard checkLoopBarriers defaultGroupConfig divTxBody == .error divergentBarrierRefusal
#guard checkLoopBarriers defaultGroupConfig divBreakBody == .error divergentBarrierRefusal
#guard checkLoopBarriers defaultGroupConfig divContBody == .error divergentBarrierRefusal
#guard checkLoopBarriers defaultGroupConfig badNamedTxLaneBody == .error nonUniformCountRefusal
#guard checkLoopBarriers k25SenderConfig badNamedTxLaneBody == .error nonUniformCountRefusal
#guard checkLoopBarriers k25SenderConfig badNamedCntBody == .error nonUniformCountRefusal
#guard checkLoopBarriers k25SenderConfig badNamedIdBody == .error invalidBarrierIdRefusal
#guard checkLoopBarriers defaultGroupConfig divLaneNamedBody == .error divergentBarrierRefusal
#guard checkLoopBarriers defaultGroupConfig divElectBody == .error divergentBarrierRefusal
#guard checkLoopBarriers defaultGroupConfig divMemBody == .error divergentBarrierRefusal
#guard checkLoopBarriers k25RecvConfig divWhileBody == .error divergentBarrierRefusal
#guard checkLoopBarriers defaultGroupConfig badArityBody == .error badBarrierArityRefusal
-- R1(a) guards
#guard checkLoopBarriers defaultGroupConfig divWhileSyncThenBreakBody == .error divergentBarrierRefusal
#guard checkLoopBarriers defaultGroupConfig divForSyncThenBreakBody == .error divergentBarrierRefusal
#guard checkLoopBarriers k25SenderConfig k25OuterTrailingBreakBody == .error divergentBarrierRefusal
#guard checkLoopBarriers k25SenderConfig k26OuterTrailingBreakBody == .error divergentBarrierRefusal
#guard checkLoopBarriers k28SenderConfig k28LoopTrailingBreakBody == .error divergentBarrierRefusal
#guard checkLoopBarriers k25RecvConfig k25RecvTrailingBreakBody == .error divergentBarrierRefusal
-- R1(b) guards
#guard checkLoopBarriers defaultGroupConfig divNestedBreakBody == .error divergentBarrierRefusal
#guard checkLoopBarriers k25SenderConfig k25OuterNestedBreakBody == .error divergentBarrierRefusal
-- R1(c) guards
#guard checkLoopBarriers k25SenderConfig divCtaInGroupSpecBody == .error ctaBarrierInGroupSpecRefusal
#guard checkLoopBarriers k25SenderConfig k25OuterCtaInGroupSpecBody == .error ctaBarrierInGroupSpecRefusal
-- R1(d) guards (3 probes: bare, `while True`, appended to `k25Outer`)
#guard checkLoopBarriers defaultGroupConfig divReturnBareBody == .error returnInCheckedBodyRefusal
#guard checkLoopBarriers defaultGroupConfig divWhileSyncThenReturnBody == .error divergentBarrierRefusal
#guard checkLoopBarriers k25SenderConfig k25OuterTrailingReturnBody == .error divergentBarrierRefusal
-- R1(e) guards (`break` inside `.role` reaches enclosing loop divergence check)
#guard checkLoopBarriers defaultGroupConfig divWhileSyncThenRoleBreakBody == .error divergentBarrierRefusal
#guard checkLoopBarriers k25SenderConfig k25OuterRoleBreakBody == .error divergentBarrierRefusal
-- R6(b) guards (constant barrier id refused under group spec)
#guard checkLoopBarriers k25SenderConfig constIdInGroupSpecBody == .error invalidBarrierIdRefusal
#guard checkLoopBarriers k25SenderConfig constIdUnderGroupCondBody == .error invalidBarrierIdRefusal
-- R6(c) guards (reassigned group-id name refused across assignments, loop binders, uniform updates/unpacks, and while rounds)
#guard checkLoopBarriers k25SenderConfig reassignedGidDirectBody == .error invalidBarrierIdRefusal
#guard checkLoopBarriers k25SenderConfig reassignedGidConstBody == .error invalidBarrierIdRefusal
#guard checkLoopBarriers k25SenderConfig k25OuterReassignedGidBody == .error invalidBarrierIdRefusal
#guard checkLoopBarriers k25SenderConfig reassignedGidLoopBinderBody == .error invalidBarrierIdRefusal
#guard checkLoopBarriers k25SenderConfig reassignedGidUpdateUniformBody == .error invalidBarrierIdRefusal
#guard checkLoopBarriers k25SenderConfig reassignedGidUnpackUniformBody == .error invalidBarrierIdRefusal
-- `checkS .role` exit-propagation guards (Mutation E: `continue` inside `.role` before barrier)
#guard checkLoopBarriers defaultGroupConfig divForRoleContinueSyncBody == .error divergentBarrierRefusal
#guard checkLoopBarriers defaultGroupConfig divWhileRoleContinueSyncBody == .error divergentBarrierRefusal

-- Reading-level semantic refusals: NO `Run` on `execBarrierReading` itself can step a barrier for
-- any divergent or malformed body (closes review F1-a, F1-b, R1a, R1b, R1c directly on the reading!).
theorem divTxBody_no_reading_run (ctx : Exec.Context) (K : List Name) (s s' : BarrierState) (ex : Exit) :
    ¬ Run (execBarrierReading ctx defaultGroupConfig divTxBody K).toReading s [.invoke `T.sync_threads []] s' ex :=
  divergent_body_no_sync_run ctx defaultGroupConfig divTxBody K divergentBarrierRefusal
    (checkLoopBarriers_branch_nonuniform_sync_refused defaultGroupConfig _ [] [] rfl) s s' [] ex

theorem divBreakBody_no_reading_run (ctx : Exec.Context) (K : List Name) (s s' : BarrierState) (ex : Exit) :
    ¬ Run (execBarrierReading ctx defaultGroupConfig divBreakBody K).toReading s [.invoke `T.sync_threads []] s' ex :=
  divergent_body_no_sync_run ctx defaultGroupConfig divBreakBody K divergentBarrierRefusal
    (checkLoopBarriers_break_before_sync_refused defaultGroupConfig _ [] [] rfl) s s' [] ex

theorem divContBody_no_reading_run (ctx : Exec.Context) (K : List Name) (s s' : BarrierState) (ex : Exit) :
    ¬ Run (execBarrierReading ctx defaultGroupConfig divContBody K).toReading s [.invoke `T.sync_threads []] s' ex :=
  divergent_body_no_sync_run ctx defaultGroupConfig divContBody K divergentBarrierRefusal
    (checkLoopBarriers_continue_before_sync_refused defaultGroupConfig _ [] [] rfl) s s' [] ex

theorem badNamedTxLane_no_reading_run (ctx : Exec.Context) (K : List Name) (s s' : BarrierState) (ex : Exit) :
    ¬ Run (execBarrierReading ctx k25SenderConfig badNamedTxLaneBody K).toReading
      s [.invoke `T.sync_threads [.pos (.ident `tx), .pos (.ident `lane_id)]] s' ex :=
  divergent_body_no_sync_run ctx k25SenderConfig badNamedTxLaneBody K nonUniformCountRefusal
    (checkLoopBarriers_nonuniform_count_refused k25SenderConfig _ _ [] rfl) s s' _ ex

theorem badNamedId_no_reading_run (ctx : Exec.Context) (K : List Name) (s s' : BarrierState) (ex : Exit) :
    ¬ Run (execBarrierReading ctx k25SenderConfig badNamedIdBody K).toReading
      s [.invoke `T.sync_threads [.pos (.ident `tx), .pos (.ident `num_threads_per_rank)]] s' ex :=
  divergent_body_no_sync_run ctx k25SenderConfig badNamedIdBody K invalidBarrierIdRefusal
    (checkLoopBarriers_invalid_id_refused k25SenderConfig `tx (.ident `num_threads_per_rank) []
      rfl rfl (by decide)) s s' _ ex

-- R1(a) reading-level refusals
theorem divWhileSyncThenBreak_no_reading_run (ctx : Exec.Context) (K : List Name) (s s' : BarrierState) (ex : Exit) :
    ¬ Run (execBarrierReading ctx defaultGroupConfig divWhileSyncThenBreakBody K).toReading
      s [.invoke `T.sync_threads []] s' ex :=
  divergent_body_no_sync_run ctx defaultGroupConfig divWhileSyncThenBreakBody K divergentBarrierRefusal
    (by decide +kernel) s s' [] ex

theorem divForSyncThenBreak_no_reading_run (ctx : Exec.Context) (K : List Name) (s s' : BarrierState) (ex : Exit) :
    ¬ Run (execBarrierReading ctx defaultGroupConfig divForSyncThenBreakBody K).toReading
      s [.invoke `T.sync_threads []] s' ex :=
  divergent_body_no_sync_run ctx defaultGroupConfig divForSyncThenBreakBody K divergentBarrierRefusal
    (by decide +kernel) s s' [] ex

theorem k25OuterTrailingBreak_no_reading_run (ctx : Exec.Context) (K : List Name) (s s' : BarrierState) (ex : Exit) :
    ¬ Run (execBarrierReading ctx k25SenderConfig k25OuterTrailingBreakBody K).toReading
      s [.invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)]] s' ex :=
  divergent_body_no_sync_run ctx k25SenderConfig k25OuterTrailingBreakBody K divergentBarrierRefusal
    (by decide +kernel) s s' _ ex

-- R1(b) reading-level refusals
theorem divNestedBreak_no_reading_run (ctx : Exec.Context) (K : List Name) (s s' : BarrierState) (ex : Exit) :
    ¬ Run (execBarrierReading ctx defaultGroupConfig divNestedBreakBody K).toReading
      s [.invoke `T.sync_threads []] s' ex :=
  divergent_body_no_sync_run ctx defaultGroupConfig divNestedBreakBody K divergentBarrierRefusal
    (by decide +kernel) s s' [] ex

theorem k25OuterNestedBreak_no_reading_run (ctx : Exec.Context) (K : List Name) (s s' : BarrierState) (ex : Exit) :
    ¬ Run (execBarrierReading ctx k25SenderConfig k25OuterNestedBreakBody K).toReading
      s [.invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)]] s' ex :=
  divergent_body_no_sync_run ctx k25SenderConfig k25OuterNestedBreakBody K divergentBarrierRefusal
    (by decide +kernel) s s' _ ex

-- R1(c) reading-level refusals
theorem divCtaInGroupSpec_no_reading_run (ctx : Exec.Context) (K : List Name) (s s' : BarrierState) (ex : Exit) :
    ¬ Run (execBarrierReading ctx k25SenderConfig divCtaInGroupSpecBody K).toReading
      s [.invoke `T.sync_threads []] s' ex :=
  divergent_body_no_sync_run ctx k25SenderConfig divCtaInGroupSpecBody K ctaBarrierInGroupSpecRefusal
    (by decide +kernel) s s' [] ex

theorem k25OuterCtaInGroupSpec_no_reading_run (ctx : Exec.Context) (K : List Name) (s s' : BarrierState) (ex : Exit) :
    ¬ Run (execBarrierReading ctx k25SenderConfig k25OuterCtaInGroupSpecBody K).toReading
      s [.invoke `T.sync_threads []] s' ex :=
  divergent_body_no_sync_run ctx k25SenderConfig k25OuterCtaInGroupSpecBody K ctaBarrierInGroupSpecRefusal
    (by decide +kernel) s s' [] ex

-- R1(d) reading-level refusals
theorem divReturnBare_no_reading_run (ctx : Exec.Context) (K : List Name) (s s' : BarrierState) (ex : Exit) :
    ¬ Run (execBarrierReading ctx defaultGroupConfig divReturnBareBody K).toReading
      s [.invoke `T.sync_threads []] s' ex :=
  divergent_body_no_sync_run ctx defaultGroupConfig divReturnBareBody K returnInCheckedBodyRefusal
    (checkLoopBarriers_branch_return_refused defaultGroupConfig _ _ _) s s' [] ex

theorem k25OuterTrailingReturn_no_reading_run (ctx : Exec.Context) (K : List Name) (s s' : BarrierState) (ex : Exit) :
    ¬ Run (execBarrierReading ctx k25SenderConfig k25OuterTrailingReturnBody K).toReading
      s [.invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)]] s' ex :=
  divergent_body_no_sync_run ctx k25SenderConfig k25OuterTrailingReturnBody K divergentBarrierRefusal
    (by decide +kernel) s s' _ ex

-- R1(e) reading-level refusals
theorem divWhileSyncThenRoleBreak_no_reading_run (ctx : Exec.Context) (K : List Name) (s s' : BarrierState) (ex : Exit) :
    ¬ Run (execBarrierReading ctx defaultGroupConfig divWhileSyncThenRoleBreakBody K).toReading
      s [.invoke `T.sync_threads []] s' ex :=
  divergent_body_no_sync_run ctx defaultGroupConfig divWhileSyncThenRoleBreakBody K divergentBarrierRefusal
    (by decide +kernel) s s' [] ex

theorem k25OuterRoleBreak_no_reading_run (ctx : Exec.Context) (K : List Name) (s s' : BarrierState) (ex : Exit) :
    ¬ Run (execBarrierReading ctx k25SenderConfig k25OuterRoleBreakBody K).toReading
      s [.invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)]] s' ex :=
  divergent_body_no_sync_run ctx k25SenderConfig k25OuterRoleBreakBody K divergentBarrierRefusal
    (by decide +kernel) s s' _ ex

-- R6(b) reading-level refusal
theorem constIdInGroupSpec_no_reading_run (ctx : Exec.Context) (K : List Name) (s s' : BarrierState) (ex : Exit) :
    ¬ Run (execBarrierReading ctx k25SenderConfig constIdInGroupSpecBody K).toReading
      s [.invoke `T.sync_threads [.pos (.integer 1), .pos (.integer 96)]] s' ex :=
  divergent_body_no_sync_run ctx k25SenderConfig constIdInGroupSpecBody K invalidBarrierIdRefusal
    (checkLoopBarriers_const_id_in_group_spec_refused k25SenderConfig `responsible_rank 1 (.integer 96) [] rfl rfl)
    s s' _ ex

-- R6(c) reading-level refusals
theorem reassignedGidDirect_no_reading_run (ctx : Exec.Context) (K : List Name) (s s' : BarrierState) (ex : Exit) :
    ¬ Run (execBarrierReading ctx k25SenderConfig reassignedGidDirectBody K).toReading
      s [.invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)]] s' ex :=
  divergent_body_no_sync_run ctx k25SenderConfig reassignedGidDirectBody K invalidBarrierIdRefusal
    (by decide +kernel) s s' _ ex

theorem k25OuterReassignedGid_no_reading_run (ctx : Exec.Context) (K : List Name) (s s' : BarrierState) (ex : Exit) :
    ¬ Run (execBarrierReading ctx k25SenderConfig k25OuterReassignedGidBody K).toReading
      s [.invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)]] s' ex :=
  divergent_body_no_sync_run ctx k25SenderConfig k25OuterReassignedGidBody K invalidBarrierIdRefusal
    (by decide +kernel) s s' _ ex

theorem reassignedGidLoopBinder_no_reading_run (ctx : Exec.Context) (K : List Name) (s s' : BarrierState) (ex : Exit) :
    ¬ Run (execBarrierReading ctx k25SenderConfig reassignedGidLoopBinderBody K).toReading
      s [.invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)]] s' ex :=
  divergent_body_no_sync_run ctx k25SenderConfig reassignedGidLoopBinderBody K invalidBarrierIdRefusal
    (by decide +kernel) s s' _ ex

-- `checkS .role` `continue` reading-level refusal (Mutation E)
theorem divWhileRoleContinueSync_no_reading_run (ctx : Exec.Context) (K : List Name) (s s' : BarrierState) (ex : Exit) :
    ¬ Run (execBarrierReading ctx defaultGroupConfig divWhileRoleContinueSyncBody K).toReading
      s [.invoke `T.sync_threads []] s' ex :=
  divergent_body_no_sync_run ctx defaultGroupConfig divWhileRoleContinueSyncBody K divergentBarrierRefusal
    (by decide +kernel) s s' [] ex

/-! ## 3b. Parser test for nested `T.Kernel` binder `responsible_rank` (#3034 review non-blocking note)

`VeriTile/TileLang/DSL/Syntax.lean` parses `with T.Kernel(...) as ...:` as any `tlStmt`, so the
`tilescale { ... }` parser DOES admit a nested `.kernel` with binder `responsible_rank` inside a
`while` loop, and `Program.threadBody` (`Scale.Scoped.scopedBody`) passes that `.kernel` through
unchanged (even though `Program.accepted` rejects it). Without an explicit `.kernel` arm in
`LoopBarrier.checkS`, the catch-all arm would leave `responsible_rank` in `u` and skip the nested
kernel's body, returning `.ok ()`. With the explicit `.kernel` arm, `checkLoopBarriers` refuses
both parsed programs with `nestedKernelInCheckedBodyRefusal`. -/

private def nestedKernelResponsibleRankProgram : Program := tilescale {
  @tilelang.jit def nested_kernel_gid(
    A: T.Tensor((2,), "int32")
  ): {
    Out = T.empty([2], T.int32);
    with T.Kernel(1, threads=128) as bx: {
      while A[0] > 0: {
        with T.Kernel(1, threads=128) as responsible_rank: {
          A[0] = 0
        };
        T.sync_threads(responsible_rank, num_threads_per_rank)
      }
    };
    return Out
  }
}

private def nestedKernelInnerSyncProgram : Program := tilescale {
  @tilelang.jit def nested_kernel_inner_sync(
    A: T.Tensor((2,), "int32")
  ): {
    Out = T.empty([2], T.int32);
    with T.Kernel(1, threads=128) as bx: {
      while A[0] > 0: {
        with T.Kernel(1, threads=128) as responsible_rank: {
          T.sync_threads(responsible_rank, num_threads_per_rank)
        }
      }
    };
    return Out
  }
}

private def extractedThreadBody (p : Program) : List Statement :=
  match p.threadBody with
  | .ok tb => tb.code
  | .error _ => []

private def hasNestedKernelWithBinder (binder : Name) : List Statement → Bool
  | [] => Bool.false
  | .kernel _ bs _ :: rest => bs.contains binder || hasNestedKernelWithBinder binder rest
  | .whileLoop _ b :: rest => hasNestedKernelWithBinder binder b || hasNestedKernelWithBinder binder rest
  | .loop _ _ _ b :: rest => hasNestedKernelWithBinder binder b || hasNestedKernelWithBinder binder rest
  | .branch _ y n :: rest =>
      hasNestedKernelWithBinder binder y || hasNestedKernelWithBinder binder n || hasNestedKernelWithBinder binder rest
  | _ :: rest => hasNestedKernelWithBinder binder rest

-- Empirical parser + `threadBody` answer: YES, the parser produces a nested `.kernel` with binder
-- `responsible_rank` and `Program.threadBody` preserves it (while `Program.accepted` rejects it).
#guard nestedKernelResponsibleRankProgram.accepted == Bool.false
#guard hasNestedKernelWithBinder `responsible_rank (extractedThreadBody nestedKernelResponsibleRankProgram) == Bool.true
#guard hasNestedKernelWithBinder `responsible_rank (extractedThreadBody nestedKernelInnerSyncProgram) == Bool.true

-- Explicit `.kernel` refusal in `LoopBarrier.checkS` closes both parsed programs:
#guard checkLoopBarriers k25SenderConfig (extractedThreadBody nestedKernelResponsibleRankProgram) ==
  .error nestedKernelInCheckedBodyRefusal
#guard checkLoopBarriers k25SenderConfig (extractedThreadBody nestedKernelInnerSyncProgram) ==
  .error nestedKernelInCheckedBodyRefusal

theorem nestedKernelResponsibleRank_no_reading_run (ctx : Exec.Context) (K : List Name)
    (s s' : BarrierState) (ex : Exit) :
    ¬ Run (execBarrierReading ctx k25SenderConfig (extractedThreadBody nestedKernelResponsibleRankProgram) K).toReading
      s [.invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)]] s' ex :=
  divergent_body_no_sync_run ctx k25SenderConfig (extractedThreadBody nestedKernelResponsibleRankProgram) K
    nestedKernelInCheckedBodyRefusal (by decide +kernel) s s' _ ex

/-! ## 3c. `T.thread_return()` divergence refusal & uniform positive control (#2596)

`T.thread_return()` under thread-dependent control before or around a barrier causes surviving
threads to reach the barrier without the returned threads, so `checkLoopBarriers` / `checkL`
must refuse it with `divergentBarrierRefusal` (and `execBarrierReading` must admit no sync run).
Under a uniform condition (`if bx == 0: T.thread_return()`), all threads return together or all
proceed together, so a following CTA barrier stays admitted as the positive control. -/

private def txThreadReturnStmt : Statement :=
  .branch (.binary .eq (.ident `tx) (.integer 0)) [.invoke `T.thread_return []] []

-- Negative test 1 (core candidate): divergent `T.thread_return()` before CTA `T.sync_threads()`.
private def divThreadReturnBeforeSyncBody : List Statement :=
  [.assign (.variable `tx) (.call `T.get_thread_binding []),
   txThreadReturnStmt,
   .invoke `T.sync_threads []]

-- Negative test 2 (R1b): divergent `T.thread_return()` nested under a uniform `if True:` branch.
private def divNestedThreadReturnBeforeSyncBody : List Statement :=
  [.assign (.variable `tx) (.call `T.get_thread_binding []),
   .branch (.boolean Bool.true) [txThreadReturnStmt] [],
   .invoke `T.sync_threads []]

-- Negative test 3 (R1a): divergent `T.thread_return()` inside a loop after a barrier,
-- plus inside an inner `for` loop before an outer CTA barrier.
private def divWhileSyncThenThreadReturnBody : List Statement :=
  [.whileLoop (.boolean Bool.true) [.invoke `T.sync_threads [], txThreadReturnStmt]]

private def divForThreadReturnBeforeSyncBody : List Statement :=
  [.loop [`i] `T.serial [.pos (.integer 0), .pos (.integer 4)] [txThreadReturnStmt],
   .invoke `T.sync_threads []]

-- Negative test 4 (R1e): `T.thread_return()` inside a `.role` block before a barrier
-- (and inside a loop after a barrier).
private def roleThreadReturnStmt : Statement :=
  .role (.integer 1) [.invoke `T.thread_return []]

private def divRoleThreadReturnBeforeSyncBody : List Statement :=
  [roleThreadReturnStmt, .invoke `T.sync_threads []]

private def divWhileSyncThenRoleThreadReturnBody : List Statement :=
  [.whileLoop (.boolean Bool.true) [.invoke `T.sync_threads [], roleThreadReturnStmt]]

-- Positive control: uniform `if bx == 0: T.thread_return()` before CTA `T.sync_threads()`.
private def uniBxConfig : BarrierGroupConfig :=
  { uniformScalars := [`bx] }

private def uniThreadReturnBeforeSyncBody : List Statement :=
  [.assign (.variable `tx) (.call `T.get_thread_binding []),
   .branch (.binary .eq (.ident `bx) (.integer 0)) [.invoke `T.thread_return []] [],
   .invoke `T.sync_threads []]

theorem divThreadReturnBeforeSync_checkLoopBarriers_refused :
    checkLoopBarriers defaultGroupConfig divThreadReturnBeforeSyncBody =
      .error divergentBarrierRefusal := by decide +kernel

theorem divThreadReturnBeforeSync_checkL_refused :
    checkL defaultGroupConfig [] Bool.true divThreadReturnBeforeSyncBody =
      .error divergentBarrierRefusal := by decide +kernel

theorem divThreadReturnBeforeSync_no_reading_run (ctx : Exec.Context) (K : List Name)
    (s s' : BarrierState) (ex : Exit) :
    ¬ Run (execBarrierReading ctx defaultGroupConfig divThreadReturnBeforeSyncBody K).toReading
      s [.invoke `T.sync_threads []] s' ex :=
  divergent_body_no_sync_run ctx defaultGroupConfig divThreadReturnBeforeSyncBody K
    divergentBarrierRefusal divThreadReturnBeforeSync_checkLoopBarriers_refused s s' [] ex

theorem divNestedThreadReturnBeforeSync_refused :
    checkLoopBarriers defaultGroupConfig divNestedThreadReturnBeforeSyncBody =
      .error divergentBarrierRefusal := by decide +kernel

theorem divNestedThreadReturnBeforeSync_no_reading_run (ctx : Exec.Context) (K : List Name)
    (s s' : BarrierState) (ex : Exit) :
    ¬ Run (execBarrierReading ctx defaultGroupConfig divNestedThreadReturnBeforeSyncBody K).toReading
      s [.invoke `T.sync_threads []] s' ex :=
  divergent_body_no_sync_run ctx defaultGroupConfig divNestedThreadReturnBeforeSyncBody K
    divergentBarrierRefusal divNestedThreadReturnBeforeSync_refused s s' [] ex

theorem divWhileSyncThenThreadReturn_refused :
    checkLoopBarriers defaultGroupConfig divWhileSyncThenThreadReturnBody =
      .error divergentBarrierRefusal := by decide +kernel

theorem divWhileSyncThenThreadReturn_no_reading_run (ctx : Exec.Context) (K : List Name)
    (s s' : BarrierState) (ex : Exit) :
    ¬ Run (execBarrierReading ctx defaultGroupConfig divWhileSyncThenThreadReturnBody K).toReading
      s [.invoke `T.sync_threads []] s' ex :=
  divergent_body_no_sync_run ctx defaultGroupConfig divWhileSyncThenThreadReturnBody K
    divergentBarrierRefusal divWhileSyncThenThreadReturn_refused s s' [] ex

theorem divForThreadReturnBeforeSync_refused :
    checkLoopBarriers defaultGroupConfig divForThreadReturnBeforeSyncBody =
      .error divergentBarrierRefusal := by decide +kernel

theorem divForThreadReturnBeforeSync_no_reading_run (ctx : Exec.Context) (K : List Name)
    (s s' : BarrierState) (ex : Exit) :
    ¬ Run (execBarrierReading ctx defaultGroupConfig divForThreadReturnBeforeSyncBody K).toReading
      s [.invoke `T.sync_threads []] s' ex :=
  divergent_body_no_sync_run ctx defaultGroupConfig divForThreadReturnBeforeSyncBody K
    divergentBarrierRefusal divForThreadReturnBeforeSync_refused s s' [] ex

theorem divRoleThreadReturnBeforeSync_refused :
    checkLoopBarriers defaultGroupConfig divRoleThreadReturnBeforeSyncBody =
      .error divergentBarrierRefusal := by decide +kernel

theorem divRoleThreadReturnBeforeSync_no_reading_run (ctx : Exec.Context) (K : List Name)
    (s s' : BarrierState) (ex : Exit) :
    ¬ Run (execBarrierReading ctx defaultGroupConfig divRoleThreadReturnBeforeSyncBody K).toReading
      s [.invoke `T.sync_threads []] s' ex :=
  divergent_body_no_sync_run ctx defaultGroupConfig divRoleThreadReturnBeforeSyncBody K
    divergentBarrierRefusal divRoleThreadReturnBeforeSync_refused s s' [] ex

theorem divWhileSyncThenRoleThreadReturn_refused :
    checkLoopBarriers defaultGroupConfig divWhileSyncThenRoleThreadReturnBody =
      .error divergentBarrierRefusal := by decide +kernel

theorem uniThreadReturnBeforeSync_checkLoopBarriers_ok :
    checkLoopBarriers uniBxConfig uniThreadReturnBeforeSyncBody = .ok () := by decide +kernel

theorem uniThreadReturnBeforeSync_checkL_ok :
    checkL uniBxConfig [`bx] Bool.true uniThreadReturnBeforeSyncBody =
      .ok ([`bx], Bool.true, Bool.true) := by decide +kernel

/-! ## 4. Axiom audit -/

#axiomsClean VeriTile.TileLang.Scale.LoopBarrier.barrierExecStep_of_execStmt
#axiomsClean VeriTile.TileLang.Scale.LoopBarrier.barrierExecStep_cases
#axiomsClean VeriTile.TileLang.Scale.LoopBarrier.no_guardedStep_of_divergent
#axiomsClean VeriTile.TileLang.Scale.LoopBarrier.checkLoopBarriers_branch_nonuniform_sync_refused
#axiomsClean VeriTile.TileLang.Scale.LoopBarrier.checkLoopBarriers_break_before_sync_refused
#axiomsClean VeriTile.TileLang.Scale.LoopBarrier.checkLoopBarriers_continue_before_sync_refused
#axiomsClean VeriTile.TileLang.Scale.LoopBarrier.checkLoopBarriers_nonuniform_count_refused
#axiomsClean VeriTile.TileLang.Scale.LoopBarrier.checkLoopBarriers_invalid_id_refused
#axiomsClean VeriTile.TileLang.Scale.LoopBarrier.checkLoopBarriers_cta_in_group_spec_refused
#axiomsClean VeriTile.TileLang.Scale.LoopBarrier.checkLoopBarriers_const_id_in_group_spec_refused
#axiomsClean VeriTile.TileLang.Scale.LoopBarrier.checkLoopBarriers_branch_return_refused
#axiomsClean VeriTile.TileLang.Scale.LoopBarrier.checkLoopBarriers_nested_kernel_refused
#axiomsClean VeriTile.TileLang.Scale.LoopBarrier.checkLoopBarriers_thread_return_before_sync_refused
#axiomsClean VeriTile.TileLang.Scale.LoopBarrier.checkLoopBarriers_uniform_thread_return_before_cta_sync_ok
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.k25Outer_ge_one_round
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.k26Outer_ge_one_round
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.k26_uniform_rounds_ge_one_witness
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.k26_unrestricted_sync2_can_clobber_is_token_in_rank
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.k28Loop_ge_one_round
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.k25Recv_ge_one_round
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.k25Recv_optionA_observes_peer_tail_write
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.k25_to_rewritten_ge_one_witness
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.k26_to_rewritten_ge_one_witness
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.k28_to_rewritten_ge_one_witness
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.divTxBody_no_reading_run
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.divBreakBody_no_reading_run
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.divContBody_no_reading_run
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.badNamedTxLane_no_reading_run
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.badNamedId_no_reading_run
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.divWhileSyncThenBreak_no_reading_run
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.divForSyncThenBreak_no_reading_run
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.k25OuterTrailingBreak_no_reading_run
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.divNestedBreak_no_reading_run
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.k25OuterNestedBreak_no_reading_run
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.divCtaInGroupSpec_no_reading_run
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.k25OuterCtaInGroupSpec_no_reading_run
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.divReturnBare_no_reading_run
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.k25OuterTrailingReturn_no_reading_run
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.divWhileSyncThenRoleBreak_no_reading_run
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.k25OuterRoleBreak_no_reading_run
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.constIdInGroupSpec_no_reading_run
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.reassignedGidDirect_no_reading_run
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.k25OuterReassignedGid_no_reading_run
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.reassignedGidLoopBinder_no_reading_run
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.divWhileRoleContinueSync_no_reading_run
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.nestedKernelResponsibleRank_no_reading_run
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.divThreadReturnBeforeSync_checkLoopBarriers_refused
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.divThreadReturnBeforeSync_checkL_refused
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.divThreadReturnBeforeSync_no_reading_run
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.divNestedThreadReturnBeforeSync_refused
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.divNestedThreadReturnBeforeSync_no_reading_run
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.divWhileSyncThenThreadReturn_refused
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.divWhileSyncThenThreadReturn_no_reading_run
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.divForThreadReturnBeforeSync_refused
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.divForThreadReturnBeforeSync_no_reading_run
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.divRoleThreadReturnBeforeSync_refused
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.divRoleThreadReturnBeforeSync_no_reading_run
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.divWhileSyncThenRoleThreadReturn_refused
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.uniThreadReturnBeforeSync_checkLoopBarriers_ok
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.uniThreadReturnBeforeSync_checkL_ok

/--
info: Trust assumptions used by checkLoopBarriers_thread_return_before_sync_refused:
  none
-/
#guard_msgs in #print_trust_assumptions checkLoopBarriers_thread_return_before_sync_refused
/--
info: Trust assumptions used by checkLoopBarriers_uniform_thread_return_before_cta_sync_ok:
  none
-/
#guard_msgs in #print_trust_assumptions checkLoopBarriers_uniform_thread_return_before_cta_sync_ok
/--
info: Trust assumptions used by divThreadReturnBeforeSync_checkLoopBarriers_refused:
  none
-/
#guard_msgs in #print_trust_assumptions divThreadReturnBeforeSync_checkLoopBarriers_refused
/--
info: Trust assumptions used by divThreadReturnBeforeSync_checkL_refused:
  none
-/
#guard_msgs in #print_trust_assumptions divThreadReturnBeforeSync_checkL_refused
/--
info: Trust assumptions used by divThreadReturnBeforeSync_no_reading_run:
  none
-/
#guard_msgs in #print_trust_assumptions divThreadReturnBeforeSync_no_reading_run
/--
info: Trust assumptions used by divNestedThreadReturnBeforeSync_refused:
  none
-/
#guard_msgs in #print_trust_assumptions divNestedThreadReturnBeforeSync_refused
/--
info: Trust assumptions used by divNestedThreadReturnBeforeSync_no_reading_run:
  none
-/
#guard_msgs in #print_trust_assumptions divNestedThreadReturnBeforeSync_no_reading_run
/--
info: Trust assumptions used by divWhileSyncThenThreadReturn_refused:
  none
-/
#guard_msgs in #print_trust_assumptions divWhileSyncThenThreadReturn_refused
/--
info: Trust assumptions used by divWhileSyncThenThreadReturn_no_reading_run:
  none
-/
#guard_msgs in #print_trust_assumptions divWhileSyncThenThreadReturn_no_reading_run
/--
info: Trust assumptions used by divForThreadReturnBeforeSync_refused:
  none
-/
#guard_msgs in #print_trust_assumptions divForThreadReturnBeforeSync_refused
/--
info: Trust assumptions used by divForThreadReturnBeforeSync_no_reading_run:
  none
-/
#guard_msgs in #print_trust_assumptions divForThreadReturnBeforeSync_no_reading_run
/--
info: Trust assumptions used by divRoleThreadReturnBeforeSync_refused:
  none
-/
#guard_msgs in #print_trust_assumptions divRoleThreadReturnBeforeSync_refused
/--
info: Trust assumptions used by divRoleThreadReturnBeforeSync_no_reading_run:
  none
-/
#guard_msgs in #print_trust_assumptions divRoleThreadReturnBeforeSync_no_reading_run
/--
info: Trust assumptions used by divWhileSyncThenRoleThreadReturn_refused:
  none
-/
#guard_msgs in #print_trust_assumptions divWhileSyncThenRoleThreadReturn_refused
/--
info: Trust assumptions used by uniThreadReturnBeforeSync_checkLoopBarriers_ok:
  none
-/
#guard_msgs in #print_trust_assumptions uniThreadReturnBeforeSync_checkLoopBarriers_ok
/--
info: Trust assumptions used by uniThreadReturnBeforeSync_checkL_ok:
  none
-/
#guard_msgs in #print_trust_assumptions uniThreadReturnBeforeSync_checkL_ok

end VeriTile.Tests.TileScaleLoopBarrier
