import VeriTile.TileLang.Scale.LoopBarrier
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.TokenLoopReceiverRound

/-! # Tests & `≥ 1`-round witnesses for `#3031` F1 (`Scale.LoopBarrier`)

1. Builds `execBarrierReading` (`RecvReading ((Expr.Frame × Nat) × (Name → Int))`) and
   `execBarrierFresh` (`FreshNames`) directly over `LoopBarrier.execStmtWithBarrier`, so an
   unconditional `T.sync_threads` inside a loop body steps as one round boundary (`round ↦ round + 1`)
   leaving scalars and memory unchanged, without modifying `tileSignatureAt` or any of the four
   `TokenLoop*.lean` files.
2. Checks `LoopBarrier.checkLoopBarriers []` on all four DeepEP token loops (`k25Outer`, `k26Outer`,
   `k28Loop`, `k25Recv`) and proves **concrete `≥ 1`-round `TokenLoops.Run` witnesses** on all four
   loops under `execBarrierReading`:
   - `k25Outer_ge_one_round`: 1 round of `DD:332`, `token_idx : 0 → 1`, `round : 0 → 1` (`DD:410`).
   - `k26Outer_ge_one_round`: 1 round of `DD:601`, `token_idx : 0 → 1`, `round : 0 → 1` (`DD:652`).
   - `k28Loop_ge_one_round`: 1 round of `DC:171`, `token_idx : 0 → 1`, `round : 0 → 1` (`DC:216`).
   - `k25Recv_ge_one_round`: 1 round of `DD:451`, `num_tokens_to_recv : 1 → 0`, `round : 0 → 2`
     (`DD:461` and `DD:509`).
3. Verifies that every thread-dependent barrier (`if tx == 0:`, `if lane_id == 0:`,
   `if T.shuffle_elect(32):`, `if is_token_in_rank[...]:`, `while recv_thread_id_in_rank == 0:`)
   stays **REFUSED RED** by `checkLoopBarriers` and admits no `GuardedStep`.
4. Audits all top theorems with `#axiomsClean`. -/

namespace VeriTile.Tests.TileScaleLoopBarrier
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec
open VeriTile.TileLang.Scale.LoopBarrier
open VeriTile.Bench.TileScaleDeepEPV1.TokenLoops

/-! ## 1. `execBarrierReading`: `RecvReading` & `FreshNames` over `LoopBarrier.execStmtWithBarrier` -/

/-- A leaf step on `(Expr.Frame × Nat)` via `LoopBarrier.execStmtWithBarrier` obeying the scalar
laws of `TokenLoopReceiverRound.LawStep`. -/
def BarrierLawStep (ctx : Exec.Context) (fr : Expr.Frame × Nat) (st : Statement)
    (fr' : Expr.Frame × Nat) : Prop :=
  execStmtWithBarrier ctx fr.1 fr.2 st = .ok fr' ∧
  (∀ x, x ∉ writes st → ival fr'.1 x = ival fr.1 x) ∧
  (∀ x v i, st = .assign (.variable x) v → ievalG (ival fr.1) v = some i → ival fr'.1 x = i) ∧
  (∀ x v i, st = .update (.variable x) .add v → ievalG (ival fr.1) v = some i →
    ival fr'.1 x = ival fr.1 x + i) ∧
  (∀ x v i, st = .update (.variable x) .sub v → ievalG (ival fr.1) v = some i →
    ival fr'.1 x = ival fr.1 x - i)

/-- Every unconditional `T.sync_threads()` is a `BarrierLawStep` advancing `round` by 1. -/
theorem sync_threads_0_barrierLawStep (ctx : Exec.Context) (f : Expr.Frame) (r : Nat) :
    BarrierLawStep ctx (f, r) (.invoke `T.sync_threads []) (f, r + 1) := by
  refine ⟨execStmtWithBarrier_sync_threads_0 ctx f r, fun _ _ => rfl, ?_, ?_, ?_⟩
  · intro _ _ _ h; cases h
  · intro _ _ _ h; cases h
  · intro _ _ _ h; cases h

/-- Every unconditional `T.sync_threads(id, n)` in `.tileScale` mode is a `BarrierLawStep`
advancing `round` by 1. -/
theorem sync_threads_2_barrierLawStep (ctx : Exec.Context) (hmode : ctx.mode = .tileScale)
    (f : Expr.Frame) (r : Nat) (a b : Argument) :
    BarrierLawStep ctx (f, r) (.invoke `T.sync_threads [a, b]) (f, r + 1) := by
  refine ⟨execStmtWithBarrier_sync_threads_2 ctx hmode f r a b, fun _ _ => rfl, ?_, ?_, ?_⟩
  · intro _ _ _ h; cases h
  · intro _ _ _ h; cases h
  · intro _ _ _ h; cases h

/-- Every `n = T.alloc_var("int32")` (with `n ∉ f.fixed`) is a `BarrierLawStep`. -/
theorem alloc_var_str_barrierLawStep (ctx : Exec.Context) (f : Expr.Frame) (r : Nat) (n : Name)
    (hfix : f.fixed.contains n = Bool.false) :
    BarrierLawStep ctx (f, r)
      (.assign (.variable n) (.call `T.alloc_var [.pos (.string "int32")]))
      ({ f with names := (n, .integer 0) :: f.names }, r) := by
  refine ⟨execStmtWithBarrier_alloc_var_str ctx f r n hfix, ?_, ?_, ?_, ?_⟩
  · intro x hx
    have hne : x ≠ n := fun h => hx (by subst h; exact written_assign_self x _)
    have hbeq : (x == n) = Bool.false := beq_false_of_ne hne
    simp [ival, List.lookup, hbeq]
  · intro x v i hst hv
    injection hst with _ hvEq
    subst hvEq
    simp [ievalG] at hv
  · intro _ _ _ h; cases h
  · intro _ _ _ h; cases h

/-- Every existing `TokenLoopReceiverRound.LawStep` on a non-barrier, non-`alloc_var` statement
lifts to a `BarrierLawStep` preserving `round`. -/
theorem barrierLawStep_of_lawStep (ctx : Exec.Context) {f f' : Expr.Frame} {r : Nat}
    {st : Statement} (hns : isSyncThreads st = Bool.false)
    (hna : isScalarAllocVar st = Bool.false) (hl : LawStep ctx f st f') :
    BarrierLawStep ctx (f, r) st (f', r) :=
  ⟨execStmtWithBarrier_of_non_sync ctx f f' r st hns hna hl.1, hl.2⟩

/-- Scalar view on `(Expr.Frame × Nat) × (Name → Int)`. -/
def valPB (K : List Name) (s : (Expr.Frame × Nat) × (Name → Int)) (x : Name) : Int :=
  if x ∈ K then s.2 x else ival s.1.1 x

/-- Leaves on `(Expr.Frame × Nat) × (Name → Int)`. -/
inductive BarrierExecLeaf (ctx : Exec.Context) (K : List Name) :
    (Expr.Frame × Nat) × (Name → Int) → Statement → (Expr.Frame × Nat) × (Name → Int) → Prop
  | ownSet {fr : Expr.Frame × Nat} {c : Name → Int} {y : Name} {v : Value} {i : Int} :
      y ∈ K → ievalG (valPB K (fr, c)) v = some i →
      BarrierExecLeaf ctx K (fr, c) (.assign (.variable y) v) (fr, Function.update c y i)
  | ownInc {fr : Expr.Frame × Nat} {c : Name → Int} {y : Name} :
      y ∈ K → BarrierExecLeaf ctx K (fr, c) (.update (.variable y) .add (.integer 1))
        (fr, Function.update c y (c y + 1))
  | step {fr fr' : Expr.Frame × Nat} {c : Name → Int} {st : Statement} :
      Free K [st] → BarrierLawStep ctx fr st fr' → BarrierExecLeaf ctx K (fr, c) st (fr', c)

private theorem valPB_off {K : List Name} {s : (Expr.Frame × Nat) × (Name → Int)} {x : Name}
    (hx : x ∉ K) : valPB K s x = ival s.1.1 x := by
  simp [valPB, hx]

private theorem eval_offB {K : List Name} {s : (Expr.Frame × Nat) × (Name → Int)} {v : Value}
    (h : ∀ y ∈ Params.valueRefs v, y ∉ K) : ievalG (valPB K s) v = ievalG (ival s.1.1) v :=
  ievalG_congr _ _ v fun y hy => valPB_off (h y hy)

/-- Condition evaluator extending `TokenLoopReceiverRound.itestG`: when `ievalG` does not cover
an operator (such as `%` in K25 `DD:346` / K26 `DD:615`), falls back to `fb` (`frameTest`)
instead of returning `none`. Preserves every `RecvReading` comparison law. -/
def itestBarrier (v : Name → Int) (fb : Value → Option Bool) : Value → Option Bool
  | .binary .lt a b => match ievalG v a, ievalG v b with
    | some i, some j => some (decide (i < j))
    | _, _ => fb (.binary .lt a b)
  | .binary .eq a b => match ievalG v a, ievalG v b with
    | some i, some j => some (decide (i = j))
    | _, _ => fb (.binary .eq a b)
  | .binary .ne a b => match ievalG v a, ievalG v b with
    | some i, some j => some (decide (i ≠ j))
    | _, _ => fb (.binary .ne a b)
  | .binary .gt a b => match ievalG v a, ievalG v b with
    | some i, some j => some (decide (j < i))
    | _, _ => fb (.binary .gt a b)
  | .binary .and p q => do return (← itestBarrier v fb p) && (← itestBarrier v fb q)
  | c => fb c

private theorem itestBarrier_congr (v w : Name → Int) (fb : Value → Option Bool) (c : Value)
    (h : ∀ y ∈ Params.valueRefs c, v y = w y) :
    itestBarrier v fb c = itestBarrier w fb c := by
  match c with
  | .binary .lt a b | .binary .eq a b | .binary .ne a b | .binary .gt a b =>
    have ha := ievalG_congr v w a fun y hy => h y (by simp [Params.valueRefs, hy])
    have hb := ievalG_congr v w b fun y hy => h y (by simp [Params.valueRefs, hy])
    simp only [itestBarrier, ha, hb]
  | .binary .and p q =>
    have hp := itestBarrier_congr v w fb p fun y hy => h y (by simp [Params.valueRefs, hy])
    have hq := itestBarrier_congr v w fb q fun y hy => h y (by simp [Params.valueRefs, hy])
    simp only [itestBarrier, hp, hq]
  | .ident _ | .integer _ | .decimal _ | .string _ | .boolean _ | .tuple _ | .list _
  | .index _ _ | .neg _ | .not _ | .conditional _ _ _ | .call _ _ | .layout _ _ _ | .layoutMap _ _
  | .binary .add _ _ | .binary .sub _ _ | .binary .mul _ _ | .binary .div _ _ | .binary .floorDiv _ _
  | .binary .mod _ _ | .binary .pow _ _ | .binary .le _ _ | .binary .ge _ _ | .binary .or _ _
  | .binary .xor _ _ =>
    rfl

/-- **`execBarrierReading ctx K`**: `RecvReading` over `LoopBarrier.execStmtWithBarrier`, ready for
Codex's `#3031` F1 `exec_*` re-proofs with `N ≥ 1` rounds. -/
def execBarrierReading (ctx : Exec.Context) (K : List Name) :
    RecvReading ((Expr.Frame × Nat) × (Name → Int)) where
  val := valPB K
  eval s := ievalG (valPB K s)
  leaf := BarrierExecLeaf ctx K
  test s c b := itestBarrier (valPB K s) (frameTest s.1.1) c = some b
  eval_ident _ _ := by simp [ievalG]
  eval_int _ _ := by simp [ievalG]
  eval_sub _ _ _ _ _ ha hb := by simp [ievalG, ha, hb]
  eval_min _ _ _ _ _ ha hb := by simp [ievalG, ha, hb]
  test_lt _ _ _ _ _ _ ha hb := by simp [itestBarrier, ha, hb, eq_comm]
  test_and s p q b := by
    simp only [itestBarrier]
    cases hp : itestBarrier (valPB K s) (frameTest s.1.1) p <;>
      cases hq : itestBarrier (valPB K s) (frameTest s.1.1) q <;> simp [eq_comm]
  test_det _ _ _ _ h h' := by rw [h] at h'; exact Option.some.inj h'
  frame s st s' x hl hx := by
    cases hl with
    | @ownSet fr c y v i hy _ =>
      have : x ≠ y := fun h => hx (by subst h; exact written_assign_self _ v)
      simp [valPB, this]
    | @ownInc fr c y hy =>
      have : x ≠ y := fun h => hx (by subst h; exact written_update_self _ .add (.integer 1))
      simp [valPB, this]
    | step _ hs => by_cases hk : x ∈ K <;> simp [valPB, hk, hs.2.1 x hx]
  assign s s' x v i hl hv := by
    cases hl with
    | ownSet hy hv' => rw [hv] at hv'; cases hv'; simp [valPB, hy]
    | @step fr fr' c _ hf hs =>
      obtain ⟨hx, hfv⟩ := free_assign hf
      rw [valPB_off hx]
      exact hs.2.2.1 x v i rfl (by rw [← eval_offB (s := (_, c)) hfv]; exact hv)
  add s s' x v i hl hv := by
    cases hl with
    | ownInc hy =>
      simp only [ievalG, Option.some.injEq] at hv; subst hv; simp [valPB, hy]
    | @step fr fr' c _ hf hs =>
      obtain ⟨hx, hfv⟩ := free_update hf
      rw [valPB_off hx, valPB_off hx]
      exact hs.2.2.2.1 x v i rfl (by rw [← eval_offB (s := (_, c)) hfv]; exact hv)
  sub s s' x v i hl hv := by
    cases hl with
    | @step fr fr' c _ hf hs =>
      obtain ⟨hx, hfv⟩ := free_update hf
      rw [valPB_off hx, valPB_off hx]
      exact hs.2.2.2.2 x v i rfl (by rw [← eval_offB (s := (_, c)) hfv]; exact hv)
  test_eq _ _ _ _ _ _ ha hb := by simp [itestBarrier, ha, hb, eq_comm]
  test_ne _ _ _ _ _ _ ha hb := by simp [itestBarrier, ha, hb, eq_comm]
  test_gt _ _ _ _ _ _ ha hb := by simp [itestBarrier, ha, hb, eq_comm]

/-- `FreshNames` witness for `execBarrierReading` (matching `TokenLoopReceiverRound.execFresh`). -/
def execBarrierFresh (ctx : Exec.Context) (K : List Name) :
    FreshNames (execBarrierReading ctx K).toReading K where
  eqv s t := s.1 = t.1
  refl _ := rfl
  symm h := h.symm
  trans h h' := h.trans h'
  val_eq {s t y} h hy := by
    show valPB K s y = valPB K t y
    rw [valPB_off hy, valPB_off hy, h]
  leaf_sim {s t st s'} h hf hl := by
    obtain ⟨fr, c⟩ := s; obtain ⟨fr', d⟩ := t
    simp only at h; subst h
    cases hl with
    | ownSet hy _ => exact absurd hy (free_assign hf).1
    | ownInc hy => exact absurd hy (free_update hf).1
    | step hf' hs => exact ⟨_, BarrierExecLeaf.step hf' hs, rfl⟩
  test_sim {s t c b} h hc ht := by
    show itestBarrier (valPB K t) (frameTest t.1.1) c = some b
    have : itestBarrier (valPB K s) (frameTest s.1.1) c = some b := ht
    rw [← h, ← this]
    exact itestBarrier_congr _ _ _ c fun y hy => by
      rw [valPB_off (fun hk => hc y hk hy), valPB_off (fun hk => hc y hk hy), h]
  set_own {s s' y v} hl hy := by
    cases hl with
    | ownSet _ _ => rfl
    | step hf _ => exact absurd hy (free_assign hf).1
  inc_own {s s' y} hl hy := by
    cases hl with
    | ownInc _ => rfl
    | step hf _ => exact absurd hy (free_update hf).1
  set_total s y v i hy hv := by obtain ⟨fr, c⟩ := s; exact ⟨_, BarrierExecLeaf.ownSet hy hv⟩
  inc_total s y hy := by obtain ⟨fr, c⟩ := s; exact ⟨_, BarrierExecLeaf.ownInc hy⟩

/-! ## 2. All four DeepEP token loops pass `checkLoopBarriers []` -/

theorem k25Outer_checkLoopBarriers : checkLoopBarriers [] k25Outer = .ok () := by decide +kernel
theorem k26Outer_checkLoopBarriers : checkLoopBarriers [] k26Outer = .ok () := by decide +kernel
theorem k28Loop_checkLoopBarriers : checkLoopBarriers [] k28Loop = .ok () := by decide +kernel
theorem k25Recv_checkLoopBarriers : checkLoopBarriers [] k25Recv = .ok () := by decide +kernel

#guard topLevelBarrierCount k25Outer == 1
#guard topLevelBarrierCount k26Outer == 1
#guard topLevelBarrierCount k28Loop == 1
#guard topLevelBarrierCount k25Recv == 2

/-! ## 3. Concrete `≥ 1`-round `TokenLoops.Run` proofs for all four token loops -/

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
     (`send_warp_id_in_rank, .integer 1),
     (`responsible_rank, .integer 0),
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
private theorem sync_warp_barrierLawStep (R : VeriTile.Triton.RoundingModel) (f : Expr.Frame) (r : Nat) :
    BarrierLawStep (scaleCtx R) (f, r) (.invoke `T.sync_warp []) (f, r) := by
  apply barrierLawStep_of_lawStep (scaleCtx R) rfl rfl
  exact invoke_lawStep (scaleCtx R) (Exec.execStmt_sync_warp (scaleCtx R) rfl f)

/-- Helper: concrete `Expr.step` assignment to a scalar variable matching `LawStep`. -/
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
  · intro y hy
    exact hframe y (fun h => hy (by subst h; exact written_assign_self y v))
  · intro x' v' i hEq hv
    injection hEq with hpx hvEq
    injection hpx with hx
    subst hx; subst hvEq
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
  · intro y hy
    exact hframe y (fun h => hy (by subst h; exact written_update_self y .add v))
  · intro _ _ _ h; cases h
  · intro x' v' i hEq hv
    injection hEq with hpx _ hvEq
    injection hpx with hx
    subst hx; subst hvEq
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
  · intro y hy
    exact hframe y (fun h => hy (by subst h; exact written_update_self y .sub v))
  · intro _ _ _ h; cases h
  · intro _ _ _ h; cases h
  · intro x' v' i hEq hv
    injection hEq with hpx _ hvEq
    injection hpx with hx
    subst hx; subst hvEq
    rw [heval i hv, hval]

/-- Helper: zero-iteration `T.serial` loop is a `BarrierLawStep` leaving `f` and `r` unchanged. -/
private theorem zero_serial_loop_barrierLawStep (R : VeriTile.Triton.RoundingModel)
    {f : Expr.Frame} {r : Nat}
    {ns : List Name} {args : List Argument} {code : List Statement}
    (hexec : Exec.execStmt (scaleCtx R) f (.loop ns `T.serial args code) = .ok f) :
    BarrierLawStep (scaleCtx R) (f, r) (.loop ns `T.serial args code) (f, r) := by
  apply barrierLawStep_of_lawStep (scaleCtx R) rfl rfl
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
      simp only at haxes hdtype hi64
      subst haxes; subst hdtype; subst hi64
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
      simp only at haxes hdtype hi64
      subst haxes; subst hdtype; subst hi64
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

private theorem k25_inner_one_round (R : VeriTile.Triton.RoundingModel) (f1 : Expr.Frame)
    (hf1 : f1 = { k25StartFrame with
      names := (`chunk_token_idx, .integer 0) :: (`chunk_token_idx, .integer 0) :: k25StartFrame.names })
    (inner tail : List Statement) {sEnd : (Expr.Frame × Nat) × (Name → Int)} {ex : Exit}
    (hInner : inner = k25Inner ∨ inner = k26Inner)
    (htail : Run (execBarrierReading (scaleCtx R) []).toReading
      (({ f1 with names := (`token_idx, .integer 1) :: f1.names }, 0), fun _ => 0) tail sEnd ex) :
    Run (execBarrierReading (scaleCtx R) []).toReading ((f1, 0), fun _ => 0)
      (.whileLoop innerC inner :: tail) sEnd ex := by
  let f2 : Expr.Frame := { f1 with names := (`token_idx, .integer 1) :: f1.names }
  have hcond1 : (execBarrierReading (scaleCtx R) []).test ((f1, 0), fun _ => 0) innerC Bool.true := by
    subst hf1
    show itestBarrier (valPB [] ((_, 0), fun _ => 0)) (frameTest _) innerC = some Bool.true
    decide
  have hcond2 : (execBarrierReading (scaleCtx R) []).test ((f2, 0), fun _ => 0) innerC Bool.false := by
    subst hf1
    show itestBarrier (valPB [] ((_, 0), fun _ => 0)) (frameTest _) innerC = some Bool.false
    decide
  have hbr1 : (execBarrierReading (scaleCtx R) []).test ((f1, 0), fun _ => 0)
      (.binary .and
        (.binary .eq (.binary .mod (.ident `token_idx) (.ident `num_warps_per_rank))
          (.ident `send_warp_id_in_rank))
        (.call `T.shuffle_elect [.pos (.integer 32)])) Bool.false := by
    subst hf1
    show itestBarrier (valPB [] ((_, 0), fun _ => 0)) (frameTest _) _ = some Bool.false
    have hleft : Expr.eval
        { k25StartFrame with names := (`chunk_token_idx, .integer 0) :: (`chunk_token_idx, .integer 0) :: k25StartFrame.names }
        (.binary .eq (.binary .mod (.ident `token_idx) (.ident `num_warps_per_rank))
          (.ident `send_warp_id_in_rank)) = .ok (.boolean Bool.false) :=
      eval_binary_eq_0_1 _ _ _
        (eval_binary_mod_0_3 _ _ _
          (eval_ident_int _ `token_idx 0 rfl)
          (eval_ident_int _ `num_warps_per_rank 3 rfl))
        (eval_ident_int _ `send_warp_id_in_rank 1 rfl)
    simp only [itestBarrier, ievalG, valPB, ival, List.not_mem_nil, ↓reduceIte, frameTest, hleft, eval_shuffle_elect]
    decide
  have hbr2 : (execBarrierReading (scaleCtx R) []).test ((f1, 0), fun _ => 0)
      (.not (.index `is_token_in_rank [.atIndex (.ident `token_idx), .atIndex (.ident `responsible_rank)]))
      Bool.true := by
    subst hf1
    show itestBarrier _ (frameTest _) _ = some Bool.true
    have he := eval_not_index_2d_zero_bool_false
      { k25StartFrame with names := (`chunk_token_idx, .integer 0) :: (`chunk_token_idx, .integer 0) :: k25StartFrame.names }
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
  have hlawInc : BarrierLawStep (scaleCtx R) (f1, 0) (.update (.variable `token_idx) .add (.integer 1)) (f2, 0) := by
    apply barrierLawStep_of_lawStep (scaleCtx R) rfl rfl
    refine step_var_add_lawStep R (z := 1) hstepInc ?_ ?_ (by simp [ievalG])
    · intro y hy
      have hb : (y == `token_idx) = Bool.false := beq_false_of_ne hy
      simp [f2, ival, List.lookup, hb]
    · subst hf1; decide
  have hbodyRun : Run (execBarrierReading (scaleCtx R) []).toReading ((f1, 0), fun _ => 0)
      inner ((f2, 0), fun _ => 0) .cont := by
    rcases hInner with rfl | rfl
    · change Run (execBarrierReading (scaleCtx R) []).toReading ((f1, 0), fun _ => 0)
        (.branch (.binary .and
          (.binary .eq (.binary .mod (.ident `token_idx) (.ident `num_warps_per_rank))
            (.ident `send_warp_id_in_rank))
          (.call `T.shuffle_elect [.pos (.integer 32)])) _ [] ::
         .branch (.not (.index `is_token_in_rank [.atIndex (.ident `token_idx), .atIndex (.ident `responsible_rank)]))
          [.update (.variable `token_idx) .add (.integer 1), .continueLoop] [] :: _)
        ((f2, 0), fun _ => 0) .cont
      exact Run.branch Bool.false hbr1 (Run.nil _)
        (Run.branchJump Bool.true hbr2
          (Run.leaf rfl (BarrierExecLeaf.step (free_nil _) hlawInc) Run.cont)
          (by decide))
    · change Run (execBarrierReading (scaleCtx R) []).toReading ((f1, 0), fun _ => 0)
        (.branch (.binary .and
          (.binary .eq (.binary .mod (.ident `token_idx) (.ident `num_warps_per_rank))
            (.ident `send_warp_id_in_rank))
          (.call `T.shuffle_elect [.pos (.integer 32)])) _ [] ::
         .branch (.not (.index `is_token_in_rank [.atIndex (.ident `token_idx), .atIndex (.ident `responsible_rank)]))
          [.update (.variable `token_idx) .add (.integer 1), .continueLoop] [] :: _)
        ((f2, 0), fun _ => 0) .cont
      exact Run.branch Bool.false hbr1 (Run.nil _)
        (Run.branchJump Bool.true hbr2
          (Run.leaf rfl (BarrierExecLeaf.step (free_nil _) hlawInc) Run.cont)
          (by decide))
  exact Run.whileRound hcond1 hbodyRun (by decide) (Run.whileDone hcond2 htail)

private theorem k25_or_k26_outer_ge_one_round (R : VeriTile.Triton.RoundingModel) (isK25 : Bool) :
    let body := if isK25 then k25Outer else k26Outer
    ∃ s1, Run (execBarrierReading (scaleCtx R) []).toReading ((k25StartFrame, 0), fun _ => 0)
        [.whileLoop outerC body] s1 .normal ∧
      s1.1.2 = 1 ∧
      (execBarrierReading (scaleCtx R) []).val s1 `token_idx = 1 := by
  intro body
  let fAlloc : Expr.Frame := { k25StartFrame with names := (`chunk_token_idx, .integer 0) :: k25StartFrame.names }
  let f1 : Expr.Frame := { k25StartFrame with
    names := (`chunk_token_idx, .integer 0) :: (`chunk_token_idx, .integer 0) :: k25StartFrame.names }
  let f2 : Expr.Frame := { f1 with names := (`token_idx, .integer 1) :: f1.names }
  refine ⟨((f2, 1), fun _ => 0), ?_, rfl, rfl⟩
  have houter1 : (execBarrierReading (scaleCtx R) []).test ((k25StartFrame, 0), fun _ => 0) outerC Bool.true := by
    show itestBarrier (valPB [] ((k25StartFrame, 0), fun _ => 0)) (frameTest k25StartFrame) outerC = some Bool.true
    decide
  have houter2 : (execBarrierReading (scaleCtx R) []).test ((f2, 1), fun _ => 0) outerC Bool.false := by
    show itestBarrier (valPB [] ((f2, 1), fun _ => 0)) (frameTest f2) outerC = some Bool.false
    decide
  have helect32 : (execBarrierReading (scaleCtx R) []).test ((k25StartFrame, 0), fun _ => 0)
      (.call `T.shuffle_elect [.pos (.integer 32)]) Bool.false := by
    show itestBarrier _ (frameTest k25StartFrame) _ = some Bool.false
    simp only [itestBarrier, frameTest, eval_shuffle_elect]; decide
  have helect96 : (execBarrierReading (scaleCtx R) []).test ((f2, 1), fun _ => 0)
      (.call `T.shuffle_elect [.pos (.integer 96)]) Bool.false := by
    show itestBarrier _ (frameTest f2) _ = some Bool.false
    simp only [itestBarrier, frameTest, eval_shuffle_elect]; decide
  have hk25TailCond : (execBarrierReading (scaleCtx R) []).test ((f2, 1), fun _ => 0)
      (.binary .and (.binary .eq (.ident `send_warp_id_in_rank) (.integer 0))
        (.call `T.shuffle_elect [.pos (.integer 32)])) Bool.false := by
    show itestBarrier _ (frameTest f2) _ = some Bool.false
    simp only [itestBarrier, ievalG, valPB, ival, List.not_mem_nil, ↓reduceIte, frameTest, eval_shuffle_elect]
    decide
  have hAlloc : BarrierLawStep (scaleCtx R) (k25StartFrame, 0)
      (.assign (.variable `chunk_token_idx) (.call `T.alloc_var [.pos (.string "int32")])) (fAlloc, 0) :=
    alloc_var_str_barrierLawStep (scaleCtx R) k25StartFrame 0 `chunk_token_idx rfl
  have hSetZeroStep : Expr.step fAlloc (.assign (.variable `chunk_token_idx) (.integer 0)) = .ok f1 :=
    step_assign_var_int fAlloc `chunk_token_idx (.integer 0) 0 (by decide)
      (eval_nat_lit fAlloc 0 (by decide)) (by show True; trivial)
  have hSetZero : BarrierLawStep (scaleCtx R) (fAlloc, 0)
      (.assign (.variable `chunk_token_idx) (.integer 0)) (f1, 0) := by
    apply barrierLawStep_of_lawStep (scaleCtx R) rfl rfl
    refine step_var_assign_lawStep R (z := 0) hSetZeroStep ?_ (by decide) (by simp [ievalG])
    intro y hy
    have hb : (y == `chunk_token_idx) = Bool.false := beq_false_of_ne hy
    simp [f1, fAlloc, ival, List.lookup, hb]
  have hSync : BarrierLawStep (scaleCtx R) (f2, 0)
      (.invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)])
      (f2, 1) :=
    sync_threads_2_barrierLawStep (scaleCtx R) rfl f2 0 _ _
  have hbody : Run (execBarrierReading (scaleCtx R) []).toReading ((k25StartFrame, 0), fun _ => 0)
      body ((f2, 1), fun _ => 0) .normal := by
    cases isK25
    · have htail : Run (execBarrierReading (scaleCtx R) []).toReading ((f2, 0), fun _ => 0)
          (k26Outer.drop 5) ((f2, 1), fun _ => 0) .normal := by
        change Run (execBarrierReading (scaleCtx R) []).toReading ((f2, 0), fun _ => 0)
          [.invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)],
           .branch (.call `T.shuffle_elect [.pos (.integer 96)]) _ []]
          ((f2, 1), fun _ => 0) .normal
        exact Run.leaf rfl (BarrierExecLeaf.step (free_nil _) hSync)
          (Run.branch Bool.false helect96 (Run.nil _) (Run.nil _))
      have hmid := k25_inner_one_round R f1 rfl k26Inner (k26Outer.drop 5) (Or.inr rfl) htail
      change Run (execBarrierReading (scaleCtx R) []).toReading ((k25StartFrame, 0), fun _ => 0)
        (.branch (.call `T.shuffle_elect [.pos (.integer 32)]) _ [] ::
         .invoke `T.sync_warp [] ::
         .assign (.variable `chunk_token_idx) (.call `T.alloc_var [.pos (.string "int32")]) ::
         .assign (.variable `chunk_token_idx) (.integer 0) ::
         .whileLoop innerC k26Inner :: k26Outer.drop 5)
        ((f2, 1), fun _ => 0) .normal
      exact Run.branch Bool.false helect32 (Run.nil _)
        (Run.leaf rfl (BarrierExecLeaf.step (free_nil _) (sync_warp_barrierLawStep R k25StartFrame 0))
          (Run.leaf rfl (BarrierExecLeaf.step (free_nil _) hAlloc)
            (Run.leaf rfl (BarrierExecLeaf.step (free_nil _) hSetZero) hmid)))
    · have htail : Run (execBarrierReading (scaleCtx R) []).toReading ((f2, 0), fun _ => 0)
          (k25Outer.drop 5) ((f2, 1), fun _ => 0) .normal := by
        change Run (execBarrierReading (scaleCtx R) []).toReading ((f2, 0), fun _ => 0)
          [.invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)],
           .branch (.binary .and (.binary .eq (.ident `send_warp_id_in_rank) (.integer 0))
             (.call `T.shuffle_elect [.pos (.integer 32)])) _ []]
          ((f2, 1), fun _ => 0) .normal
        exact Run.leaf rfl (BarrierExecLeaf.step (free_nil _) hSync)
          (Run.branch Bool.false hk25TailCond (Run.nil _) (Run.nil _))
      have hmid := k25_inner_one_round R f1 rfl k25Inner (k25Outer.drop 5) (Or.inl rfl) htail
      change Run (execBarrierReading (scaleCtx R) []).toReading ((k25StartFrame, 0), fun _ => 0)
        (.branch (.call `T.shuffle_elect [.pos (.integer 32)]) _ [] ::
         .invoke `T.sync_warp [] ::
         .assign (.variable `chunk_token_idx) (.call `T.alloc_var [.pos (.string "int32")]) ::
         .assign (.variable `chunk_token_idx) (.integer 0) ::
         .whileLoop innerC k25Inner :: k25Outer.drop 5)
        ((f2, 1), fun _ => 0) .normal
      exact Run.branch Bool.false helect32 (Run.nil _)
        (Run.leaf rfl (BarrierExecLeaf.step (free_nil _) (sync_warp_barrierLawStep R k25StartFrame 0))
          (Run.leaf rfl (BarrierExecLeaf.step (free_nil _) hAlloc)
            (Run.leaf rfl (BarrierExecLeaf.step (free_nil _) hSetZero) hmid)))
  exact Run.whileRound houter1 hbody (by decide) (Run.whileDone houter2 (Run.nil _))

/-- **K25 `DD:332` (`k25Outer`) enters `execBarrierReading` with `≥ 1` round** (`round = 1` across
`DD:410`, `token_idx : 0 → 1`). -/
theorem k25Outer_ge_one_round (R : VeriTile.Triton.RoundingModel) :
    ∃ s1, Run (execBarrierReading (scaleCtx R) []).toReading ((k25StartFrame, 0), fun _ => 0)
        [.whileLoop outerC k25Outer] s1 .normal ∧
      1 ≤ s1.1.2 ∧
      (execBarrierReading (scaleCtx R) []).val s1 `token_idx = 1 := by
  obtain ⟨s1, hrun, hr, ht⟩ := k25_or_k26_outer_ge_one_round R Bool.true
  exact ⟨s1, hrun, by omega, ht⟩

/-- **K26 `DD:601` (`k26Outer`) enters `execBarrierReading` with `≥ 1` round** (`round = 1` across
`DD:652`, `token_idx : 0 → 1`). -/
theorem k26Outer_ge_one_round (R : VeriTile.Triton.RoundingModel) :
    ∃ s1, Run (execBarrierReading (scaleCtx R) []).toReading ((k25StartFrame, 0), fun _ => 0)
        [.whileLoop outerC k26Outer] s1 .normal ∧
      1 ≤ s1.1.2 ∧
      (execBarrierReading (scaleCtx R) []).val s1 `token_idx = 1 := by
  obtain ⟨s1, hrun, hr, ht⟩ := k25_or_k26_outer_ge_one_round R Bool.false
  exact ⟨s1, hrun, by omega, ht⟩

/-- **K28 `DC:171` (`k28Loop`) enters `execBarrierReading` with `≥ 1` round** (`round = 1` across
`DC:216`, `token_idx : 0 → 1`). -/
theorem k28Loop_ge_one_round (R : VeriTile.Triton.RoundingModel) :
    ∃ s1, Run (execBarrierReading (scaleCtx R) []).toReading ((k28StartFrame, 0), fun _ => 0)
        [.whileLoop outerC k28Loop] s1 .normal ∧
      1 ≤ s1.1.2 ∧
      (execBarrierReading (scaleCtx R) []).val s1 `token_idx = 1 := by
  let f1 : Expr.Frame := { k28StartFrame with names := (`num_round_tokens, .integer 1) :: k28StartFrame.names }
  let f2 : Expr.Frame := { f1 with names := (`token_idx, .integer 1) :: f1.names }
  let f3 : Expr.Frame := { f2 with names := (`current_channel_tail_idx, .integer 1) :: f2.names }
  refine ⟨((f3, 1), fun _ => 0), ?_, by decide, rfl⟩
  have houter1 : (execBarrierReading (scaleCtx R) []).test ((k28StartFrame, 0), fun _ => 0) outerC Bool.true := by
    show itestBarrier _ _ outerC = some Bool.true; decide
  have houter2 : (execBarrierReading (scaleCtx R) []).test ((f3, 1), fun _ => 0) outerC Bool.false := by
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
    step_assign_var_int k28StartFrame `num_round_tokens _ 1 (by decide) hMinEval
      (by show True; trivial)
  have hMinLaw : BarrierLawStep (scaleCtx R) (k28StartFrame, 0)
      (.assign (.variable `num_round_tokens)
        (.call `T.min [.pos (.ident `num_max_send_tokens),
          .pos (.binary .sub (.ident `token_end_idx) (.ident `token_idx))])) (f1, 0) := by
    apply barrierLawStep_of_lawStep (scaleCtx R) rfl rfl
    refine step_var_assign_lawStep R (z := 1) hMinStep ?_ (by decide) ?_
    · intro y hy
      have hb : (y == `num_round_tokens) = Bool.false := beq_false_of_ne hy
      simp [f1, ival, List.lookup, hb]
    · intro i hi
      have h0 : ievalG (ival k28StartFrame) (.call `T.min [.pos (.ident `num_max_send_tokens),
          .pos (.binary .sub (.ident `token_end_idx) (.ident `token_idx))]) = some 1 := by decide
      rw [h0] at hi; exact (Option.some.inj hi).symm
  have helect32 : (execBarrierReading (scaleCtx R) []).test ((f1, 0), fun _ => 0)
      (.call `T.shuffle_elect [.pos (.integer 32)]) Bool.false := by
    show itestBarrier _ (frameTest f1) _ = some Bool.false
    simp only [itestBarrier, frameTest, eval_shuffle_elect]; decide
  have helect96 : (execBarrierReading (scaleCtx R) []).test ((f3, 1), fun _ => 0)
      (.call `T.shuffle_elect [.pos (.integer 96)]) Bool.false := by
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
  have hTokLaw : BarrierLawStep (scaleCtx R) (f1, 0)
      (.update (.variable `token_idx) .add (.ident `num_round_tokens)) (f2, 0) := by
    apply barrierLawStep_of_lawStep (scaleCtx R) rfl rfl
    refine step_var_add_lawStep R (z := 1) hTokStep ?_ (by decide) ?_
    · intro y hy
      have hb : (y == `token_idx) = Bool.false := beq_false_of_ne hy
      simp [f2, ival, List.lookup, hb]
    · intro i hi
      have h0 : ievalG (ival f1) (.ident `num_round_tokens) = some 1 := by decide
      rw [h0] at hi; exact (Option.some.inj hi).symm
  have hTailStep : Expr.step f2
      (.update (.variable `current_channel_tail_idx) .add (.ident `num_round_tokens)) = .ok f3 :=
    step_update_var_add_int f2 `current_channel_tail_idx (.ident `num_round_tokens) 0 1 (by decide) rfl
      (eval_ident_int f2 `num_round_tokens 1 rfl) (by decide) (by decide)
  have hTailLaw : BarrierLawStep (scaleCtx R) (f2, 0)
      (.update (.variable `current_channel_tail_idx) .add (.ident `num_round_tokens)) (f3, 0) := by
    apply barrierLawStep_of_lawStep (scaleCtx R) rfl rfl
    refine step_var_add_lawStep R (z := 1) hTailStep ?_ (by decide) ?_
    · intro y hy
      have hb : (y == `current_channel_tail_idx) = Bool.false := beq_false_of_ne hy
      simp [f3, ival, List.lookup, hb]
    · intro i hi
      have h0 : ievalG (ival f2) (.ident `num_round_tokens) = some 1 := by decide
      rw [h0] at hi; exact (Option.some.inj hi).symm
  have hSync : BarrierLawStep (scaleCtx R) (f3, 0)
      (.invoke `T.sync_threads [.pos (.ident `send_rank_id), .pos (.ident `threads_per_rank)])
      (f3, 1) :=
    sync_threads_2_barrierLawStep (scaleCtx R) rfl f3 0 _ _
  have hbody : Run (execBarrierReading (scaleCtx R) []).toReading ((k28StartFrame, 0), fun _ => 0)
      k28Loop ((f3, 1), fun _ => 0) .normal := by
    change Run (execBarrierReading (scaleCtx R) []).toReading ((k28StartFrame, 0), fun _ => 0)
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
      ((f3, 1), fun _ => 0) .normal
    exact Run.leaf rfl (BarrierExecLeaf.step (free_nil _) hMinLaw)
      (Run.branch Bool.false helect32 (Run.nil _)
        (Run.leaf rfl (BarrierExecLeaf.step (free_nil _) (sync_warp_barrierLawStep R f1 0))
          (Run.leaf rfl (BarrierExecLeaf.step (free_nil _) (zero_serial_loop_barrierLawStep R (hLoopZero _)))
            (Run.leaf rfl (BarrierExecLeaf.step (free_nil _) hTokLaw)
              (Run.leaf rfl (BarrierExecLeaf.step (free_nil _) hTailLaw)
                (Run.leaf rfl (BarrierExecLeaf.step (free_nil _) hSync)
                  (Run.branch Bool.false helect96 (Run.nil _) (Run.nil _))))))))
  exact Run.whileRound houter1 hbody (by decide) (Run.whileDone houter2 (Run.nil _))

/-- **K25 receiver `DD:451` (`k25Recv`) enters `execBarrierReading` with `≥ 1` round** (`round = 2`
across `DD:461` and `DD:509`, `num_tokens_to_recv : 1 → 0`). -/
theorem k25Recv_ge_one_round (R : VeriTile.Triton.RoundingModel) :
    ∃ s1, Run (execBarrierReading (scaleCtx R) []).toReading ((k25RecvStartFrame, 0), fun _ => 0)
        [.whileLoop recvC k25Recv] s1 .normal ∧
      1 ≤ s1.1.2 ∧
      (execBarrierReading (scaleCtx R) []).val s1 `num_tokens_to_recv = 0 := by
  let f1 : Expr.Frame := { k25RecvStartFrame with names := (`cached_channel_tail_idx, .integer 1) :: k25RecvStartFrame.names }
  let f2 : Expr.Frame := { f1 with names := (`num_cur_recv_tokens, .integer 1) :: f1.names }
  let f3 : Expr.Frame := { f2 with names := (`cached_channel_head_idx, .integer 1) :: f2.names }
  let f4 : Expr.Frame := { f3 with names := (`total_offset, .integer 1) :: f3.names }
  let f5 : Expr.Frame := { f4 with names := (`num_tokens_to_recv, .integer 0) :: f4.names }
  refine ⟨((f5, 2), fun _ => 0), ?_, by decide, rfl⟩
  have hrecv1 : (execBarrierReading (scaleCtx R) []).test ((k25RecvStartFrame, 0), fun _ => 0) recvC Bool.true := by
    show itestBarrier _ _ recvC = some Bool.true; decide
  have hrecv2 : (execBarrierReading (scaleCtx R) []).test ((f5, 2), fun _ => 0) recvC Bool.false := by
    show itestBarrier _ _ recvC = some Bool.false; decide
  have hpollFalse : (execBarrierReading (scaleCtx R) []).test ((k25RecvStartFrame, 0), fun _ => 0)
      (.binary .eq (.ident `recv_thread_id_in_rank) (.integer 0)) Bool.false := by
    show itestBarrier _ _ _ = some Bool.false; decide
  have hSync1 : BarrierLawStep (scaleCtx R) (k25RecvStartFrame, 0)
      (.invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)])
      (k25RecvStartFrame, 1) :=
    sync_threads_2_barrierLawStep (scaleCtx R) rfl k25RecvStartFrame 0 _ _
  have hReadTailEval : Expr.eval k25RecvStartFrame
      (.index `shared_channel_tail_idx [.atIndex (.ident `responsible_rank)]) = .ok (.integer 1) := by
    simpa using eval_index_1d_zero_int k25RecvStartFrame `shared_channel_tail_idx sharedTailReg
      (.ident `responsible_rank) 1 rfl rfl rfl rfl
      (eval_ident_int k25RecvStartFrame `responsible_rank 0 rfl)
      (by simp [k25RecvStartFrame, k25RecvMem, DistState.putCell, Function.update])
  have hReadTailStep : Expr.step k25RecvStartFrame
      (.assign (.variable `cached_channel_tail_idx)
        (.index `shared_channel_tail_idx [.atIndex (.ident `responsible_rank)])) = .ok f1 :=
    step_assign_var_int k25RecvStartFrame `cached_channel_tail_idx _ 1 (by decide) hReadTailEval
      (by show True; trivial)
  have hReadTail : BarrierLawStep (scaleCtx R) (k25RecvStartFrame, 1)
      (.assign (.variable `cached_channel_tail_idx)
        (.index `shared_channel_tail_idx [.atIndex (.ident `responsible_rank)])) (f1, 1) := by
    apply barrierLawStep_of_lawStep (scaleCtx R) rfl rfl
    refine step_var_assign_lawStep R (z := 1) hReadTailStep ?_ (by decide) (by simp [ievalG])
    intro y hy
    have hb : (y == `cached_channel_tail_idx) = Bool.false := beq_false_of_ne hy
    simp [f1, ival, List.lookup, hb]
  have hNumCurStep : Expr.step f1
      (.assign (.variable `num_cur_recv_tokens)
        (.binary .sub (.ident `cached_channel_tail_idx) (.ident `cached_channel_head_idx))) = .ok f2 :=
    step_assign_var_int f1 `num_cur_recv_tokens _ 1 (by decide)
      (eval_binary_sub_int f1 _ _ 1 0
        (eval_ident_int f1 `cached_channel_tail_idx 1 rfl)
        (eval_ident_int f1 `cached_channel_head_idx 0 rfl) (by decide) (by decide))
      (by show True; trivial)
  have hNumCur : BarrierLawStep (scaleCtx R) (f1, 1)
      (.assign (.variable `num_cur_recv_tokens)
        (.binary .sub (.ident `cached_channel_tail_idx) (.ident `cached_channel_head_idx))) (f2, 1) := by
    apply barrierLawStep_of_lawStep (scaleCtx R) rfl rfl
    refine step_var_assign_lawStep R (z := 1) hNumCurStep ?_ (by decide) ?_
    · intro y hy
      have hb : (y == `num_cur_recv_tokens) = Bool.false := beq_false_of_ne hy
      simp [f2, ival, List.lookup, hb]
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
      (fun _ h => by cases h) (fun _ h => by cases h) (fun _ h => by cases h)
      (by decide) (by decide)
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
      (fun _ h => by cases h) (fun _ h => by cases h) (fun _ h => by cases h)
      (by decide) (by decide)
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
      (fun _ h => by cases h) (fun _ h => by cases h) (fun _ h => by cases h)
      (by decide) (by decide)
  have hHeadStep : Expr.step f2 (.update (.variable `cached_channel_head_idx) .add (.ident `num_cur_recv_tokens)) = .ok f3 :=
    step_update_var_add_int f2 `cached_channel_head_idx (.ident `num_cur_recv_tokens) 0 1 (by decide) rfl
      (eval_ident_int f2 `num_cur_recv_tokens 1 rfl) (by decide) (by decide)
  have hHeadLaw : BarrierLawStep (scaleCtx R) (f2, 1)
      (.update (.variable `cached_channel_head_idx) .add (.ident `num_cur_recv_tokens)) (f3, 1) := by
    apply barrierLawStep_of_lawStep (scaleCtx R) rfl rfl
    refine step_var_add_lawStep R (z := 1) hHeadStep ?_ (by decide) ?_
    · intro y hy
      have hb : (y == `cached_channel_head_idx) = Bool.false := beq_false_of_ne hy
      simp [f3, ival, List.lookup, hb]
    · intro i hi
      have h0 : ievalG (ival f2) (.ident `num_cur_recv_tokens) = some 1 := by decide
      rw [h0] at hi; exact (Option.some.inj hi).symm
  have hOffStep : Expr.step f3 (.update (.variable `total_offset) .add (.ident `num_cur_recv_tokens)) = .ok f4 :=
    step_update_var_add_int f3 `total_offset (.ident `num_cur_recv_tokens) 0 1 (by decide) rfl
      (eval_ident_int f3 `num_cur_recv_tokens 1 rfl) (by decide) (by decide)
  have hOffLaw : BarrierLawStep (scaleCtx R) (f3, 1)
      (.update (.variable `total_offset) .add (.ident `num_cur_recv_tokens)) (f4, 1) := by
    apply barrierLawStep_of_lawStep (scaleCtx R) rfl rfl
    refine step_var_add_lawStep R (z := 1) hOffStep ?_ (by decide) ?_
    · intro y hy
      have hb : (y == `total_offset) = Bool.false := beq_false_of_ne hy
      simp [f4, ival, List.lookup, hb]
    · intro i hi
      have h0 : ievalG (ival f3) (.ident `num_cur_recv_tokens) = some 1 := by decide
      rw [h0] at hi; exact (Option.some.inj hi).symm
  have hSync2 : BarrierLawStep (scaleCtx R) (f4, 1)
      (.invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)])
      (f4, 2) :=
    sync_threads_2_barrierLawStep (scaleCtx R) rfl f4 1 _ _
  have hStBranchFalse : (execBarrierReading (scaleCtx R) []).test ((f4, 2), fun _ => 0)
      (.binary .and
        (.binary .eq (.ident `recv_warp_id_in_rank) (.binary .sub (.ident `num_warps_per_rank) (.integer 1)))
        (.call `T.shuffle_elect [.pos (.integer 32)])) Bool.false := by
    show itestBarrier _ (frameTest f4) _ = some Bool.false
    simp only [itestBarrier, ievalG, valPB, ival, List.not_mem_nil, ↓reduceIte, frameTest, eval_shuffle_elect]
    decide
  have hDecStep : Expr.step f4 (.update (.variable `num_tokens_to_recv) .sub (.ident `num_cur_recv_tokens)) = .ok f5 :=
    step_update_var_sub_int f4 `num_tokens_to_recv (.ident `num_cur_recv_tokens) 1 1 (by decide) rfl
      (eval_ident_int f4 `num_cur_recv_tokens 1 rfl) (by decide) (by decide)
  have hDecLaw : BarrierLawStep (scaleCtx R) (f4, 2)
      (.update (.variable `num_tokens_to_recv) .sub (.ident `num_cur_recv_tokens)) (f5, 2) := by
    apply barrierLawStep_of_lawStep (scaleCtx R) rfl rfl
    refine step_var_sub_lawStep R (z := 1) hDecStep ?_ (by decide) ?_
    · intro y hy
      have hb : (y == `num_tokens_to_recv) = Bool.false := beq_false_of_ne hy
      simp [f5, ival, List.lookup, hb]
    · intro i hi
      have h0 : ievalG (ival f4) (.ident `num_cur_recv_tokens) = some 1 := by decide
      rw [h0] at hi; exact (Option.some.inj hi).symm
  have hbody : Run (execBarrierReading (scaleCtx R) []).toReading ((k25RecvStartFrame, 0), fun _ => 0)
      k25Recv ((f5, 2), fun _ => 0) .normal := by
    change Run (execBarrierReading (scaleCtx R) []).toReading ((k25RecvStartFrame, 0), fun _ => 0)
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
      ((f5, 2), fun _ => 0) .normal
    exact Run.whileDone hpollFalse
      (Run.leaf rfl (BarrierExecLeaf.step (free_nil _) hSync1)
        (Run.leaf rfl (BarrierExecLeaf.step (free_nil _) hReadTail)
          (Run.leaf rfl (BarrierExecLeaf.step (free_nil _) hNumCur)
            (Run.leaf rfl (BarrierExecLeaf.step (free_nil _) (zero_serial_loop_barrierLawStep R (hLoop1 _)))
              (Run.leaf rfl (BarrierExecLeaf.step (free_nil _) (zero_serial_loop_barrierLawStep R (hLoop2 _)))
                (Run.leaf rfl (BarrierExecLeaf.step (free_nil _) (zero_serial_loop_barrierLawStep R (hLoop3 _)))
                  (Run.leaf rfl (BarrierExecLeaf.step (free_nil _) hHeadLaw)
                    (Run.leaf rfl (BarrierExecLeaf.step (free_nil _) hOffLaw)
                      (Run.leaf rfl (BarrierExecLeaf.step (free_nil _) hSync2)
                        (Run.branch Bool.false hStBranchFalse (Run.nil _)
                          (Run.leaf rfl (BarrierExecLeaf.step (free_nil _) hDecLaw) (Run.nil _))))))))))))
  exact Run.whileRound hrecv1 hbody (by decide) (Run.whileDone hrecv2 (Run.nil _))

/-! ## 4. Negative controls: thread-dependent barrier refusals stay RED -/

private def divTxBody : List Statement :=
  [.branch (.binary .eq (.ident `tx) (.integer 0)) [.invoke `T.sync_threads []] []]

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

#guard checkLoopBarriers [] divTxBody == .error divergentBarrierRefusal
#guard checkLoopBarriers [] divLaneNamedBody == .error divergentBarrierRefusal
#guard checkLoopBarriers [] divElectBody == .error divergentBarrierRefusal
#guard checkLoopBarriers [] divMemBody == .error divergentBarrierRefusal
#guard checkLoopBarriers [] divWhileBody == .error divergentBarrierRefusal
#guard match checkLoopBarriers [] badArityBody with | .error _ => Bool.true | .ok _ => Bool.false

-- Even when a caller supplies a CTA-uniform constant name `num_topk`, `tx == 0` stays refused RED.
#guard checkLoopBarriers [`num_topk] divTxBody == .error divergentBarrierRefusal

-- Semantic refusal: no `GuardedStep` exists on a thread-dependent barrier body.
theorem divTxBody_no_guardedStep (ctx : Exec.Context) (st : Statement) (s s' : Expr.Frame × Nat) :
    ¬ GuardedStep ctx [] divTxBody st s s' :=
  no_guardedStep_of_divergent ctx [] divTxBody divergentBarrierRefusal
    (checkLoopBarriers_branch_nonuniform_sync_refused [] _ [] [] rfl) st s s'

theorem divElectBody_no_guardedStep (ctx : Exec.Context) (st : Statement) (s s' : Expr.Frame × Nat) :
    ¬ GuardedStep ctx [] divElectBody st s s' :=
  no_guardedStep_of_divergent ctx [] divElectBody divergentBarrierRefusal
    (checkLoopBarriers_branch_nonuniform_sync_refused [] _ _ [] rfl) st s s'

/-! ## 5. Axiom audit -/

#axiomsClean VeriTile.TileLang.Scale.LoopBarrier.execStmtWithBarrier_sync_threads_0
#axiomsClean VeriTile.TileLang.Scale.LoopBarrier.execStmtWithBarrier_sync_threads_2
#axiomsClean VeriTile.TileLang.Scale.LoopBarrier.execStmtWithBarrier_alloc_var_str
#axiomsClean VeriTile.TileLang.Scale.LoopBarrier.execStmtWithBarrier_of_non_sync
#axiomsClean VeriTile.TileLang.Scale.LoopBarrier.execStmtWithBarrier_cases
#axiomsClean VeriTile.TileLang.Scale.LoopBarrier.no_guardedStep_of_divergent
#axiomsClean VeriTile.TileLang.Scale.LoopBarrier.checkLoopBarriers_branch_nonuniform_sync_refused
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.k25Outer_checkLoopBarriers
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.k26Outer_checkLoopBarriers
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.k28Loop_checkLoopBarriers
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.k25Recv_checkLoopBarriers
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.k25Outer_ge_one_round
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.k26Outer_ge_one_round
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.k28Loop_ge_one_round
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.k25Recv_ge_one_round
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.divTxBody_no_guardedStep
#axiomsClean VeriTile.Tests.TileScaleLoopBarrier.divElectBody_no_guardedStep

end VeriTile.Tests.TileScaleLoopBarrier
