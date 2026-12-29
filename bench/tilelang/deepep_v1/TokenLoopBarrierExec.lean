import VeriTile.TileLang.Scale.LoopBarrier
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.TokenLoopReceiverRound

/-! # Barrier-Extended Executor Reading & `#2916` `exec_*` Restatements (`#3031` F1)

UNSIGNED. Additive benchmark module (moved out of `tests/` per review F1-e) defining
`execBarrierReading` and `execBarrierFresh` over `Scale.LoopBarrier.GuardedStep`, proving
1-to-1 carry-over from `TokenLoopReceiverRound.execReading`, proving that divergent bodies admit
no barrier step on `execBarrierReading` itself, checking all five DeepEP token loops WITH their
`while` headers (`k25Outer`, `k26Outer`, `k28Loop`, `k25Recv`, `k26Recv`), and restating the
`#2916` `exec_*` theorems on `execBarrierReading` so they cover `N ≥ 1` rounds without editing
any of the four `TokenLoop*.lean` files or any frozen definition.

### Explicit deviations and boundaries (review F1-f, F1-g, F1-h, R2, R3, R6; see `DL-178`)
1. **`itestBarrier` fallback (F1-f):** when `ievalG` does not cover an operator inside a
   comparison (specifically `%` in K25 `DD:346` / K26 `DD:615`), `itestBarrier` falls back to
   `frameTest` on the comparison whereas `TokenLoopReceiverRound.itestG` returns `none`.
2. **`T.alloc_var("int32")` is relational (F1-f addressed):** `BarrierExecStep.allocVarStr` /
   `allocVarIdent` binds `(n, .integer z)` for **any** `z : Int` rather than pinning `0`, matching
   hardware uninitialized local variables.
3. **`BarrierGroupConfig` premises (`DL-178`, review R2, R3, R6):** `checkLoopBarriers` is a
   syntactic guard under the premises recorded in `DL-178` of `documents/LimitsRegister.md`:
   - `uniformScalars` must hold the same value across all threads in the barrier group on entry;
   - `groupUniformRegions` states that reads at group-uniform indices yield the same value across
     the group: read-only `is_token_in_rank` for K25/K26 sender loops (kernel write-set facts
     proved in `TokenLoopBarrierExec.k25_is_token_in_rank_read_only` and
     `TokenLoopReceiverRound.k26_is_token_in_rank_read_only`; K26 read-only invariance proved in
     `TokenLoopReceiverRound.k26_read_only_read` and `TokenLoopBarrierExec.k26_barrier_sender_keep`
     under `PreserveReadOnly V`) and broadcast `shared_channel_tail_idx` after `DD:461`/`DD:703`
     for K25/K26 receiver loops (which rests on thread 0's store being visible across the group
     after the named barrier — open item-5 cross-thread dependency); K28 (`DC:171`) requires
     `groupUniformRegions = []`.
   - `groupId` / `count` obligation (R6, R6b): under a group spec (`groupId = some gid`), 0-arg
     CTA-wide `T.sync_threads()` is refused (`ctaBarrierInGroupSpecRefusal`) and any 2-arg barrier
     whose id is not `.ident gid` (such as constant id `T.sync_threads(1, 96)`) is refused
     (`invalidBarrierIdRefusal`). `BarrierExecStep.sync2` checks `0 < count` and records
     `BarrierEvent.named id count`; every thread sharing `groupId` arriving at the barrier and
     `count` matching that group's thread count remain launch-level / `#1557` premises.
   - `body`-matching obligation (R6): `execBarrierReading ctx spec body K` checks `body`, while
     `TokenLoops.Run` takes the executed program `ss` separately; every caller MUST pass the
     executed loop as `body` (or use `RunBarrierChecked ctx spec K s ss s' ex`, which binds
     `body = ss` by construction).
4. **Memory at the barrier step (Option (a), owner list 86 item 1):**
   `BarrierExecStep.sync0`/`sync2` step memory to an arbitrary post-barrier `σ' : DistState` while
   preserving lexical bindings (`f.names`, `f.fixed`, `f.floats`) and appending `BarrierEvent.cta`
   or `BarrierEvent.named id count` (`0 < count`). `execBarrierReading` uses the unrestricted
   relation `fun _ _ => True`, while `execBarrierReadingWith ... (PreserveReadOnly V)` preserves
   only a designated read-only region `V` across barriers while all other cells remain arbitrary.
   Per-row value recovery under Option (a) (any row that cannot recover a memory read stays
   unsigned here and does not fall back to frozen-memory option (b)):
   - **K25 sender (`DD:332`/`DD:410`):** `execBarrier_k25_outer_progress` and
     `execBarrier_k25_to_rewritten` read only lexical scalars (`token_idx`, `token_end_idx`,
     `num_max_send_tokens`, `chunk_token_idx`, `send_warp_id_in_rank`, `num_warps_per_rank`,
     `responsible_rank`, `num_threads_per_rank`), preserved by `sync2` under unrestricted
     `fun _ _ => True`. For `is_token_in_rank[token_idx, responsible_rank]` (`DD:352`), the kernel
     write-set fact is proved by `k25_is_token_in_rank_read_only` (neither
     `DispatchPatched.programP1P2` nor `k25Outer` writes `is_token_in_rank`), justifying
     `PreserveReadOnly is_token_in_rank` for host read-only input `is_token_in_rank`. Payload and
     channel memory reads (`channel_head_idx`, `channel_tail_idx`, `x`, `x_scales`, `topk_idx`,
     `topk_weights`, `channel_x_buffers`) are not recovered here and stay unsigned.
   - **K26 sender (`DD:601`/`DD:652`):** `execBarrier_k26_outer_progress` and
     `execBarrier_k26_to_rewritten` read only lexical scalars under unrestricted `fun _ _ => True`.
     `execBarrier_k26_uniform_rounds_proved` recovers `is_token_in_rank[token_idx, responsible_rank]`
     (`DD:621`) explicitly via `PreserveReadOnly V` (justified by the kernel write-set lemma
     `TokenLoopReceiverRound.k26_is_token_in_rank_read_only`, and preserved by
     `K26BarrierSenderInv V σ₀`, `k26_barrier_sender_keep`, `k26_read_only_read`) while leaving all
     other memory cells arbitrary. `send_head`, channel counters, and payload buffers are not
     recovered here and stay unsigned.
   - **K28 sender (`DC:171`/`DC:216`):** `execBarrier_k28_progress` and
     `execBarrier_k28_to_rewritten` read only lexical scalars (`token_idx`, `token_end_idx`,
     `num_max_send_tokens`, `num_round_tokens`, `current_channel_tail_idx`, `send_rank_id`,
     `threads_per_rank`) under unrestricted `fun _ _ => True` (`groupUniformRegions = []`). Channel
     and payload memory reads are not recovered here and stay unsigned.
   - **K25/K26 receiver (`DD:451`/`DD:461`/`DD:509`, `DD:693`/`DD:703`/`DD:738`):**
     `execBarrier_k25_recv_progress` holds under unrestricted `fun _ _ => True` only because `hread`
     and `hpub_1557_row12` supply the post-barrier scalar value `tailN` explicitly as hypotheses.
     The memory read `shared_channel_tail_idx[responsible_rank]` (written by thread 0 before
     `DD:461`/`DD:703`) cannot be recovered by any single-thread read-only invariant under Option
     (a) without `#1557` cross-thread barrier visibility, so receiver memory-read recovery stays
     unsigned (no fallback to option (b)). -/

namespace VeriTile.Bench.TileScaleDeepEPV1.TokenLoopBarrierExec

open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec
open VeriTile.TileLang.Scale.LoopBarrier
open VeriTile.Bench.TileScaleDeepEPV1.TokenLoops

/-! ## 1. Guarded `execBarrierReading` & `execBarrierFresh` -/

/-- State carried by `execBarrierReading`: `(Expr.Frame × List BarrierEvent) × (Name → Int)`. -/
abbrev BarrierState := (Expr.Frame × List BarrierEvent) × (Name → Int)

/-- A guarded leaf step on `(Expr.Frame × List BarrierEvent)` via `LoopBarrier.GuardedStep`
(requiring `checkLoopBarriers spec body = .ok ()` directly on every leaf!) obeying the scalar
laws of `TokenLoopReceiverRound.LawStep`. -/
def BarrierLawStep (ctx : Exec.Context) (spec : BarrierGroupConfig) (body : List Statement)
    (fr : Expr.Frame × List BarrierEvent) (st : Statement)
    (fr' : Expr.Frame × List BarrierEvent) : Prop :=
  GuardedStep ctx spec body st fr fr' ∧
  (∀ x, x ∉ writes st → ival fr'.1 x = ival fr.1 x) ∧
  (∀ x v i, st = .assign (.variable x) v → ievalG (ival fr.1) v = some i → ival fr'.1 x = i) ∧
  (∀ x v i, st = .update (.variable x) .add v → ievalG (ival fr.1) v = some i →
    ival fr'.1 x = ival fr.1 x + i) ∧
  (∀ x v i, st = .update (.variable x) .sub v → ievalG (ival fr.1) v = some i →
    ival fr'.1 x = ival fr.1 x - i)

/-- Every unconditional `T.sync_threads()` is a `BarrierLawStep` appending `BarrierEvent.cta` and
stepping memory to an arbitrary post-barrier state `σ'` (Option (a)). -/
theorem sync_threads_0_barrierLawStep (ctx : Exec.Context) (spec : BarrierGroupConfig)
    (body : List Statement) (hok : checkLoopBarriers spec body = .ok ())
    (f : Expr.Frame) (tr : List BarrierEvent) (σ' : DistState := f.memory) :
    BarrierLawStep ctx spec body (f, tr) (.invoke `T.sync_threads [])
      ({ f with memory := σ' }, tr ++ [.cta]) := by
  refine ⟨⟨hok, .sync0 f tr σ'⟩, fun _ _ => rfl, ?_, ?_, ?_⟩
  · intro _ _ _ h; cases h
  · intro _ _ _ h; cases h
  · intro _ _ _ h; cases h

/-- Every unconditional named group barrier `T.sync_threads(idV, cntV)` in `.tileScale` mode
(whose `idV` and `cntV` evaluate to `id` and `cnt > 0`) is a `BarrierLawStep` appending
`BarrierEvent.named id cnt` and stepping memory to an arbitrary post-barrier state `σ'` (Option (a)). -/
theorem sync_threads_2_barrierLawStep (ctx : Exec.Context) (spec : BarrierGroupConfig)
    (body : List Statement) (hok : checkLoopBarriers spec body = .ok ())
    (hmode : ctx.mode = .tileScale)
    (f : Expr.Frame) (tr : List BarrierEvent) (idV cntV : Value) (id cnt : Int)
    (hid : Expr.eval f idV = .ok (.integer id))
    (hcnt : Expr.eval f cntV = .ok (.integer cnt)) (hpos : 0 < cnt)
    (σ' : DistState := f.memory) :
    BarrierLawStep ctx spec body (f, tr) (.invoke `T.sync_threads [.pos idV, .pos cntV])
      ({ f with memory := σ' }, tr ++ [.named id cnt]) := by
  refine ⟨⟨hok, .sync2 f tr idV cntV id cnt σ' hmode hid hcnt hpos⟩, fun _ _ => rfl, ?_, ?_, ?_⟩
  · intro _ _ _ h; cases h
  · intro _ _ _ h; cases h
  · intro _ _ _ h; cases h

/-- Relational `n = T.alloc_var("int32")` leaf step: binds **any** `z : Int` when `n ∉ f.fixed`. -/
theorem alloc_var_str_barrierLawStep (ctx : Exec.Context) (spec : BarrierGroupConfig)
    (body : List Statement) (hok : checkLoopBarriers spec body = .ok ())
    (f : Expr.Frame) (tr : List BarrierEvent) (n : Name) (z : Int)
    (hfix : f.fixed.contains n = Bool.false) :
    BarrierLawStep ctx spec body (f, tr)
      (.assign (.variable n) (.call `T.alloc_var [.pos (.string "int32")]))
      ({ f with names := (n, .integer z) :: f.names }, tr) := by
  refine ⟨⟨hok, .allocVarStr f tr n z hfix⟩, ?_, ?_, ?_, ?_⟩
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

/-- Every `TokenLoopReceiverRound.LawStep` on a non-sync, non-`alloc_var` statement lifts directly
to a `BarrierLawStep` preserving `tr` whenever `checkLoopBarriers spec body = .ok ()`. -/
theorem barrierLawStep_of_lawStep (ctx : Exec.Context) (spec : BarrierGroupConfig)
    (body : List Statement) (hok : checkLoopBarriers spec body = .ok ())
    {f f' : Expr.Frame} {tr : List BarrierEvent} {st : Statement}
    (hns : isSyncThreads st = Bool.false) (hna : isScalarAllocVar st = Bool.false)
    (hl : LawStep ctx f st f') :
    BarrierLawStep ctx spec body (f, tr) st (f', tr) :=
  ⟨⟨hok, .exec f f' tr st hns hna hl.1⟩, hl.2⟩

/-- Scalar view on `BarrierState`. -/
def valPB (K : List Name) (s : BarrierState) (x : Name) : Int :=
  if x ∈ K then s.2 x else ival s.1.1 x

/-- Guarded leaves on `BarrierState` with barrier memory relation `memRel`: `step` carries
`BarrierLawStep` (`GuardedStep`), so any divergent body (`checkLoopBarriers spec body = .error _`)
admits NO `step` transition on the reading itself, and at every `T.sync_threads` step memory may
transition arbitrarily subject to `memRel` (`fun _ _ => True` in `BarrierExecLeaf`). -/
inductive BarrierExecLeafWith (ctx : Exec.Context) (spec : BarrierGroupConfig)
    (body : List Statement) (K : List Name) (memRel : DistState → DistState → Prop) :
    BarrierState → Statement → BarrierState → Prop
  | ownSet {fr : Expr.Frame × List BarrierEvent} {c : Name → Int} {y : Name} {v : Value} {i : Int} :
      y ∈ K → ievalG (valPB K (fr, c)) v = some i →
      BarrierExecLeafWith ctx spec body K memRel (fr, c) (.assign (.variable y) v) (fr, Function.update c y i)
  | ownInc {fr : Expr.Frame × List BarrierEvent} {c : Name → Int} {y : Name} :
      y ∈ K → BarrierExecLeafWith ctx spec body K memRel (fr, c) (.update (.variable y) .add (.integer 1))
        (fr, Function.update c y (c y + 1))
  | step {fr fr' : Expr.Frame × List BarrierEvent} {c : Name → Int} {st : Statement} :
      Free K [st] → BarrierLawStep ctx spec body fr st fr' →
      (isSyncThreads st = Bool.true → memRel fr.1.memory fr'.1.memory) →
      BarrierExecLeafWith ctx spec body K memRel (fr, c) st (fr', c)

abbrev BarrierExecLeaf (ctx : Exec.Context) (spec : BarrierGroupConfig)
    (body : List Statement) (K : List Name) :=
  BarrierExecLeafWith ctx spec body K (fun _ _ => True)

private theorem valPB_off {K : List Name} {s : BarrierState} {x : Name} (hx : x ∉ K) :
    valPB K s x = ival s.1.1 x := by
  simp [valPB, hx]

private theorem eval_offB {K : List Name} {s : BarrierState} {v : Value}
    (h : ∀ y ∈ Params.valueRefs v, y ∉ K) : ievalG (valPB K s) v = ievalG (ival s.1.1) v :=
  ievalG_congr _ _ v fun y hy => valPB_off (h y hy)

/-- Condition evaluator extending `TokenLoopReceiverRound.itestG`: falls back to `fb` (`frameTest`)
when `ievalG` does not cover an operator inside a comparison (such as `%` in K25 `DD:346` / K26
`DD:615`). Preserves every `RecvReading` comparison law. -/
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

private theorem itestBarrier_of_itestG (v : Name → Int) (fb : Value → Option Bool) (c : Value)
    (b : Bool) (h : itestG v fb c = some b) : itestBarrier v fb c = some b := by
  match c with
  | .binary .lt a b' | .binary .eq a b' | .binary .ne a b' | .binary .gt a b' =>
    simp only [itestG] at h
    cases ha : ievalG v a <;> cases hb : ievalG v b' <;> simp [ha, hb] at h
    simp [itestBarrier, ha, hb, h]
  | .binary .and p q =>
    simp only [itestG, Option.bind] at h
    cases hp : itestG v fb p with
    | none => simp [hp] at h
    | some bp =>
      cases hq : itestG v fb q with
      | none => simp [hp, hq] at h
      | some bq =>
        simp only [hp, hq, Option.map_some, Option.some.injEq] at h
        have hp' := itestBarrier_of_itestG v fb p bp hp
        have hq' := itestBarrier_of_itestG v fb q bq hq
        simp [itestBarrier, Bind.bind, Option.bind, Pure.pure, hp', hq', h]
  | .ident _ | .integer _ | .decimal _ | .string _ | .boolean _ | .tuple _ | .list _
  | .index _ _ | .neg _ | .not _ | .conditional _ _ _ | .call _ _ | .layout _ _ _ | .layoutMap _ _
  | .binary .add _ _ | .binary .sub _ _ | .binary .mul _ _ | .binary .div _ _ | .binary .floorDiv _ _
  | .binary .mod _ _ | .binary .pow _ _ | .binary .le _ _ | .binary .ge _ _ | .binary .or _ _
  | .binary .xor _ _ =>
    simpa [itestG, itestBarrier] using h

/-- Guarded `RecvReading` over `LoopBarrier.GuardedStep` parameterized by a post-barrier memory
relation `memRel`. Under full Option (a) (`execBarrierReading`), `memRel := fun _ _ => True` so
memory may change arbitrarily at every barrier. Callers must pass the executed loop as `body` (see
`RunBarrierChecked` and `DL-178`). -/
def execBarrierReadingWith (ctx : Exec.Context) (spec : BarrierGroupConfig) (body : List Statement)
    (K : List Name) (memRel : DistState → DistState → Prop) : RecvReading BarrierState where
  val := valPB K
  eval s := ievalG (valPB K s)
  leaf := BarrierExecLeafWith ctx spec body K memRel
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
    | step _ hs _ => by_cases hk : x ∈ K <;> simp [valPB, hk, hs.2.1 x hx]
  assign s s' x v i hl hv := by
    cases hl with
    | ownSet hy hv' => rw [hv] at hv'; cases hv'; simp [valPB, hy]
    | @step fr fr' c _ hf hs _ =>
      obtain ⟨hx, hfv⟩ := free_assign hf
      rw [valPB_off hx]
      exact hs.2.2.1 x v i rfl (by rw [← eval_offB (s := (_, c)) hfv]; exact hv)
  add s s' x v i hl hv := by
    cases hl with
    | ownInc hy =>
      simp only [ievalG, Option.some.injEq] at hv; subst hv; simp [valPB, hy]
    | @step fr fr' c _ hf hs _ =>
      obtain ⟨hx, hfv⟩ := free_update hf
      rw [valPB_off hx, valPB_off hx]
      exact hs.2.2.2.1 x v i rfl (by rw [← eval_offB (s := (_, c)) hfv]; exact hv)
  sub s s' x v i hl hv := by
    cases hl with
    | @step fr fr' c _ hf hs _ =>
      obtain ⟨hx, hfv⟩ := free_update hf
      rw [valPB_off hx, valPB_off hx]
      exact hs.2.2.2.2 x v i rfl (by rw [← eval_offB (s := (_, c)) hfv]; exact hv)
  test_eq _ _ _ _ _ _ ha hb := by simp [itestBarrier, ha, hb, eq_comm]
  test_ne _ _ _ _ _ _ ha hb := by simp [itestBarrier, ha, hb, eq_comm]
  test_gt _ _ _ _ _ _ ha hb := by simp [itestBarrier, ha, hb, eq_comm]

/-- **`execBarrierReading ctx spec body K`**: guarded `RecvReading` over `LoopBarrier.GuardedStep`
with unrestricted Option (a) post-barrier memory (`memRel := fun _ _ => True`). Any body failing
`checkLoopBarriers spec body` admits zero `BarrierExecLeaf.step` transitions on this reading itself.
Callers must pass the executed loop as `body` (see `RunBarrierChecked` and `DL-178`). -/
abbrev execBarrierReading (ctx : Exec.Context) (spec : BarrierGroupConfig) (body : List Statement)
    (K : List Name) : RecvReading BarrierState :=
  execBarrierReadingWith ctx spec body K (fun _ _ => True)

/-- `FreshNames` witness for `execBarrierReadingWith` (matching `TokenLoopReceiverRound.execFresh`). -/
def execBarrierFreshWith (ctx : Exec.Context) (spec : BarrierGroupConfig) (body : List Statement)
    (K : List Name) (memRel : DistState → DistState → Prop) :
    FreshNames (execBarrierReadingWith ctx spec body K memRel).toReading K where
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
    | step hf' hs hmem => exact ⟨_, BarrierExecLeafWith.step hf' hs hmem, rfl⟩
  test_sim {s t c b} h hc ht := by
    show itestBarrier (valPB K t) (frameTest t.1.1) c = some b
    have : itestBarrier (valPB K s) (frameTest s.1.1) c = some b := ht
    rw [← h, ← this]
    exact itestBarrier_congr _ _ _ c fun y hy => by
      rw [valPB_off (fun hk => hc y hk hy), valPB_off (fun hk => hc y hk hy), h]
  set_own {s s' y v} hl hy := by
    cases hl with
    | ownSet _ _ => rfl
    | step hf _ _ => exact absurd hy (free_assign hf).1
  inc_own {s s' y} hl hy := by
    cases hl with
    | ownInc _ => rfl
    | step hf _ _ => exact absurd hy (free_update hf).1
  set_total s y v i hy hv := by obtain ⟨fr, c⟩ := s; exact ⟨_, BarrierExecLeafWith.ownSet hy hv⟩
  inc_total s y hy := by obtain ⟨fr, c⟩ := s; exact ⟨_, BarrierExecLeafWith.ownInc hy⟩

/-- `FreshNames` witness for `execBarrierReading` (unrestricted Option (a)). -/
abbrev execBarrierFresh (ctx : Exec.Context) (spec : BarrierGroupConfig) (body : List Statement)
    (K : List Name) : FreshNames (execBarrierReading ctx spec body K).toReading K :=
  execBarrierFreshWith ctx spec body K (fun _ _ => True)

/-- `Run` wrapper binding `body = ss` by construction so the executed program is always the exact
statement list checked by `checkLoopBarriers spec ss` (review R6). -/
def RunBarrierChecked (ctx : Exec.Context) (spec : BarrierGroupConfig) (K : List Name)
    (s : BarrierState) (ss : List Statement) (s' : BarrierState) (ex : Exit) : Prop :=
  Run (execBarrierReading ctx spec ss K).toReading s ss s' ex

/-- Any `Run` at `K = []` lifts verbatim to any fresh ghost-name list `K` satisfying `Free K ss`
under any barrier memory relation `memRel`. -/
theorem run_lift_fresh_K_with (ctx : Exec.Context) (spec : BarrierGroupConfig)
    (body : List Statement) (K : List Name) (memRel : DistState → DistState → Prop) :
    ∀ {ss : List Statement} {s s' : BarrierState} {ex : Exit},
      Free K ss →
      Run (execBarrierReadingWith ctx spec body [] memRel).toReading s ss s' ex →
      Run (execBarrierReadingWith ctx spec body K memRel).toReading s ss s' ex := by
  have hTest : ∀ (u : BarrierState) (c : Value) (b : Bool),
      FreeV K c →
      (execBarrierReadingWith ctx spec body [] memRel).toReading.test u c b →
      (execBarrierReadingWith ctx spec body K memRel).toReading.test u c b := by
    intro u c b hfc ht
    show itestBarrier (valPB K u) (frameTest u.1.1) c = some b
    have ht' : itestBarrier (valPB [] u) (frameTest u.1.1) c = some b := ht
    rw [← ht']
    exact itestBarrier_congr (valPB K u) (valPB [] u) (frameTest u.1.1) c fun y hy => by
      rw [valPB_off (fun hk => hfc y hk hy), valPB_off (by simp)]
  intro ss s s' ex hFree hRun
  induction hRun with
  | nil u => exact Run.nil u
  | @leaf u u₁ u' st ss e hp hl _ ih =>
    have hfst : Free K [st] := fun k hk hmem => hFree k hk (by simp [stmtsRefs] at hmem ⊢; exact Or.inl hmem)
    have hfss : Free K ss := fun k hk hmem => hFree k hk (by simp [stmtsRefs]; exact Or.inr hmem)
    refine Run.leaf hp ?_ (ih hfss)
    cases hl with
    | ownSet hy _ => exact nomatch hy
    | ownInc hy => exact nomatch hy
    | step _ hlaw hmem => exact BarrierExecLeafWith.step hfst hlaw hmem
  | @branch u u₁ u' c yes no ss e b ht _ _ ih1 ih2 =>
    have hfc : FreeV K c := fun k hk hmem => hFree k hk (by simp [stmtsRefs, stmtRefs, hmem])
    have hfy : Free K yes := fun k hk hmem => hFree k hk (by simp [stmtsRefs, stmtRefs, hmem])
    have hfn : Free K no := fun k hk hmem => hFree k hk (by simp [stmtsRefs, stmtRefs, hmem])
    have hfss : Free K ss := fun k hk hmem => hFree k hk (by simp [stmtsRefs, hmem])
    exact Run.branch b (hTest u c b hfc ht) (ih1 (by cases b <;> assumption)) (ih2 hfss)
  | @branchJump u u' c yes no ss e b ht _ hne ih =>
    have hfc : FreeV K c := fun k hk hmem => hFree k hk (by simp [stmtsRefs, stmtRefs, hmem])
    have hfy : Free K yes := fun k hk hmem => hFree k hk (by simp [stmtsRefs, stmtRefs, hmem])
    have hfn : Free K no := fun k hk hmem => hFree k hk (by simp [stmtsRefs, stmtRefs, hmem])
    exact Run.branchJump b (hTest u c b hfc ht) (ih (by cases b <;> assumption)) hne
  | cont => exact Run.cont
  | brk => exact Run.brk
  | @whileDone u u' c b ss e ht _ ih =>
    have hfc : FreeV K c := fun k hk hmem => hFree k hk (by simp [stmtsRefs, stmtRefs, hmem])
    have hfss : Free K ss := fun k hk hmem => hFree k hk (by simp [stmtsRefs, hmem])
    exact Run.whileDone (hTest u c Bool.false hfc ht) (ih hfss)
  | @whileRound u u₁ u' c b ss e e₁ ht _ hne _ ih1 ih2 =>
    have hfc : FreeV K c := fun k hk hmem => hFree k hk (by simp [stmtsRefs, stmtRefs, hmem])
    have hfb : Free K b := fun k hk hmem => hFree k hk (by simp [stmtsRefs, stmtRefs, hmem])
    exact Run.whileRound (hTest u c Bool.true hfc ht) (ih1 hfb) hne (ih2 hFree)
  | @whileBreak u u₁ u' c b ss e ht _ _ ih1 ih2 =>
    have hfc : FreeV K c := fun k hk hmem => hFree k hk (by simp [stmtsRefs, stmtRefs, hmem])
    have hfb : Free K b := fun k hk hmem => hFree k hk (by simp [stmtsRefs, stmtRefs, hmem])
    have hfss : Free K ss := fun k hk hmem => hFree k hk (by simp [stmtsRefs, hmem])
    exact Run.whileBreak (hTest u c Bool.true hfc ht) (ih1 hfb) (ih2 hfss)

/-- Specialization of `run_lift_fresh_K_with` to unrestricted `execBarrierReading` (review R4). -/
theorem run_lift_fresh_K (ctx : Exec.Context) (spec : BarrierGroupConfig)
    (body : List Statement) (K : List Name)
    {ss : List Statement} {s s' : BarrierState} {ex : Exit}
    (hFree : Free K ss)
    (hRun : Run (execBarrierReading ctx spec body []).toReading s ss s' ex) :
    Run (execBarrierReading ctx spec body K).toReading s ss s' ex :=
  run_lift_fresh_K_with ctx spec body K (fun _ _ => True) hFree hRun

/-! ## 2. Refusal on `execBarrierReading` Itself (Item 2 / F1-a, F1-b) & Carry-Over from `execReading` (Item 1) -/

/-- When `checkLoopBarriers spec body = .error e`, `execBarrierReading ctx spec body K` admits NO
`BarrierExecLeaf.step` leaf transition (so no `T.sync_threads` statement can ever step on the
reading itself!). -/
theorem divergent_body_no_barrier_leaf (ctx : Exec.Context) (spec : BarrierGroupConfig)
    (body : List Statement) (K : List Name) (e : String)
    (herr : checkLoopBarriers spec body = .error e)
    (s s' : BarrierState) (args : List Argument) :
    ¬ (execBarrierReading ctx spec body K).leaf s (.invoke `T.sync_threads args) s' := by
  intro hl
  cases hl with
  | step _ hs _ => exact no_guardedStep_of_divergent ctx spec body e herr _ _ _ hs.1

/-- Stronger reading-level refusal: for any divergent body (`checkLoopBarriers spec body = .error e`),
there is NO `Run` of `[.invoke `T.sync_threads args]` on `execBarrierReading ctx spec body K`. -/
theorem divergent_body_no_sync_run (ctx : Exec.Context) (spec : BarrierGroupConfig)
    (body : List Statement) (K : List Name) (e : String)
    (herr : checkLoopBarriers spec body = .error e)
    (s s' : BarrierState) (args : List Argument) (ex : Exit) :
    ¬ Run (execBarrierReading ctx spec body K).toReading s [.invoke `T.sync_threads args] s' ex := by
  intro hrun
  cases hrun with
  | leaf _ hl _ => exact divergent_body_no_barrier_leaf ctx spec body K e herr _ _ args hl

/-- Helper: `Exec.execStmt` refuses `T.sync_threads` (0-arg or 2-arg) because `T.sync_threads` is
unlisted in both `tileSignature?` and `tileSignatureAt`. -/
private theorem execStmt_not_syncThreads (ctx : Exec.Context) {f f' : Expr.Frame} {st : Statement}
    (h : Exec.execStmt ctx f st = .ok f') : isSyncThreads st = Bool.false := by
  cases st with
  | invoke m args =>
    by_cases hm : m = `T.sync_threads
    · subst hm
      exact absurd h (exec_invoke_refused ctx f f' `T.sync_threads args rfl rfl)
    · cases args <;> simp [isSyncThreads, hm]
  | _ => rfl

/-- Helper: `Exec.execStmt` refuses unallocated `n = T.alloc_var("int32")` unless `n ∈ ctx.allocs`;
in general, any `TokenLoopReceiverRound.ExecLeaf` whose statement is not an `alloc_var` lifts
directly to `BarrierExecLeaf` preserving the barrier trace `tr`. -/
theorem execReading_run_to_barrier (ctx : Exec.Context) (spec : BarrierGroupConfig)
    (body : List Statement) (K : List Name) (hok : checkLoopBarriers spec body = .ok ())
    (tr : List BarrierEvent)
    (hNoAllocVar : ∀ s st s', ExecLeaf ctx K s st s' → isScalarAllocVar st = Bool.false) :
    ∀ {ss : List Statement} {s s' : Expr.Frame × (Name → Int)} {ex : Exit},
      Run (execReading ctx K).toReading s ss s' ex →
      Run (execBarrierReading ctx spec body K).toReading ((s.1, tr), s.2) ss ((s'.1, tr), s'.2) ex := by
  have hValEq : ∀ (u : Expr.Frame × (Name → Int)),
      valPB K ((u.1, tr), u.2) = valP K u := fun u => by
    funext x; unfold valPB valP; rfl
  have hTest : ∀ (u : Expr.Frame × (Name → Int)) (c : Value) (b : Bool),
      (execReading ctx K).toReading.test u c b →
      (execBarrierReading ctx spec body K).toReading.test ((u.1, tr), u.2) c b := by
    intro u c b ht
    simpa [RecvReading.toReading, execReading, execBarrierReading, hValEq] using
      itestBarrier_of_itestG _ _ _ _ ht
  intro ss s s' ex hRun
  induction hRun with
  | nil u => exact Run.nil ((u.1, tr), u.2)
  | @leaf u u₁ u' st ss e hp hl _ ih =>
    refine Run.leaf hp ?_ ih
    have hna := hNoAllocVar u st u₁ hl
    cases hl with
    | ownSet hy hv => exact BarrierExecLeafWith.ownSet hy (by rwa [hValEq])
    | ownInc hy => exact BarrierExecLeafWith.ownInc hy
    | step hf hlaw =>
      have hns := execStmt_not_syncThreads ctx hlaw.1
      exact BarrierExecLeafWith.step hf (barrierLawStep_of_lawStep ctx spec body hok hns hna hlaw) (fun _ => trivial)
  | @branch u u₁ u' c yes no ss e b ht _ _ ih1 ih2 =>
    exact Run.branch b (hTest u c b ht) ih1 ih2
  | @branchJump u u' c yes no ss e b ht _ hne ih =>
    exact Run.branchJump b (hTest u c b ht) ih hne
  | cont => exact Run.cont
  | brk => exact Run.brk
  | @whileDone u u' c b ss e ht _ ih =>
    exact Run.whileDone (hTest u c Bool.false ht) ih
  | @whileRound u u₁ u' c b ss e e₁ ht _ hne _ ih1 ih2 =>
    exact Run.whileRound (hTest u c Bool.true ht) ih1 hne ih2
  | @whileBreak u u₁ u' c b ss e ht _ _ ih1 ih2 =>
    exact Run.whileBreak (hTest u c Bool.true ht) ih1 ih2

/-! ## 3. Whole-Loop Checks WITH `while` Headers for All Five DeepEP Token Loops (Item 3 / F1-c) -/

/-- Fixed barrier-group spec for K25 (`DD:332`/`DD:410`) and K26 (`DD:601`/`DD:652`) sender loops:
named group barrier id `responsible_rank`, arrive count `num_threads_per_rank`, read-only group
region `is_token_in_rank`. -/
def k25SenderConfig : BarrierGroupConfig where
  uniformScalars := [`token_idx, `token_end_idx, `num_max_send_tokens, `num_threads_per_rank, `responsible_rank]
  groupId := some `responsible_rank
  groupUniformRegions := [`is_token_in_rank]

/-- Fixed barrier-group spec for K28 (`DC:171`/`DC:216`) sender loop: named group barrier id
`send_rank_id`, arrive count `threads_per_rank`, ZERO group-uniform memory regions needed! -/
def k28SenderConfig : BarrierGroupConfig where
  uniformScalars := [`token_idx, `token_end_idx, `num_max_send_tokens, `threads_per_rank, `send_rank_id]
  groupId := some `send_rank_id
  groupUniformRegions := []

/-- Fixed barrier-group spec for K25 (`DD:451`/`DD:461`/`DD:509`) and K26
(`DD:693`/`DD:703`/`DD:738`) receiver loops: named group barrier id `responsible_rank`, arrive
count `num_threads_per_rank`, broadcast group region `shared_channel_tail_idx`. -/
def k25RecvConfig : BarrierGroupConfig where
  uniformScalars := [`num_tokens_to_recv, `cached_channel_head_idx, `num_threads_per_rank, `responsible_rank]
  groupId := some `responsible_rank
  groupUniformRegions := [`shared_channel_tail_idx]

/-- All five DeepEP token loops pass `checkLoopBarriers` **together with their `while` headers**! -/
theorem k25Outer_while_checkLoopBarriers :
    checkLoopBarriers k25SenderConfig [.whileLoop outerC k25Outer] = .ok () := by decide +kernel
theorem k26Outer_while_checkLoopBarriers :
    checkLoopBarriers k25SenderConfig [.whileLoop outerC k26Outer] = .ok () := by decide +kernel
theorem k28Loop_while_checkLoopBarriers :
    checkLoopBarriers k28SenderConfig [.whileLoop outerC k28Loop] = .ok () := by decide +kernel
theorem k25Recv_while_checkLoopBarriers :
    checkLoopBarriers k25RecvConfig [.whileLoop recvC k25Recv] = .ok () := by decide +kernel
theorem k26Recv_while_checkLoopBarriers :
    checkLoopBarriers k25RecvConfig [.whileLoop recvC k26Recv] = .ok () := by decide +kernel

/-- Without `is_token_in_rank` in `groupUniformRegions`, the whole `while` loop `[.whileLoop outerC k25Outer]`
is refused RED (proving the checker genuinely enforces trip-count uniformity on the `while` header!). -/
theorem k25Outer_while_without_region_refused :
    checkLoopBarriers { k25SenderConfig with groupUniformRegions := [] }
      [.whileLoop outerC k25Outer] = .error divergentBarrierRefusal := by decide +kernel

/-! ## 4. `#2916` `exec_*` Theorems Restated on `execBarrierReading` (Item 1, Covering `N ≥ 1` Rounds)

All theorems below execute under `execBarrierReading`, whose syntactic `checkLoopBarriers` gate
relies on the group-uniformity and named-barrier premises declared in `DL-178` of
`documents/LimitsRegister.md`. -/

/-- K25 outer progress (`DD:332`) on `execBarrierReading` (covers `N ≥ 1` rounds; syntactic guard
under `DL-178`). -/
theorem execBarrier_k25_outer_progress (ctx : Exec.Context) (K : List Name) :
    Advances (execBarrierReading ctx k25SenderConfig [.whileLoop outerC k25Outer] K).toReading
      (SendChunk (execBarrierReading ctx k25SenderConfig [.whileLoop outerC k25Outer] K).toReading)
      outerC k25Outer `token_idx `token_end_idx :=
  k25_outer_progress _

/-- K26 outer progress (`DD:601`) on `execBarrierReading` (covers `N ≥ 1` rounds!). -/
theorem execBarrier_k26_outer_progress (ctx : Exec.Context) (K : List Name) :
    Advances (execBarrierReading ctx k25SenderConfig [.whileLoop outerC k26Outer] K).toReading
      (SendChunk (execBarrierReading ctx k25SenderConfig [.whileLoop outerC k26Outer] K).toReading)
      outerC k26Outer `token_idx `token_end_idx :=
  k26_outer_progress _

/-- K28 sender loop progress (`DC:171`) on `execBarrierReading` (covers `N ≥ 1` rounds!). -/
theorem execBarrier_k28_progress (ctx : Exec.Context) (K : List Name) :
    Advances (execBarrierReading ctx k28SenderConfig [.whileLoop outerC k28Loop] K).toReading
      (SendChunk (execBarrierReading ctx k28SenderConfig [.whileLoop outerC k28Loop] K).toReading)
      outerC k28Loop `token_idx `token_end_idx :=
  k28_progress _

/-- K25 rewrite (`DD:332`) on `execBarrierReading` (covers `N ≥ 1` rounds!). -/
theorem execBarrier_k25_to_rewritten (ctx : Exec.Context) {s s' : BarrierState}
    (hM : SendChunk (execBarrierReading ctx k25SenderConfig [.whileLoop outerC k25Outer] k25Fresh).toReading s)
    (h : Run (execBarrierReading ctx k25SenderConfig [.whileLoop outerC k25Outer] k25Fresh).toReading
      s [.whileLoop outerC k25Outer] s' .normal) :
    ∃ u', Run (execBarrierReading ctx k25SenderConfig [.whileLoop outerC k25Outer] k25Fresh).toReading
      s k25Rewritten u' .normal ∧ s'.1 = u'.1 :=
  k25_to_rewritten (execBarrierFresh ctx k25SenderConfig [.whileLoop outerC k25Outer] k25Fresh) hM h

/-- K26 rewrite (`DD:601`) on `execBarrierReading` (covers `N ≥ 1` rounds!). -/
theorem execBarrier_k26_to_rewritten (ctx : Exec.Context) {s s' : BarrierState}
    (hM : SendChunk (execBarrierReading ctx k25SenderConfig [.whileLoop outerC k26Outer] k26Fresh).toReading s)
    (h : Run (execBarrierReading ctx k25SenderConfig [.whileLoop outerC k26Outer] k26Fresh).toReading
      s [.whileLoop outerC k26Outer] s' .normal) :
    ∃ u', Run (execBarrierReading ctx k25SenderConfig [.whileLoop outerC k26Outer] k26Fresh).toReading
      s k26Rewritten u' .normal ∧ s'.1 = u'.1 :=
  k26_to_rewritten (execBarrierFresh ctx k25SenderConfig [.whileLoop outerC k26Outer] k26Fresh) hM h

/-- K28 rewrite (`DC:171`) on `execBarrierReading` (covers `N ≥ 1` rounds!). -/
theorem execBarrier_k28_to_rewritten (ctx : Exec.Context) {s s' : BarrierState}
    (hM : SendChunk (execBarrierReading ctx k28SenderConfig [.whileLoop outerC k28Loop] k28Fresh).toReading s)
    (h : Run (execBarrierReading ctx k28SenderConfig [.whileLoop outerC k28Loop] k28Fresh).toReading
      s [.whileLoop outerC k28Loop] s' .normal) :
    ∃ u', Run (execBarrierReading ctx k28SenderConfig [.whileLoop outerC k28Loop] k28Fresh).toReading
      s k28Rewritten u' .normal ∧ s'.1 = u'.1 :=
  k28_to_rewritten (execBarrierFresh ctx k28SenderConfig [.whileLoop outerC k28Loop] k28Fresh) hM h

/-- `K26SenderInv` lifted to `BarrierState` (identical predicate on `s.1.1` and `s.2`). -/
def K26BarrierSenderInv (V : Expr.Region) (σ₀ : DistState) (s : BarrierState) : Prop :=
  K26SenderInv V σ₀ (s.1.1, s.2)

/-- Read-only input barrier relation for Option (a): arbitrary peer writes across a barrier may
change every other cell (such as `shared_channel_tail_idx`), while the read-only input tensor `V`
(`is_token_in_rank`) stays unchanged across the barrier. -/
def PreserveReadOnly (V : Expr.Region) (σ σ' : DistState) : Prop :=
  ∀ p : Addr, p.space = V.base.space → p.region = V.base.region → σ'.cell p = σ.cell p

/-- **Footprint lemma (K25, review M1):** no statement of `dispatch_main`
(`DispatchPatched.programP1P2`) writes `is_token_in_rank` or passes it to a call, and neither does
any leaf of `k25Outer`. Together with `TokenLoopReceiverRound.k26_is_token_in_rank_read_only` for
K26, this gives the kernel write-set fact justifying `PreserveReadOnly` on `is_token_in_rank`. -/
theorem k25_is_token_in_rank_read_only :
    (leavesL (primBody VeriTile.Bench.References.DispatchPatched.programP1P2)).all
      (noWriteTo `is_token_in_rank) = Bool.true ∧
    (rleavesL k25Outer).all (noWriteTo `is_token_in_rank) = Bool.true := by decide +kernel

/-- In `k26Outer` under Option (a) (`PreserveReadOnly V` at barriers, all other cells arbitrary),
`K26BarrierSenderInv V σ₀` is preserved by every leaf step! -/
theorem k26_barrier_sender_keep (ctx : Exec.Context) (K : List Name) (V : Expr.Region)
    (σ₀ : DistState) :
    ∀ s st s', k26LeafOk st = Bool.true →
      (execBarrierReadingWith ctx k25SenderConfig [.whileLoop outerC k26Outer] K (PreserveReadOnly V)).leaf s st s' →
      K26BarrierSenderInv V σ₀ s → K26BarrierSenderInv V σ₀ s' := by
  intro s st s' hok hl hinv
  cases hl with
  | ownSet hy _ =>
    exact hinv
  | ownInc hy =>
    exact hinv
  | @step fr fr' c _ hf hlaw hmem =>
    rcases fr with ⟨f, tr⟩
    rcases fr' with ⟨f', tr'⟩
    have hstep := hlaw.1.2
    cases hstep with
    | sync0 _ σ' =>
      exact ⟨⟨hinv.1.1, fun p hs hr => (hmem rfl p hs hr).trans (hinv.1.2 p hs hr)⟩, hinv.2⟩
    | sync2 _ _ _ _ _ σ' _ _ _ _ =>
      exact ⟨⟨hinv.1.1, fun p hs hr => (hmem rfl p hs hr).trans (hinv.1.2 p hs hr)⟩, hinv.2⟩
    | allocVarStr _ n z _ =>
      have hn : n ∉ [`is_token_in_rank, `send_head] := by simpa [k26LeafOk] using hok
      have hne1 : (`is_token_in_rank == n) = Bool.false := beq_false_of_ne (fun h => hn (by simp [h]))
      have hne2 : (`send_head == n) = Bool.false := beq_false_of_ne (fun h => hn (by simp [h]))
      obtain ⟨⟨hV, hcell⟩, hW⟩ := hinv
      exact ⟨⟨by simpa [K26TokenInv, List.lookup, hne1] using hV, hcell⟩,
        fun W hw => hW W (by simpa [List.lookup, hne2] using hw)⟩
    | allocVarIdent _ n z _ =>
      have hn : n ∉ [`is_token_in_rank, `send_head] := by simpa [k26LeafOk] using hok
      have hne1 : (`is_token_in_rank == n) = Bool.false := beq_false_of_ne (fun h => hn (by simp [h]))
      have hne2 : (`send_head == n) = Bool.false := beq_false_of_ne (fun h => hn (by simp [h]))
      obtain ⟨⟨hV, hcell⟩, hW⟩ := hinv
      exact ⟨⟨by simpa [K26TokenInv, List.lookup, hne1] using hV, hcell⟩,
        fun W hw => hW W (by simpa [List.lookup, hne2] using hw)⟩
    | exec _ _ _ _ _ hex =>
      exact k26_sender_keep ctx K V σ₀ (f, c) st (f', c) hok
        (ExecLeaf.step hf ⟨hex, hlaw.2⟩) hinv

/-- **`exec_k26_uniform_rounds_proved` restated on `execBarrierReadingWith ... (PreserveReadOnly V)`
under Option (a):** every barrier allows arbitrary peer writes to all non-`V` cells while preserving
read-only input `V` (`is_token_in_rank`), and `cached_channel_tail_idx` stays uniform across all
rounds `k ≤ Rounds` (non-vacuously inhabited for `Rounds = 1`). -/
theorem execBarrier_k26_uniform_rounds_proved (ctx : Exec.Context) (K : List Name)
    (V : Expr.Region) (σ₀ : DistState)
    (hK : `token_idx ∉ K) (hK' : `responsible_rank ∉ K)
    (Rounds : Nat) (w : Nat → Nat → BarrierState)
    (hsend : ∀ a, ∀ k < Rounds, ∃ e,
      Run (execBarrierReadingWith ctx k25SenderConfig [.whileLoop outerC k26Outer] K (PreserveReadOnly V)).toReading
        (w a k) k26Outer (w a (k + 1)) e)
    (hInv0 : ∀ a, K26BarrierSenderInv V σ₀ (w a 0))
    (hentry : ∀ a b, Agree (execBarrierReadingWith ctx k25SenderConfig [.whileLoop outerC k26Outer] K (PreserveReadOnly V)).toReading
      k26U' (w a 0) (w b 0)) :
    ∀ a b, ∀ k ≤ Rounds,
      (execBarrierReadingWith ctx k25SenderConfig [.whileLoop outerC k26Outer] K (PreserveReadOnly V)).val (w a k) `cached_channel_tail_idx =
      (execBarrierReadingWith ctx k25SenderConfig [.whileLoop outerC k26Outer] K (PreserveReadOnly V)).val (w b k) `cached_channel_tail_idx := by
  refine k26_uniform_rounds k26_leaves_ok ?_ (k26_barrier_sender_keep ctx K V σ₀) Rounds w hsend hInv0 hentry
  intro s t b b' hIs hIt hAg hts htt
  have hAg' : Agree (execReading ctx K).toReading k26U (s.1.1, s.2) (t.1.1, t.2) := by
    intro x hx; exact hAg x hx
  have hts' : (execReading ctx K).test (s.1.1, s.2) memC b := by
    simpa [execReading, execBarrierReadingWith, itestG, itestBarrier, memC] using hts
  have htt' : (execReading ctx K).test (t.1.1, t.2) memC b' := by
    simpa [execReading, execBarrierReadingWith, itestG, itestBarrier, memC] using htt
  exact k26_read_only_read ctx K V σ₀ hK hK' (s.1.1, s.2) (t.1.1, t.2) b b' hIs.1 hIt.1 hAg' hts' htt'

/-- K25 receiver progress (`DD:451`) instantiated on `execBarrierReading` (covers `N ≥ 1` rounds!). -/
theorem execBarrier_k25_recv_progress (ctx : Exec.Context) (K K' : List Name)
    (N M : Nat) (u0 p0 u : Nat → BarrierState)
    (h0 : ∀ r < N,
      Run (execBarrierReading ctx k25RecvConfig [.whileLoop recvC k25Recv] K).toReading
        (u0 r) [k25Recv.headD .breakLoop] (p0 r) .normal ∧
      ∃ e, Run (execBarrierReading ctx k25RecvConfig [.whileLoop recvC k25Recv] K).toReading
        (p0 r) (k25Recv.drop 1) (u0 (r + 1)) e)
    (hj : ∀ r < N, ∃ e,
      Run (execBarrierReading ctx k25RecvConfig [.whileLoop recvC k25Recv] K).toReading
        (u r) k25Recv (u (r + 1)) e)
    (hrid0 : (execBarrierReading ctx k25RecvConfig [.whileLoop recvC k25Recv] K).val (u0 0) ridN = 0)
    (hhead0 : (execBarrierReading ctx k25RecvConfig [.whileLoop recvC k25Recv] K).val (u0 0) headN = 0)
    (hheadj : (execBarrierReading ctx k25RecvConfig [.whileLoop recvC k25Recv] K).val (u 0) headN = 0)
    (w : Nat → BarrierState)
    (hsend : ∀ i < M, ∃ e,
      Run (execBarrierReading ctx k25SenderConfig [.whileLoop outerC k25Outer] K').toReading
        (w i) k25Outer (w (i + 1)) e)
    (hw0 : (execBarrierReading ctx k25SenderConfig [.whileLoop outerC k25Outer] K').val (w 0) tailN = 0)
    (ℓ P : Nat) (hP : 32 ∣ P) (writer : Nat → Nat × Nat) (ch pe : Nat)
    (hguard : ∀ i, (writer i).1 % 2 = 0 ∧ ((writer i).2 % P) / 32 = 0 ∧
      Scale.WarpOps.elected 32 ℓ (writer i).2 = Bool.true ∧ (writer i).1 / 2 = ch ∧
      (writer i).2 / P = pe)
    (L : Nat → Int) (hL0 : L 0 = 0)
    (horder : (∀ i, writer i = writer 0) → ∀ i < M,
      L (i + 1) = (execBarrierReading ctx k25SenderConfig [.whileLoop outerC k25Outer] K').val (w (i + 1)) tailN)
    (pos : Nat → Nat) (hcoh : Monotone pos) (hposM : ∀ r, pos r ≤ M)
    (hread : ∀ r < N, (execBarrierReading ctx k25RecvConfig [.whileLoop recvC k25Recv] K).val (p0 r) tailN = L (pos r))
    (hpub_1557_row12 : ∀ r < N,
      (execBarrierReading ctx k25RecvConfig [.whileLoop recvC k25Recv] K).val (u0 (r + 1)) tailN =
        (execBarrierReading ctx k25RecvConfig [.whileLoop recvC k25Recv] K).val (p0 r) tailN ∧
      (execBarrierReading ctx k25RecvConfig [.whileLoop recvC k25Recv] K).val (u (r + 1)) tailN =
        (execBarrierReading ctx k25RecvConfig [.whileLoop recvC k25Recv] K).val (p0 r) tailN) :
    ∀ r < N,
      (execBarrierReading ctx k25RecvConfig [.whileLoop recvC k25Recv] K).val (u (r + 1)) numN ≤
      (execBarrierReading ctx k25RecvConfig [.whileLoop recvC k25Recv] K).val (u r) numN - 1 :=
  k25_recv_progress (execBarrierReading ctx k25RecvConfig [.whileLoop recvC k25Recv] K)
    (execBarrierReading ctx k25SenderConfig [.whileLoop outerC k25Outer] K').toReading
    N M u0 p0 u h0 hj hrid0 hhead0 hheadj w hsend hw0 ℓ P hP writer ch pe hguard L hL0 horder
    pos hcoh hposM hread hpub_1557_row12

end VeriTile.Bench.TileScaleDeepEPV1.TokenLoopBarrierExec

#axiomsClean VeriTile.Bench.TileScaleDeepEPV1.TokenLoopBarrierExec.run_lift_fresh_K
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1.TokenLoopBarrierExec.divergent_body_no_sync_run
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1.TokenLoopBarrierExec.execReading_run_to_barrier
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1.TokenLoopBarrierExec.k25Outer_while_checkLoopBarriers
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1.TokenLoopBarrierExec.k26Outer_while_checkLoopBarriers
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1.TokenLoopBarrierExec.k28Loop_while_checkLoopBarriers
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1.TokenLoopBarrierExec.k25Recv_while_checkLoopBarriers
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1.TokenLoopBarrierExec.k26Recv_while_checkLoopBarriers
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1.TokenLoopBarrierExec.execBarrier_k25_outer_progress
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1.TokenLoopBarrierExec.execBarrier_k25_to_rewritten
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1.TokenLoopBarrierExec.execBarrier_k26_to_rewritten
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1.TokenLoopBarrierExec.execBarrier_k28_to_rewritten
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1.TokenLoopBarrierExec.k25_is_token_in_rank_read_only
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1.TokenLoopBarrierExec.execBarrier_k26_uniform_rounds_proved
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1.TokenLoopBarrierExec.execBarrier_k25_recv_progress
