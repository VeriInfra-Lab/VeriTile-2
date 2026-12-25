import bench.tilelang.deepep_v1.TokenLoopReceiver

/-! # Token loops, round 3: a reading on the executor's frames, the receiver round, and the
cross-agent progress of `DD:451` and `DD:693`

UNSIGNED, candidate (owner list 82 item 7: option (a) for `DD:451` and `DD:693`, prove the
cross-agent theorem with no new assumption; #2597). New definitions and theorems only.

**A reading on `Expr.Frame` (§19–§20).** `RecvReading` adds the laws of `-=`, `==`, `!=` and `>`
to `Reading`. `execReading ctx K` is one on the state `Expr.Frame × (Name → Int)`: the frame
runs the source statements through the executor (`Exec.execStmt ctx`), and the second component
holds the rewrite's fresh names `K` (counter and bound), which the executor never sees.
- Scalars are the frame's `int32`/`int64` names (`ival`); expressions and conditions are read on
  this integer view (`ievalG`, `itestG`) over unbounded `Int` (the limit F2 of the review names);
  any other condition is the executor's own `Expr.eval`.
- A source leaf is an executor step that obeys the frame, `=`, `+=` and `-=` laws (`LawStep`). A
  step that breaks one of them is refused, as an overflowing step is. `invoke_lawStep` proves that
  every successful executor call step (`T.ld`, `T.st`, `T.sync_threads`, …) is a `LawStep`: the
  executor changes only memory on a call.
- `execFresh ctx K` is a `FreshNames` for it. So `k25_to_rewritten`, `k26_to_rewritten`,
  `k28_to_rewritten` and every progress theorem of `TokenLoopCounting` apply to executor runs
  (`exec_k25_to_rewritten`, `exec_k25_outer_progress`).

**The receiver round from its text (§21–§22).** `DD:452–514` (K25) and `DD:694–743` (K26) are found
in the quoted references. `poll_run`: the poll loop `DD:452` keeps the head and
`num_tokens_to_recv`, and for thread `recv_thread_id_in_rank == 0` it is left only by its
`break`, with the tail it read different from the head (`!=` law). `rest_run`: after the poll,
the round sets the head to the tail it read from `shared_channel_tail_idx` and subtracts
`tail - head` from `num_tokens_to_recv` (`-=` law).

**The cross-agent step (§23).** `recv_progress`: if the values `L` of the stores to the tail word,
in its coherence order, do not decrease, every receiver round decreases `num_tokens_to_recv` by
at least one, so the loop runs at most `num_tokens_to_recv` rounds (`recv_rounds_le`, for `N > 0`). Its
hypotheses besides `L` are memory facts about one word and the publish through the named barrier:
- `hread`: thread 0's last poll of round `r` reads store `pos r`; `hcoh`: `pos` does not
  decrease (read coherence of one word); `hL0`: the word holds `0` first (the launch zeroes it);
- `hpub`: after the named barrier `DD:461` (K25) / `DD:703` (K26), every receiver thread reads back from
  `shared_channel_tail_idx` the value thread 0 stored there. This is the #1557 named-barrier
  reading (row 12 of the #1557 package, `namedSyncThreads_round_tileScale`, with A4 and A5(b)).
  #1557 is not on main yet, so it stays a hypothesis named `hpub_1557_row12`.

`k25_recv_progress` (`DD:451`) derives the monotone `L` from the sender text: `k25_single_writer`
makes every store to the word come from one thread, and `k25_round_grows` makes its round values
non-decreasing (`horder`: one thread's stores to one word are in coherence order in program order).
`k26_recv_progress` (`DD:693`) has several writers (`k26_two_writers`); the store order across
rounds is the named barrier `DD:652` (`hround_1557_row1`), and it needs one more fact, stated as
`huniform`: the writers of one word hold the same `cached_channel_tail_idx` at the end of each
round. That fact is not barrier semantics (see "Not proved").

**Not proved.**
- `huniform` for K26: it follows from the text only together with a memory fact (all sender
  threads of one channel read the same `is_token_in_rank` values, a read-only input). It is beyond
  the #1557 barrier semantics, so per the coordinator's tier-A decision it goes to the owner.
- `hread`, `hcoh`, `hL0`, `horder` are the per-location memory model of one word; they are not
  discharged from a signed model here.
- `LawStep` is checked per step, not proved for the executor's `=`, `+=` and `-=` steps.
- No connection to the generated launch (DL-121), and the poll loops (#2882) are not run.
-/
namespace VeriTile.Bench.TileScaleDeepEPV1.TokenLoops
open Lean VeriTile.TileLang

variable {σ : Type}

/-! ## 19. The receiver's laws -/

/-- A reading with the laws of `-=`, `==`, `!=` and `>` on scalars. -/
structure RecvReading (σ : Type) extends Reading σ where
  sub : ∀ s s' x v i, leaf s (.update (.variable x) .sub v) s' → eval s v = some i →
    val s' x = val s x - i
  test_eq : ∀ s a b i j bb, eval s a = some i → eval s b = some j →
    (test s (.binary .eq a b) bb ↔ bb = decide (i = j))
  test_ne : ∀ s a b i j bb, eval s a = some i → eval s b = some j →
    (test s (.binary .ne a b) bb ↔ bb = decide (i ≠ j))
  test_gt : ∀ s a b i j bb, eval s a = some i → eval s b = some j →
    (test s (.binary .gt a b) bb ↔ bb = decide (j < i))

/-! ## 20. A reading on the executor's frames -/

/-- The integer view of a scalar of the frame (`0` when unbound or not an integer). -/
def ival (f : Expr.Frame) (x : Name) : Int :=
  match f.names.lookup x with
  | some (.integer i) | some (.int64 i) => i
  | _ => 0

/-- Integer expressions on a valuation: names, literals, `-` and `T.min`. -/
def ievalG (v : Name → Int) : Value → Option Int
  | .ident x => some (v x)
  | .integer n => some n
  | .binary .sub a b => (ievalG v a).bind fun i => (ievalG v b).map fun j => i - j
  | .call `T.min [.pos a, .pos b] => (ievalG v a).bind fun i => (ievalG v b).map fun j => min i j
  | _ => none

/-- Conditions: comparisons on the integer view, `and`, and otherwise `fb`. -/
def itestG (v : Name → Int) (fb : Value → Option Bool) : Value → Option Bool
  | .binary .lt a b => (ievalG v a).bind fun i => (ievalG v b).map fun j => decide (i < j)
  | .binary .gt a b => (ievalG v a).bind fun i => (ievalG v b).map fun j => decide (j < i)
  | .binary .eq a b => (ievalG v a).bind fun i => (ievalG v b).map fun j => decide (i = j)
  | .binary .ne a b => (ievalG v a).bind fun i => (ievalG v b).map fun j => decide (i ≠ j)
  | .binary .and p q => (itestG v fb p).bind fun bp => (itestG v fb q).map fun bq => bp && bq
  | c => fb c

/-- The executor's own reading of a condition. -/
def frameTest (f : Expr.Frame) (c : Value) : Option Bool :=
  match Expr.eval f c with
  | .ok (.boolean b) => some b
  | _ => none

theorem ievalG_congr (v w : Name → Int) (e : Value) :
    (∀ y ∈ Params.valueRefs e, v y = w y) → ievalG v e = ievalG w e := by
  fun_induction ievalG v e with
  | case1 x => intro h; simp [ievalG, h x (by simp [Params.valueRefs])]
  | case2 n => intro _; simp [ievalG]
  | case3 a b iha ihb =>
    intro h
    simp only [ievalG]
    rw [iha (fun y hy => h y (by simp [Params.valueRefs, hy])),
      ihb (fun y hy => h y (by simp [Params.valueRefs, hy]))]
  | case4 a b iha ihb =>
    intro h
    simp only [ievalG]
    rw [iha (fun y hy => h y (by simp [Params.valueRefs, Params.argumentsRefs, hy])),
      ihb (fun y hy => h y (by simp [Params.valueRefs, Params.argumentsRefs, hy]))]
  | case5 =>
    intro _
    rw [ievalG.eq_def]
    split <;> simp_all

theorem itestG_congr (v w : Name → Int) (fb : Value → Option Bool) (c : Value) :
    (∀ y ∈ Params.valueRefs c, v y = w y) → itestG v fb c = itestG w fb c := by
  have hl : ∀ a b : Value, (∀ y ∈ Params.valueRefs a ++ Params.valueRefs b, v y = w y) →
      ievalG v a = ievalG w a ∧ ievalG v b = ievalG w b := fun a b h =>
    ⟨ievalG_congr v w a (fun y hy => h y (List.mem_append_left _ hy)),
     ievalG_congr v w b (fun y hy => h y (List.mem_append_right _ hy))⟩
  fun_induction itestG v fb c with
  | case1 a b => intro h; obtain ⟨h₁, h₂⟩ := hl a b h; simp only [itestG, h₁, h₂]
  | case2 a b => intro h; obtain ⟨h₁, h₂⟩ := hl a b h; simp only [itestG, h₁, h₂]
  | case3 a b => intro h; obtain ⟨h₁, h₂⟩ := hl a b h; simp only [itestG, h₁, h₂]
  | case4 a b => intro h; obtain ⟨h₁, h₂⟩ := hl a b h; simp only [itestG, h₁, h₂]
  | case5 p q ihp ihq =>
    intro h
    simp only [itestG]
    rw [ihp (fun y hy => h y (by simp [Params.valueRefs, hy])),
      ihq (fun y hy => h y (by simp [Params.valueRefs, hy]))]
  | case6 =>
    intro _
    rw [itestG.eq_def]
    split <;> simp_all

/-- A source leaf on the executor: a successful step that obeys the frame, `=`, `+=` and `-=`
laws on the integer view. -/
def LawStep (ctx : Exec.Context) (f : Expr.Frame) (st : Statement) (f' : Expr.Frame) : Prop :=
  Exec.execStmt ctx f st = .ok f' ∧
  (∀ x, x ∉ writes st → ival f' x = ival f x) ∧
  (∀ x v i, st = .assign (.variable x) v → ievalG (ival f) v = some i → ival f' x = i) ∧
  (∀ x v i, st = .update (.variable x) .add v → ievalG (ival f) v = some i →
    ival f' x = ival f x + i) ∧
  (∀ x v i, st = .update (.variable x) .sub v → ievalG (ival f) v = some i →
    ival f' x = ival f x - i)

/-- **Every successful executor call step is a `LawStep`**: the executor changes only memory on a
call, so every scalar is kept. -/
theorem invoke_lawStep (ctx : Exec.Context) {f f' : Expr.Frame} {n : Name} {args : List Argument}
    (h : Exec.execStmt ctx f (.invoke n args) = .ok f') : LawStep ctx f (.invoke n args) f' := by
  refine ⟨h, ?_, by intros; contradiction, by intros; contradiction, by intros; contradiction⟩
  rw [Exec.execStmt_invoke] at h
  cases hk : Exec.contractFor ctx f (.invoke n args) with
  | error => simp [hk, bind, Except.bind] at h
  | ok k =>
    cases hm : k.run f.memory with
    | none => simp [hk, hm, bind, Except.bind] at h
    | some m =>
      simp [hk, hm, bind, Except.bind, pure, Except.pure] at h
      subst h
      intro x _
      rfl

/-- The value of a scalar: fresh names from the second component, the rest from the frame. -/
def valP (K : List Name) (s : Expr.Frame × (Name → Int)) (x : Name) : Int :=
  if x ∈ K then s.2 x else ival s.1 x

/-- Leaves on `Expr.Frame × (Name → Int)`: a fresh name is set or incremented in the second
component; every other leaf refers to no fresh name and is an executor `LawStep`. -/
inductive ExecLeaf (ctx : Exec.Context) (K : List Name) :
    Expr.Frame × (Name → Int) → Statement → Expr.Frame × (Name → Int) → Prop
  | ownSet {f : Expr.Frame} {c : Name → Int} {y : Name} {v : Value} {i : Int} :
      y ∈ K → ievalG (valP K (f, c)) v = some i →
      ExecLeaf ctx K (f, c) (.assign (.variable y) v) (f, Function.update c y i)
  | ownInc {f : Expr.Frame} {c : Name → Int} {y : Name} :
      y ∈ K → ExecLeaf ctx K (f, c) (.update (.variable y) .add (.integer 1))
        (f, Function.update c y (c y + 1))
  | step {f f' : Expr.Frame} {c : Name → Int} {st : Statement} :
      Free K [st] → LawStep ctx f st f' → ExecLeaf ctx K (f, c) st (f', c)

theorem valP_off {K : List Name} {s : Expr.Frame × (Name → Int)} {x : Name} (hx : x ∉ K) :
    valP K s x = ival s.1 x := by simp [valP, hx]

theorem free_assign {K : List Name} {x : Name} {v : Value}
    (h : Free K [.assign (.variable x) v]) : x ∉ K ∧ ∀ y ∈ Params.valueRefs v, y ∉ K :=
  ⟨fun hx => h x hx (by simp [stmtsRefs, stmtRefs, placeRefs]),
   fun y hy hk => h y hk (by simp [stmtsRefs, stmtRefs, placeRefs, hy])⟩

theorem free_update {K : List Name} {x : Name} {o : Binary} {v : Value}
    (h : Free K [.update (.variable x) o v]) : x ∉ K ∧ ∀ y ∈ Params.valueRefs v, y ∉ K :=
  ⟨fun hx => h x hx (by simp [stmtsRefs, stmtRefs, placeRefs]),
   fun y hy hk => h y hk (by simp [stmtsRefs, stmtRefs, placeRefs, hy])⟩

theorem eval_off {K : List Name} {s : Expr.Frame × (Name → Int)} {v : Value}
    (h : ∀ y ∈ Params.valueRefs v, y ∉ K) : ievalG (valP K s) v = ievalG (ival s.1) v :=
  ievalG_congr _ _ v fun y hy => valP_off (h y hy)

theorem written_assign_self (x : Name) (v : Value) : x ∈ writes (.assign (.variable x) v) := by
  simp [writes, Params.writtenNames, Params.placeTargets]

theorem written_update_self (x : Name) (o : Binary) (v : Value) :
    x ∈ writes (.update (.variable x) o v) := by
  simp [writes, Params.writtenNames, Params.placeTargets]

/-- **The executor reading.** -/
def execReading (ctx : Exec.Context) (K : List Name) : RecvReading (Expr.Frame × (Name → Int)) where
  val := valP K
  eval s := ievalG (valP K s)
  leaf := ExecLeaf ctx K
  test s c b := itestG (valP K s) (frameTest s.1) c = some b
  eval_ident _ _ := by simp [ievalG]
  eval_int _ _ := by simp [ievalG]
  eval_sub _ _ _ _ _ ha hb := by simp [ievalG, ha, hb]
  eval_min _ _ _ _ _ ha hb := by simp [ievalG, ha, hb]
  test_lt _ _ _ _ _ _ ha hb := by simp [itestG, ha, hb, eq_comm]
  test_and s p q b := by
    simp only [itestG]
    cases hp : itestG (valP K s) (frameTest s.1) p <;>
      cases hq : itestG (valP K s) (frameTest s.1) q <;> simp [eq_comm]
  test_det _ _ _ _ h h' := by rw [h] at h'; exact Option.some.inj h'
  frame s st s' x hl hx := by
    cases hl with
    | @ownSet f c y v i hy _ =>
      have : x ≠ y := fun h => hx (by subst h; exact written_assign_self _ v)
      simp [valP, Function.update_apply, this]
    | @ownInc f c y hy =>
      have : x ≠ y := fun h => hx (by subst h; exact written_update_self _ .add (.integer 1))
      simp [valP, Function.update_apply, this]
    | step _ hs => by_cases hk : x ∈ K <;> simp [valP, hk, hs.2.1 x hx]
  assign s s' x v i hl hv := by
    cases hl with
    | ownSet hy hv' => rw [hv] at hv'; cases hv'; simp [valP, hy]
    | @step f f' c _ hf hs =>
      obtain ⟨hx, hfv⟩ := free_assign hf
      rw [valP_off hx]
      exact hs.2.2.1 x v i rfl (by rw [← eval_off (s := (_, c)) hfv]; exact hv)
  add s s' x v i hl hv := by
    cases hl with
    | ownInc hy =>
      simp only [ievalG, Option.some.injEq] at hv; subst hv; simp [valP, hy]
    | @step f f' c _ hf hs =>
      obtain ⟨hx, hfv⟩ := free_update hf
      rw [valP_off hx, valP_off hx]
      exact hs.2.2.2.1 x v i rfl (by rw [← eval_off (s := (_, c)) hfv]; exact hv)
  sub s s' x v i hl hv := by
    cases hl with
    | @step f f' c _ hf hs =>
      obtain ⟨hx, hfv⟩ := free_update hf
      rw [valP_off hx, valP_off hx]
      exact hs.2.2.2.2 x v i rfl (by rw [← eval_off (s := (_, c)) hfv]; exact hv)
  test_eq _ _ _ _ _ _ ha hb := by simp [itestG, ha, hb, eq_comm]
  test_ne _ _ _ _ _ _ ha hb := by simp [itestG, ha, hb, eq_comm]
  test_gt _ _ _ _ _ _ ha hb := by simp [itestG, ha, hb, eq_comm]

/-- **The fresh names of the executor reading**: two states are related when they have the same
frame. -/
def execFresh (ctx : Exec.Context) (K : List Name) :
    FreshNames (execReading ctx K).toReading K where
  eqv s t := s.1 = t.1
  refl _ := rfl
  symm h := h.symm
  trans h h' := h.trans h'
  val_eq {s t y} h hy := by
    show valP K s y = valP K t y
    rw [valP_off hy, valP_off hy, h]
  leaf_sim {s t st s'} h hf hl := by
    obtain ⟨f, c⟩ := s; obtain ⟨g, d⟩ := t
    simp only at h; subst h
    cases hl with
    | ownSet hy _ => exact absurd hy (free_assign hf).1
    | ownInc hy => exact absurd hy (free_update hf).1
    | step hf' hs => exact ⟨_, ExecLeaf.step hf' hs, rfl⟩
  test_sim {s t c b} h hc ht := by
    show itestG (valP K t) (frameTest t.1) c = some b
    have : itestG (valP K s) (frameTest s.1) c = some b := ht
    rw [← h, ← this]
    exact itestG_congr _ _ _ c fun y hy => by
      rw [valP_off (fun hk => hc y hk hy), valP_off (fun hk => hc y hk hy), h]
  set_own {s s' y v} hl hy := by
    cases hl with
    | ownSet _ _ => rfl
    | step hf _ => exact absurd hy (free_assign hf).1
  inc_own {s s' y} hl hy := by
    cases hl with
    | ownInc _ => rfl
    | step hf _ => exact absurd hy (free_update hf).1
  set_total s y v i hy hv := by obtain ⟨f, c⟩ := s; exact ⟨_, ExecLeaf.ownSet hy hv⟩
  inc_total s y hy := by obtain ⟨f, c⟩ := s; exact ⟨_, ExecLeaf.ownInc hy⟩

/-- **The progress theorems apply to executor runs**: K25's outer token loop, run on the
executor. -/
theorem exec_k25_outer_progress (ctx : Exec.Context) (K : List Name) :
    Advances (execReading ctx K).toReading (SendChunk (execReading ctx K).toReading) outerC k25Outer
      `token_idx `token_end_idx :=
  k25_outer_progress _

/-- **The rewrite applies to executor runs**: every executor run of `DD:332` is matched by a run
of `k25Rewritten` whose frame is the same, with the counters in the fresh component. -/
theorem exec_k25_to_rewritten (ctx : Exec.Context) {s s' : Expr.Frame × (Name → Int)}
    (hM : SendChunk (execReading ctx k25Fresh).toReading s)
    (h : Run (execReading ctx k25Fresh).toReading s [.whileLoop outerC k25Outer] s' .normal) :
    ∃ u', Run (execReading ctx k25Fresh).toReading s k25Rewritten u' .normal ∧ s'.1 = u'.1 :=
  k25_to_rewritten (execFresh ctx k25Fresh) hM h

theorem exec_k26_to_rewritten (ctx : Exec.Context) {s s' : Expr.Frame × (Name → Int)}
    (hM : SendChunk (execReading ctx k26Fresh).toReading s)
    (h : Run (execReading ctx k26Fresh).toReading s [.whileLoop outerC k26Outer] s' .normal) :
    ∃ u', Run (execReading ctx k26Fresh).toReading s k26Rewritten u' .normal ∧ s'.1 = u'.1 :=
  k26_to_rewritten (execFresh ctx k26Fresh) hM h

theorem exec_k28_to_rewritten (ctx : Exec.Context) {s s' : Expr.Frame × (Name → Int)}
    (hM : SendChunk (execReading ctx k28Fresh).toReading s)
    (h : Run (execReading ctx k28Fresh).toReading s [.whileLoop outerC k28Loop] s' .normal) :
    ∃ u', Run (execReading ctx k28Fresh).toReading s k28Rewritten u' .normal ∧ s'.1 = u'.1 :=
  k28_to_rewritten (execFresh ctx k28Fresh) hM h

/-! ## 21. The receiver loops in the quoted references -/

def headN : Name := `cached_channel_head_idx
def tailN : Name := `cached_channel_tail_idx
def numN : Name := `num_tokens_to_recv
def curN : Name := `num_cur_recv_tokens
def ridN : Name := `recv_thread_id_in_rank

/-- `num_tokens_to_recv > 0` (`DD:451`, `DD:693`). -/
def recvC : Value := .binary .gt (.ident numN) (.integer 0)
/-- `recv_thread_id_in_rank == 0` (`DD:452`). -/
def pollC : Value := .binary .eq (.ident ridN) (.integer 0)
/-- `cached_channel_head_idx != cached_channel_tail_idx` (`DD:454`). -/
def neC : Value := .binary .ne (.ident headN) (.ident tailN)
/-- `num_cur_recv_tokens = cached_channel_tail_idx - cached_channel_head_idx`. -/
def curSt : Statement := .assign (.variable curN) (.binary .sub (.ident tailN) (.ident headN))
/-- `cached_channel_head_idx += num_cur_recv_tokens`. -/
def incSt : Statement := .update (.variable headN) .add (.ident curN)
/-- `num_tokens_to_recv -= num_cur_recv_tokens`. -/
def decSt : Statement := .update (.variable numN) .sub (.ident curN)

def isRecv : Value → Bool
  | .binary .gt (.ident n) (.integer 0) => n == numN
  | _ => Bool.false

def k25Recv : List Statement :=
  (findWhileL isRecv (primBody VeriTile.Bench.References.DispatchPatched.programP1P2)).elim [] Prod.snd
def k26Recv : List Statement :=
  (findWhileL isRecv (primBody VeriTile.Bench.References.CachedDispatchPatched.programP1)).elim [] Prod.snd

/-- The poll's `T.ld` and its publish `shared_channel_tail_idx[..] = cached_channel_tail_idx`. -/
def pollLd (b : List Statement) : Statement :=
  match b with
  | .whileLoop _ (ld :: _) :: _ => ld
  | _ => .breakLoop
def pollPub (b : List Statement) : Statement :=
  match b with
  | .whileLoop _ [_, .branch _ (pub :: _) _] :: _ => pub
  | _ => .breakLoop

def pollBody (b : List Statement) : List Statement :=
  [pollLd b, .branch neC [pollPub b, .breakLoop] []]

/-- The found loops are `while recvC: k25Recv` and `while recvC: k26Recv`. -/
theorem recv_loop_stmts :
    findWhileL isRecv (primBody VeriTile.Bench.References.DispatchPatched.programP1P2) =
      some (recvC, k25Recv) ∧
    findWhileL isRecv (primBody VeriTile.Bench.References.CachedDispatchPatched.programP1) =
      some (recvC, k26Recv) := ⟨rfl, rfl⟩

theorem k25Recv_split :
    k25Recv = .whileLoop pollC (pollBody k25Recv) ::
      ((k25Recv.drop 1).take 2 ++ curSt :: ((k25Recv.drop 4).take 3 ++
        incSt :: ((k25Recv.drop 8).take 3 ++ [decSt]))) := by rfl

theorem k26Recv_split :
    k26Recv = .whileLoop pollC (pollBody k26Recv) ::
      ((k26Recv.drop 1).take 2 ++ curSt :: ((k26Recv.drop 4).take 2 ++
        incSt :: ((k26Recv.drop 7).take 3 ++ [decSt]))) := by rfl

/-! ## 22. One receiver round from its text -/

theorem run_leaf_cons {R : Reading σ} {st : Statement} {ss : List Statement} {s s' : σ}
    {e : Exit} (hp : plain st = Bool.true) (h : Run R s (st :: ss) s' e) :
    ∃ s₁, R.leaf s st s₁ ∧ Run R s₁ ss s' e := by
  cases h with
  | leaf _ hl hr => exact ⟨_, hl, hr⟩
  | _ => simp [plain] at hp

/-- **The poll loop `DD:452–458` (K25) / `DD:694–700` (K26).** It keeps the head, `num_tokens_to_recv` and the thread id; for
the thread with id `0` it is left only by its `break`, with the tail it read different from the
head. -/
theorem poll_run {R : RecvReading σ} {ld pub : Statement} (hpl : plain ld = Bool.true)
    (hpp : plain pub = Bool.true)
    (hw : headN ∉ writes ld ∧ numN ∉ writes ld ∧ ridN ∉ writes ld ∧
      headN ∉ writes pub ∧ tailN ∉ writes pub ∧ numN ∉ writes pub ∧ ridN ∉ writes pub)
    (hwb : headN ∉ writesL [ld, .branch neC [pub, .breakLoop] []] ∧
      numN ∉ writesL [ld, .branch neC [pub, .breakLoop] []] ∧
      ridN ∉ writesL [ld, .branch neC [pub, .breakLoop] []])
    {s p : σ} {e : Exit}
    (h : Run R.toReading s [.whileLoop pollC [ld, .branch neC [pub, .breakLoop] []]] p e) :
    e = .normal ∧ R.val p headN = R.val s headN ∧ R.val p numN = R.val s numN ∧
      R.val p ridN = R.val s ridN ∧ (R.val s ridN = 0 → R.val p tailN ≠ R.val p headN) := by
  obtain ⟨w₁, w₂, w₃, w₄, w₅, w₆, w₇⟩ := hw
  obtain ⟨b₁, b₂, b₃⟩ := hwb
  have hpoll : ∀ t bb, R.test t pollC bb ↔ bb = decide (R.val t ridN = 0) := fun t bb =>
    R.test_eq _ _ _ _ _ _ (R.eval_ident _ _) (R.eval_int _ 0)
  generalize hl : [Statement.whileLoop pollC [ld, .branch neC [pub, .breakLoop] []]] = l at h
  induction h with
  | nil => cases hl
  | leaf hp => injection hl with h₁; subst h₁; simp [plain] at hp
  | branch => injection hl with h₁; cases h₁
  | branchJump => injection hl with h₁; cases h₁
  | cont => injection hl with h₁; cases h₁
  | brk => injection hl with h₁; cases h₁
  | whileDone ht hr =>
    injection hl with h₁ h₂; injection h₁ with h₃ h₄; subst h₃ h₄ h₂
    cases hr
    refine ⟨rfl, rfl, rfl, rfl, fun h0 => ?_⟩
    have := (hpoll _ _).mp ht
    simp [h0] at this
  | whileRound ht hb _ _ _ ih =>
    injection hl with h₁ h₂; injection h₁ with h₃ h₄; subst h₃ h₄ h₂
    obtain ⟨he, hh, hn, hr, hx⟩ := ih rfl
    have hh₁ := run_frame hb b₁
    have hn₁ := run_frame hb b₂
    have hr₁ := run_frame hb b₃
    exact ⟨he, by rw [hh, hh₁], by rw [hn, hn₁], by rw [hr, hr₁], fun h0 => hx (by rw [hr₁, h0])⟩
  | whileBreak ht hb hr =>
    injection hl with h₁ h₂; injection h₁ with h₃ h₄; subst h₃ h₄ h₂
    cases hr
    obtain ⟨s₂, hl₁, hrest⟩ := run_leaf_cons hpl hb
    have hh₂ := R.frame _ _ _ _ hl₁ w₁
    have hn₂ := R.frame _ _ _ _ hl₁ w₂
    have hr₂ := R.frame _ _ _ _ hl₁ w₃
    cases hrest with
    | leaf hp => simp [plain] at hp
    | branch _ _ _ hr' => cases hr'
    | branchJump b hc harm hne =>
      rcases b with _ | _
      · rw [if_neg (by decide)] at harm; cases harm
      · rw [if_pos rfl] at harm
        obtain ⟨s₃, hl₂, hbrk⟩ := run_leaf_cons hpp harm
        cases hbrk with
        | leaf hp => simp [plain] at hp
        | brk =>
          have hne' := (R.test_ne _ _ _ _ _ _ (R.eval_ident _ _) (R.eval_ident _ _)).mp hc
          simp at hne'
          have hh₃ := R.frame _ _ _ _ hl₂ w₄
          have ht₃ := R.frame _ _ _ _ hl₂ w₅
          have hn₃ := R.frame _ _ _ _ hl₂ w₆
          have hr₃ := R.frame _ _ _ _ hl₂ w₇
          exact ⟨rfl, by rw [hh₃, hh₂], by rw [hn₃, hn₂], by rw [hr₃, hr₂],
            fun _ => by rw [ht₃, hh₃]; exact fun h => hne' h.symm⟩

/-- **The rest of a receiver round** (`DD:461–513` in K25, `DD:703–742` in K26): the head becomes the tail read back from
`shared_channel_tail_idx`, and `num_tokens_to_recv` loses `tail - head`. -/
theorem rest_run {R : RecvReading σ} {sync rd : Statement} {mid mid2 : List Statement}
    {Am Am2 : Deltas} (hps : plain sync = Bool.true) (hpr : plain rd = Bool.true)
    (hw : headN ∉ writes sync ∧ numN ∉ writes sync ∧ ridN ∉ writes sync ∧
      headN ∉ writes rd ∧ numN ∉ writes rd ∧ ridN ∉ writes rd)
    (hm : deltasL headN mid = some Am ∧ normalOnly Am = Bool.true ∧
      deltasL headN mid2 = some Am2 ∧ normalOnly Am2 = Bool.true)
    (hmw : ∀ x ∈ [headN, tailN, numN, curN, ridN], x ∉ writesL mid ∧ x ∉ writesL mid2)
    {p s' : σ} {e : Exit}
    (h : Run R.toReading p (sync :: rd :: curSt :: (mid ++ incSt :: (mid2 ++ [decSt]))) s' e) :
    e = .normal ∧ R.val s' headN = R.val s' tailN ∧
      R.val s' numN = R.val p numN - (R.val s' tailN - R.val p headN) ∧
      R.val s' ridN = R.val p ridN := by
  obtain ⟨w₁, w₂, w₃, w₄, w₅, w₆⟩ := hw
  obtain ⟨hm₁, hn₁, hm₂, hn₂⟩ := hm
  simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at hmw
  obtain ⟨⟨mh, mh₂⟩, ⟨mt, mt₂⟩, ⟨mn, mn₂⟩, ⟨mc, mc₂⟩, ⟨mr, mr₂⟩⟩ := hmw
  obtain ⟨q₁, l₁, r₁⟩ := run_leaf_cons hps h
  obtain ⟨q₂, l₂, r₂⟩ := run_leaf_cons hpr r₁
  obtain ⟨q₃, l₃, r₃⟩ := run_leaf_cons rfl r₂
  have hc₃ : R.val q₃ curN = R.val q₂ tailN - R.val q₂ headN :=
    R.assign _ _ _ _ _ l₃ (R.eval_sub _ _ _ _ _ (R.eval_ident _ _) (R.eval_ident _ _))
  have hw₃ : headN ∉ writes curSt ∧ tailN ∉ writes curSt ∧ numN ∉ writes curSt ∧
      ridN ∉ writes curSt := by decide +kernel
  have hh₃ := R.frame _ _ _ _ l₃ hw₃.1
  have ht₃ := R.frame _ _ _ _ l₃ hw₃.2.1
  have hn₃ := R.frame _ _ _ _ l₃ hw₃.2.2.1
  have hr₃ := R.frame _ _ _ _ l₃ hw₃.2.2.2
  have g₁ := R.frame _ _ _ _ l₁ w₁; have g₂ := R.frame _ _ _ _ l₁ w₂
  have g₃ := R.frame _ _ _ _ l₁ w₃
  have g₄ := R.frame _ _ _ _ l₂ w₄; have g₅ := R.frame _ _ _ _ l₂ w₅
  have g₆ := R.frame _ _ _ _ l₂ w₆
  rcases run_append r₃ with ⟨q₄, r₄, r₅⟩ | ⟨r₄, hne⟩
  · have a₁ := run_frame r₄ mh; have a₂ := run_frame r₄ mt; have a₃ := run_frame r₄ mn
    have a₄ := run_frame r₄ mc; have a₅ := run_frame r₄ mr
    obtain ⟨q₅, l₅, r₆⟩ := run_leaf_cons rfl r₅
    have hh₅ := R.add _ _ _ _ _ l₅ (R.eval_ident _ _)
    have hw₅ : tailN ∉ writes incSt ∧ numN ∉ writes incSt ∧ curN ∉ writes incSt ∧
        ridN ∉ writes incSt := by decide +kernel
    have ht₅ := R.frame _ _ _ _ l₅ hw₅.1
    have hn₅ := R.frame _ _ _ _ l₅ hw₅.2.1
    have hc₅ := R.frame _ _ _ _ l₅ hw₅.2.2.1
    have hr₅ := R.frame _ _ _ _ l₅ hw₅.2.2.2
    rcases run_append r₆ with ⟨q₆, r₇, r₈⟩ | ⟨r₇, hne⟩
    · have b₁ := run_frame r₇ mh₂; have b₂ := run_frame r₇ mt₂; have b₃ := run_frame r₇ mn₂
      have b₄ := run_frame r₇ mc₂; have b₅ := run_frame r₇ mr₂
      obtain ⟨q₇, l₇, r₉⟩ := run_leaf_cons rfl r₈
      cases r₉ with
      | nil =>
        have hn₇ := R.sub _ _ _ _ _ l₇ (R.eval_ident _ _)
        have hw₇ : headN ∉ writes decSt ∧ tailN ∉ writes decSt ∧ ridN ∉ writes decSt := by
          decide +kernel
        have hh₇ := R.frame _ _ _ _ l₇ hw₇.1
        have ht₇ := R.frame _ _ _ _ l₇ hw₇.2.1
        have hr₇ := R.frame _ _ _ _ l₇ hw₇.2.2
        exact ⟨rfl, by omega, by omega, by omega⟩
    · exact absurd (run_normal r₇ hm₂ hn₂) hne
  · exact absurd (run_normal r₄ hm₁ hn₁) hne

/-! ## 23. The cross-agent step -/

/-- `tail_ahead` up to round `N`, with `L` non-decreasing up to `M`. -/
theorem tail_ahead_upto (N M : Nat) (L : Nat → Int)
    (hmono : ∀ i j, i ≤ j → j ≤ M → L i ≤ L j) (hL0 : L 0 = 0)
    (pos : Nat → Nat) (hcoh : Monotone pos) (hposM : ∀ r, pos r ≤ M) (head : Nat → Int)
    (hhead0 : head 0 = 0) (hhead : ∀ r < N, head (r + 1) = L (pos r))
    (hexit : ∀ r < N, L (pos r) ≠ head r) : ∀ r < N, 0 < L (pos r) - head r := by
  intro r hr
  have hle : head r ≤ L (pos r) := by
    cases r with
    | zero => rw [hhead0, ← hL0]; exact hmono _ _ (Nat.zero_le _) (hposM _)
    | succ r =>
      rw [hhead r (by omega)]
      exact hmono _ _ (hcoh (Nat.le_succ r)) (hposM _)
  have := hexit r hr
  omega

/-- **Receiver progress (option (a), candidate).** Thread 0 (`u0`, poll exit states `p0`) and any
receiver thread (`u`) of one `responsible_rank` run `N` rounds of a receiver body of the shape of
`DD:451`/`DD:693`. If the stores to the tail word have non-decreasing values `L` in its
coherence order (up to store `M`), then every round of every receiver thread decreases
`num_tokens_to_recv` by at least one. The memory hypotheses: `hread` (thread 0's last poll of round
`r` reads store `pos r`), `hcoh` (read coherence), `hL0` (the word is `0` first), and
`hpub_1557_row12` (after the named barrier, every receiver thread reads back from
`shared_channel_tail_idx` the value thread 0 published, #1557 row 12). -/
theorem recv_progress (R : RecvReading σ) {pb rest : List Statement}
    (hpoll : ∀ {s p : σ} {e : Exit}, Run R.toReading s [.whileLoop pollC pb] p e →
      e = .normal ∧ R.val p headN = R.val s headN ∧ R.val p numN = R.val s numN ∧
      R.val p ridN = R.val s ridN ∧ (R.val s ridN = 0 → R.val p tailN ≠ R.val p headN))
    (hrest : ∀ {p s' : σ} {e : Exit}, Run R.toReading p rest s' e →
      e = .normal ∧ R.val s' headN = R.val s' tailN ∧
      R.val s' numN = R.val p numN - (R.val s' tailN - R.val p headN) ∧
      R.val s' ridN = R.val p ridN)
    (N M : Nat) (u0 p0 u : Nat → σ)
    (h0 : ∀ r < N, Run R.toReading (u0 r) [.whileLoop pollC pb] (p0 r) .normal ∧
      ∃ e, Run R.toReading (p0 r) rest (u0 (r + 1)) e)
    (hj : ∀ r < N, ∃ e, Run R.toReading (u r) (.whileLoop pollC pb :: rest) (u (r + 1)) e)
    (hrid0 : R.val (u0 0) ridN = 0) (hhead0 : R.val (u0 0) headN = 0)
    (hheadj : R.val (u 0) headN = 0)
    (L : Nat → Int) (hmono : ∀ i j, i ≤ j → j ≤ M → L i ≤ L j) (hL0 : L 0 = 0)
    (pos : Nat → Nat) (hcoh : Monotone pos) (hposM : ∀ r, pos r ≤ M)
    (hread : ∀ r < N, R.val (p0 r) tailN = L (pos r))
    (hpub_1557_row12 : ∀ r < N, R.val (u0 (r + 1)) tailN = R.val (p0 r) tailN ∧
      R.val (u (r + 1)) tailN = R.val (p0 r) tailN) :
    ∀ r < N, R.val (u (r + 1)) numN ≤ R.val (u r) numN - 1 := by
  -- thread 0 keeps its id, and its head is its previous read
  have hrid : ∀ r ≤ N, R.val (u0 r) ridN = 0 := by
    intro r hr
    induction r with
    | zero => exact hrid0
    | succ r ih =>
      obtain ⟨hp, e, hr'⟩ := h0 r (by omega)
      rw [(hrest hr').2.2.2, (hpoll hp).2.2.2.1, ih (by omega)]
  have hh0 : ∀ r < N, R.val (u0 (r + 1)) headN = L (pos r) := fun r hr => by
    obtain ⟨hp, e, hr'⟩ := h0 r hr
    rw [(hrest hr').2.1, (hpub_1557_row12 r hr).1, hread r hr]
  have hex : ∀ r < N, L (pos r) ≠ R.val (u0 r) headN := fun r hr => by
    obtain ⟨hp, _⟩ := h0 r hr
    obtain ⟨_, hh, _, _, hx⟩ := hpoll hp
    rw [← hread r hr, ← hh]
    exact hx (hrid r (by omega))
  have hahead := tail_ahead_upto N M L hmono hL0 pos hcoh hposM (fun r => R.val (u0 r) headN)
    hhead0 hh0 hex
  -- thread `j`: the same head as thread 0 in every round
  have hsplit : ∀ r < N, ∃ p e, Run R.toReading (u r) [.whileLoop pollC pb] p .normal ∧
      Run R.toReading p rest (u (r + 1)) e := fun r hr => by
    obtain ⟨e, h⟩ := hj r hr
    have h' : Run R.toReading (u r) ([.whileLoop pollC pb] ++ rest) (u (r + 1)) e := h
    rcases run_append h' with ⟨p, h₁, h₂⟩ | ⟨h₁, hne⟩
    · exact ⟨p, e, h₁, h₂⟩
    · exact absurd (hpoll h₁).1 hne
  have hsame : ∀ r ≤ N, R.val (u r) headN = R.val (u0 r) headN := by
    intro r hr
    cases r with
    | zero => rw [hheadj, hhead0]
    | succ r =>
      obtain ⟨p, e, _, h₂⟩ := hsplit r (by omega)
      rw [(hrest h₂).2.1, (hpub_1557_row12 r (by omega)).2, hread r (by omega), hh0 r (by omega)]
  intro r hr
  obtain ⟨p, e, h₁, h₂⟩ := hsplit r hr
  obtain ⟨_, hh, hn, _, _⟩ := hpoll h₁
  obtain ⟨_, _, hn', _⟩ := hrest h₂
  have e₁ : 0 < L (pos r) - R.val (u0 r) headN := hahead r hr
  have e₂ := (hpub_1557_row12 r hr).2
  have e₃ := hread r hr
  have e₄ := hsame r (by omega)
  omega

/-- **The receiver loop runs at most `num_tokens_to_recv` rounds**: if each of `N` rounds starts
with `num_tokens_to_recv > 0` and decreases it by at least one, then `N` is at most its value on
entry. -/
theorem recv_rounds_le (N : Nat) (num : Nat → Int) (hN : 0 < N) (hpos : ∀ r < N, 0 < num r)
    (hdec : ∀ r < N, num (r + 1) ≤ num r - 1) : (N : Int) ≤ num 0 := by
  have key : ∀ r ≤ N, num r ≤ num 0 - r := by
    intro r hr
    induction r with
    | zero => simp
    | succ r ih => have h₁ := hdec r (by omega); have h₂ := ih (by omega); push_cast; omega
  have h₁ := hpos (N - 1) (by omega)
  have h₂ := key (N - 1) (by omega)
  omega

/-! ### K25 (`DD:451`): one writer -/

theorem k25_recv_checks :
    plain (pollLd k25Recv) = Bool.true ∧ plain (pollPub k25Recv) = Bool.true ∧
    (headN ∉ writes (pollLd k25Recv) ∧ numN ∉ writes (pollLd k25Recv) ∧
      ridN ∉ writes (pollLd k25Recv) ∧ headN ∉ writes (pollPub k25Recv) ∧
      tailN ∉ writes (pollPub k25Recv) ∧ numN ∉ writes (pollPub k25Recv) ∧
      ridN ∉ writes (pollPub k25Recv)) ∧
    (headN ∉ writesL (pollBody k25Recv) ∧ numN ∉ writesL (pollBody k25Recv) ∧
      ridN ∉ writesL (pollBody k25Recv)) ∧
    plain ((k25Recv.drop 1).headD .breakLoop) = Bool.true ∧
    plain ((k25Recv.drop 2).headD .breakLoop) = Bool.true ∧
    (headN ∉ writes ((k25Recv.drop 1).headD .breakLoop) ∧
      numN ∉ writes ((k25Recv.drop 1).headD .breakLoop) ∧
      ridN ∉ writes ((k25Recv.drop 1).headD .breakLoop) ∧
      headN ∉ writes ((k25Recv.drop 2).headD .breakLoop) ∧
      numN ∉ writes ((k25Recv.drop 2).headD .breakLoop) ∧
      ridN ∉ writes ((k25Recv.drop 2).headD .breakLoop)) ∧
    (deltasL headN ((k25Recv.drop 4).take 3)).map normalOnly = some Bool.true ∧
    (deltasL headN ((k25Recv.drop 8).take 3)).map normalOnly = some Bool.true ∧
    (∀ x ∈ [headN, tailN, numN, curN, ridN],
      x ∉ writesL ((k25Recv.drop 4).take 3) ∧ x ∉ writesL ((k25Recv.drop 8).take 3)) := by
  decide +kernel

theorem k25Recv_split' :
    k25Recv = .whileLoop pollC [pollLd k25Recv, .branch neC [pollPub k25Recv, .breakLoop] []] ::
      ((k25Recv.drop 1).headD .breakLoop :: (k25Recv.drop 2).headD .breakLoop ::
        curSt :: ((k25Recv.drop 4).take 3 ++ incSt :: ((k25Recv.drop 8).take 3 ++ [decSt])))
    := by rfl

/-- **`DD:451` progress, K25 (option (a), candidate).** The sender `w` runs `M` rounds of
`DD:333–418` from `cached_channel_tail_idx = 0`; the stores to the tail word all come from
threads `(bx, tx)` that pass the store's guards (`bx % 2 = 0` of `DD:306`, warp 0 and the elected
lane of `DD:411`, under DL-152) and address the same word. By `k25_single_writer` they are one
thread, so (`horder`) store `i + 1` holds the sender's value at the end of round `i`, which does
not decrease (`k25_round_grows`). Then every receiver round decreases `num_tokens_to_recv` by at
least one. -/
theorem k25_recv_progress (R : RecvReading σ) {σ' : Type} (R' : Reading σ')
    (N M : Nat) (u0 p0 u : Nat → σ)
    (h0 : ∀ r < N, Run R.toReading (u0 r) [k25Recv.headD .breakLoop] (p0 r) .normal ∧
      ∃ e, Run R.toReading (p0 r) (k25Recv.drop 1) (u0 (r + 1)) e)
    (hj : ∀ r < N, ∃ e, Run R.toReading (u r) k25Recv (u (r + 1)) e)
    (hrid0 : R.val (u0 0) ridN = 0) (hhead0 : R.val (u0 0) headN = 0)
    (hheadj : R.val (u 0) headN = 0)
    (w : Nat → σ') (hsend : ∀ i < M, ∃ e, Run R' (w i) k25Outer (w (i + 1)) e)
    (hw0 : R'.val (w 0) tailN = 0)
    (ℓ P : Nat) (hP : 32 ∣ P) (writer : Nat → Nat × Nat) (ch pe : Nat)
    (hguard : ∀ i, (writer i).1 % 2 = 0 ∧ ((writer i).2 % P) / 32 = 0 ∧
      Scale.WarpOps.elected 32 ℓ (writer i).2 = Bool.true ∧ (writer i).1 / 2 = ch ∧
      (writer i).2 / P = pe)
    (L : Nat → Int) (hL0 : L 0 = 0)
    (horder : (∀ i, writer i = writer 0) → ∀ i < M, L (i + 1) = R'.val (w (i + 1)) tailN)
    (pos : Nat → Nat) (hcoh : Monotone pos) (hposM : ∀ r, pos r ≤ M)
    (hread : ∀ r < N, R.val (p0 r) tailN = L (pos r))
    (hpub_1557_row12 : ∀ r < N, R.val (u0 (r + 1)) tailN = R.val (p0 r) tailN ∧
      R.val (u (r + 1)) tailN = R.val (p0 r) tailN) :
    ∀ r < N, R.val (u (r + 1)) numN ≤ R.val (u r) numN - 1 := by
  obtain ⟨c₁, c₂, c₃, cb, c₄, c₅, c₆, c₇, c₈, c₉⟩ := k25_recv_checks
  obtain ⟨_, a₁, b₁⟩ := exists_of_map c₇
  obtain ⟨_, a₂, b₂⟩ := exists_of_map c₈
  -- one writer
  have hone : ∀ i, writer i = writer 0 := fun i => by
    obtain ⟨g₁, g₂, g₃, g₄, g₅⟩ := hguard i
    obtain ⟨k₁, k₂, k₃, k₄, k₅⟩ := hguard 0
    obtain ⟨hb, ht⟩ := k25_single_writer ℓ hP g₁ k₁ g₂ k₂ g₃ k₃ (by rw [g₄, k₄]) (by rw [g₅, k₅])
    exact Prod.ext hb ht
  have hL : ∀ i ≤ M, L i = R'.val (w i) tailN := fun i hi => by
    cases i with
    | zero => rw [hL0, hw0]
    | succ i => exact horder hone i (by omega)
  have hmono : ∀ i j, i ≤ j → j ≤ M → L i ≤ L j := fun i j hij hj => by
    rw [hL i (by omega), hL j hj]
    exact round_values_mono R' k25Outer (fun h => k25_round_grows R' h) w M
      (fun r hr => hsend r hr) i j hij hj
  have hsplit := k25Recv_split'
  rw [hsplit] at hj
  have hhd : k25Recv.headD .breakLoop =
      .whileLoop pollC [pollLd k25Recv, .branch neC [pollPub k25Recv, .breakLoop] []] := by rfl
  have hdr : k25Recv.drop 1 = (k25Recv.drop 1).headD .breakLoop ::
      (k25Recv.drop 2).headD .breakLoop :: curSt :: ((k25Recv.drop 4).take 3 ++
        incSt :: ((k25Recv.drop 8).take 3 ++ [decSt])) := by rfl
  rw [hhd, hdr] at h0
  exact recv_progress R (pb := [pollLd k25Recv, .branch neC [pollPub k25Recv, .breakLoop] []])
    (fun h => poll_run c₁ c₂ c₃ cb h) (fun h => rest_run c₄ c₅ c₆ ⟨a₁, b₁, a₂, b₂⟩ c₉ h)
    N M u0 p0 u h0 hj hrid0 hhead0 hheadj L hmono hL0 pos hcoh hposM hread hpub_1557_row12

/-! ### K26 (`DD:693`): several writers, ordered by the named barrier -/

theorem k26_recv_checks :
    plain (pollLd k26Recv) = Bool.true ∧ plain (pollPub k26Recv) = Bool.true ∧
    (headN ∉ writes (pollLd k26Recv) ∧ numN ∉ writes (pollLd k26Recv) ∧
      ridN ∉ writes (pollLd k26Recv) ∧ headN ∉ writes (pollPub k26Recv) ∧
      tailN ∉ writes (pollPub k26Recv) ∧ numN ∉ writes (pollPub k26Recv) ∧
      ridN ∉ writes (pollPub k26Recv)) ∧
    (headN ∉ writesL (pollBody k26Recv) ∧ numN ∉ writesL (pollBody k26Recv) ∧
      ridN ∉ writesL (pollBody k26Recv)) ∧
    plain ((k26Recv.drop 1).headD .breakLoop) = Bool.true ∧
    plain ((k26Recv.drop 2).headD .breakLoop) = Bool.true ∧
    (headN ∉ writes ((k26Recv.drop 1).headD .breakLoop) ∧
      numN ∉ writes ((k26Recv.drop 1).headD .breakLoop) ∧
      ridN ∉ writes ((k26Recv.drop 1).headD .breakLoop) ∧
      headN ∉ writes ((k26Recv.drop 2).headD .breakLoop) ∧
      numN ∉ writes ((k26Recv.drop 2).headD .breakLoop) ∧
      ridN ∉ writes ((k26Recv.drop 2).headD .breakLoop)) ∧
    (deltasL headN ((k26Recv.drop 4).take 2)).map normalOnly = some Bool.true ∧
    (deltasL headN ((k26Recv.drop 7).take 3)).map normalOnly = some Bool.true ∧
    (∀ x ∈ [headN, tailN, numN, curN, ridN],
      x ∉ writesL ((k26Recv.drop 4).take 2) ∧ x ∉ writesL ((k26Recv.drop 7).take 3)) := by
  decide +kernel

/-- **`DD:693` progress, K26 (option (a), candidate, conditional).** Store `i + 1` to the tail word
is made by thread `writer i` at the end of its sender round `rnd i` (`hstore`, fact 2). The
named barrier `DD:652` orders the stores of round `k` before those of round `k + 1` in the word's
coherence order (`hround_1557_row1`, from the #1557 release/acquire reading of
`T.sync_threads(id, n)`, row 1 `namedBarrier_eq`). With `huniform` (all writers hold the same
`cached_channel_tail_idx` at the end of each round), which is **not** barrier semantics and is
not proved, every receiver round decreases `num_tokens_to_recv` by at least one. -/
theorem k26_recv_progress (R : RecvReading σ) {σ' : Type} (R' : Reading σ')
    (N M : Nat) (u0 p0 u : Nat → σ)
    (h0 : ∀ r < N, Run R.toReading (u0 r) [k26Recv.headD .breakLoop] (p0 r) .normal ∧
      ∃ e, Run R.toReading (p0 r) (k26Recv.drop 1) (u0 (r + 1)) e)
    (hj : ∀ r < N, ∃ e, Run R.toReading (u r) k26Recv (u (r + 1)) e)
    (hrid0 : R.val (u0 0) ridN = 0) (hhead0 : R.val (u0 0) headN = 0)
    (hheadj : R.val (u 0) headN = 0)
    (Rounds : Nat) (w : Nat → Nat → σ')
    (hsend : ∀ a, ∀ k < Rounds, ∃ e, Run R' (w a k) k26Outer (w a (k + 1)) e)
    (hw0 : ∀ a, R'.val (w a 0) tailN = 0)
    (writer rnd : Nat → Nat) (hrnd : ∀ i < M, rnd i < Rounds)
    (L : Nat → Int) (hL0 : L 0 = 0)
    (hstore : ∀ i < M, L (i + 1) = R'.val (w (writer i) (rnd i + 1)) tailN)
    (hround_1557_row1 : ∀ i j, i ≤ j → j < M → rnd i ≤ rnd j)
    (huniform : ∀ a b, ∀ k ≤ Rounds, R'.val (w a k) tailN = R'.val (w b k) tailN)
    (pos : Nat → Nat) (hcoh : Monotone pos) (hposM : ∀ r, pos r ≤ M)
    (hread : ∀ r < N, R.val (p0 r) tailN = L (pos r))
    (hpub_1557_row12 : ∀ r < N, R.val (u0 (r + 1)) tailN = R.val (p0 r) tailN ∧
      R.val (u (r + 1)) tailN = R.val (p0 r) tailN) :
    ∀ r < N, R.val (u (r + 1)) numN ≤ R.val (u r) numN - 1 := by
  obtain ⟨c₁, c₂, c₃, cb, c₄, c₅, c₆, c₇, c₈, c₉⟩ := k26_recv_checks
  obtain ⟨_, a₁, b₁⟩ := exists_of_map c₇
  obtain ⟨_, a₂, b₂⟩ := exists_of_map c₈
  have hm0 : ∀ k₁ k₂, k₁ ≤ k₂ → k₂ ≤ Rounds →
      R'.val (w 0 k₁) tailN ≤ R'.val (w 0 k₂) tailN := fun k₁ k₂ h h' =>
    round_values_mono R' k26Outer (fun h => k26_round_grows R' h) (w 0) Rounds
      (fun k hk => hsend 0 k hk) k₁ k₂ h h'
  have hL : ∀ i < M, L (i + 1) = R'.val (w 0 (rnd i + 1)) tailN := fun i hi => by
    rw [hstore i hi, huniform _ 0 _ (by have := hrnd i hi; omega)]
  have hmono : ∀ i j, i ≤ j → j ≤ M → L i ≤ L j := fun i j hij hj => by
    cases j with
    | zero => obtain rfl : i = 0 := by omega
              exact le_refl _
    | succ j =>
      rw [hL j (by omega)]
      cases i with
      | zero =>
        rw [hL0, ← hw0 0]
        exact hm0 _ _ (Nat.zero_le _) (by have := hrnd j (by omega); omega)
      | succ i =>
        rw [hL i (by omega)]
        exact hm0 _ _ (by have := hround_1557_row1 i j (by omega) (by omega); omega)
          (by have := hrnd j (by omega); omega)
  have hsplit : k26Recv = .whileLoop pollC [pollLd k26Recv, .branch neC [pollPub k26Recv,
      .breakLoop] []] :: ((k26Recv.drop 1).headD .breakLoop :: (k26Recv.drop 2).headD .breakLoop ::
        curSt :: ((k26Recv.drop 4).take 2 ++ incSt :: ((k26Recv.drop 7).take 3 ++ [decSt]))) := by
    rfl
  rw [hsplit] at hj
  have hhd : k26Recv.headD .breakLoop =
      .whileLoop pollC [pollLd k26Recv, .branch neC [pollPub k26Recv, .breakLoop] []] := by rfl
  have hdr : k26Recv.drop 1 = (k26Recv.drop 1).headD .breakLoop ::
      (k26Recv.drop 2).headD .breakLoop :: curSt :: ((k26Recv.drop 4).take 2 ++
        incSt :: ((k26Recv.drop 7).take 3 ++ [decSt])) := by rfl
  rw [hhd, hdr] at h0
  exact recv_progress R (pb := [pollLd k26Recv, .branch neC [pollPub k26Recv, .breakLoop] []])
    (fun h => poll_run c₁ c₂ c₃ cb h) (fun h => rest_run c₄ c₅ c₆ ⟨a₁, b₁, a₂, b₂⟩ c₉ h)
    N M u0 p0 u h0 hj hrid0 hhead0 hheadj L hmono hL0 pos hcoh hposM hread hpub_1557_row12

end VeriTile.Bench.TileScaleDeepEPV1.TokenLoops
