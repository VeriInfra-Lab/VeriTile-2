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
round. Round 4 derives `huniform` (section 24): `is_token_in_rank` is read-only in K26
(`k26_is_token_in_rank_read_only`), and `run_uniform` shows that two sender threads starting the
token loop in agreement stay in agreement (`k26_uniform_rounds`). `k26_recv_progress` now takes
the memory lemma (`hkeep`, `hread_only`) and the loop-entry agreement `hentry` in place of
`huniform`; the earlier statement is kept as `k26_recv_progress_of_uniform`.

**Round 5 (section 25).** Both premises are proved for the executor reading:
`k26_read_only_read` (no constructor premise is needed) and `k26_sender_keep`, on the leaves of the
sender round, under the input requirement `K26DistinctViews` (the storage map gives `send_head`
and `is_token_in_rank` different labels). Four calls of the sender round
have no local contract, so the executor refuses them (`exec_invoke_refused`); since #2934
`T.sync_warp()` steps as a no-op (`exec_sync_warp_frame`). The same section shows that the
executor reading has no run of the sender round from the elected lane
(`exec_k26_elected_no_round`: its branch enters the refused `T.wait_ge`), so `hsend` forces
`Rounds = 0` once some thread starts as the elected lane (`exec_k26_rounds_zero`).

**Not proved.**
- `K26ReadOnlyKeep` as stated in section 24 (every statement that does not name
  `is_token_in_rank`) is not proved and is false in general: a frame may bind another name to the
  region of `V`. Section 25 proves the restricted form `k26_sender_keep` instead.
- A reading on which the sender round runs: on `execReading` it has no run (section 25), so the
  executor-reading theorems for the sender round hold only at round 0.
- `hentry`: the sender threads of one channel enter the token loop with the same token range,
  `num_max_send_tokens`, `cached_channel_tail_idx` and `responsible_rank`; the prefix before the
  loop is not run here (and has no run on `execReading` either, section 25).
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
theorem k26_recv_progress_of_uniform (R : RecvReading σ) {σ' : Type} (R' : Reading σ')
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

/-! ## 24. `huniform` from the read-only input (round 4)

`is_token_in_rank` is read-only in K26: no statement of `cached_dispatch_main` writes it or
passes it to a call (`k26_is_token_in_rank_read_only`, the footprint lemma). The sender threads of
one channel then run the same token rounds: `run_uniform` is a relational analysis over two runs
of one list, and `k26_round_uniform` / `k26_uniform_rounds` apply it to the sender round, so the
writers of one tail word hold the same `cached_channel_tail_idx` at every round end.

What the reading must give is stated as two premises (the memory lemma, not proved here):
- `hkeep`: a step that neither writes `is_token_in_rank` nor passes it to a call keeps the
  invariant `Inv` (the buffer holds its launch value);
- `hread_only`: under `Inv`, two states that agree on the token-round scalars read
  `not is_token_in_rank[token_idx, responsible_rank]` alike.
-/

mutual
/-- The names passed to a call, at any depth. -/
def callRefsS : Statement → List Name
  | .invoke _ args => Params.argumentsRefs args
  | .branch _ a b => callRefsL a ++ callRefsL b
  | .loop _ _ _ b | .kernel _ _ b | .role _ b | .whileLoop _ b => callRefsL b
  | _ => []
def callRefsL : List Statement → List Name
  | [] => []
  | s :: ss => callRefsS s ++ callRefsL ss
end

/-- `n` is neither written by `st` (at any depth, `T.ld` result operands included) nor passed to
a call in it. -/
def noWriteTo (n : Name) (st : Statement) : Bool :=
  !(writes st).contains n && !(callRefsS st).contains n

mutual
/-- The leaves a `Run` steps: it descends into `if` and `while`, not into `for`. -/
def rleavesS : Statement → List Statement
  | .branch _ a b => rleavesL a ++ rleavesL b
  | .whileLoop _ b => rleavesL b
  | .continueLoop => []
  | .breakLoop => []
  | st => [st]
def rleavesL : List Statement → List Statement
  | [] => []
  | s :: ss => rleavesS s ++ rleavesL ss
end

/-- **Footprint lemma (K26).** No statement of `cached_dispatch_main` writes `is_token_in_rank`
or passes it to a call, and neither does any leaf of the sender round. -/
theorem k26_is_token_in_rank_read_only :
    (leavesL (primBody VeriTile.Bench.References.CachedDispatchPatched.programP1)).all
      (noWriteTo `is_token_in_rank) = Bool.true ∧
    (rleavesL k26Outer).all (noWriteTo `is_token_in_rank) = Bool.true := by decide +kernel

theorem rleaves_cons_plain {st : Statement} {ss : List Statement} (hp : plain st = Bool.true) :
    rleavesL (st :: ss) = st :: rleavesL ss := by
  cases st <;> simp_all [plain, rleavesL, rleavesS]

/-- A run keeps `Inv` when every leaf it can step keeps it (round 5: any leaf predicate `ok`;
round 4 used `noWriteTo n`). -/
theorem run_keeps {R : Reading σ} {Inv : σ → Prop} {ok : Statement → Bool}
    (hkeep : ∀ s st s', ok st = Bool.true → R.leaf s st s' → Inv s → Inv s')
    {s s' : σ} {l : List Statement} {e : Exit} (h : Run R s l s' e)
    (hl : (rleavesL l).all ok = Bool.true) (hs : Inv s) : Inv s' := by
  induction h with
  | nil => exact hs
  | leaf hp hl' _ ih =>
    rw [rleaves_cons_plain hp] at hl
    simp only [List.all_cons, Bool.and_eq_true] at hl
    exact ih hl.2 (hkeep _ _ _ hl.1 hl' hs)
  | branch b _ _ _ ih₁ ih₂ =>
    simp only [rleavesL, rleavesS, List.all_append, Bool.and_eq_true] at hl
    exact ih₂ hl.2 (ih₁ (by cases b <;> simp [hl.1.1, hl.1.2]) hs)
  | branchJump b _ _ _ ih =>
    simp only [rleavesL, rleavesS, List.all_append, Bool.and_eq_true] at hl
    exact ih (by cases b <;> simp [hl.1.1, hl.1.2]) hs
  | cont => exact hs
  | brk => exact hs
  | whileDone _ _ ih =>
    simp only [rleavesL, rleavesS, List.all_append, Bool.and_eq_true] at hl
    exact ih hl.2 hs
  | whileRound _ _ _ _ ih₁ ih₂ =>
    have hl' := hl
    simp only [rleavesL, rleavesS, List.all_append, Bool.and_eq_true] at hl'
    exact ih₂ hl (ih₁ hl'.1 hs)
  | whileBreak _ _ _ ih₁ ih₂ =>
    simp only [rleavesL, rleavesS, List.all_append, Bool.and_eq_true] at hl
    exact ih₂ hl.2 (ih₁ hl.1 hs)

/-- Two states agree on the names `U`. -/
def Agree (R : Reading σ) (U : List Name) (s t : σ) : Prop := ∀ x ∈ U, R.val s x = R.val t x

/-- Conditions two `U`-agreeing states read alike: `a < b` on names of `U`, `and` of such, or a
condition `pm` selects. -/
def uniC (U : List Name) (pm : Value → Bool) : Value → Bool
  | .binary .lt (.ident a) (.ident b) => U.contains a && U.contains b
  | .binary .and p q => uniC U pm p && uniC U pm q
  | c => pm c

/-- `x += n` or `x = n` with a literal `n`. -/
def litWrite : Statement → Bool
  | .update (.variable _) .add (.integer _) => Bool.true
  | .assign (.variable _) (.integer _) => Bool.true
  | _ => Bool.false

def uniLeaf (U : List Name) (st : Statement) : Bool :=
  U.all (fun x => !(writes st).contains x) || litWrite st

/-- A name nothing here writes, for the `normalOnly` checks of `uniS`. -/
def probeN : Name := `uniform_probe

mutual
/-- Two runs of the statement from `U`-agreeing states end `U`-agreeing: its writes to `U` are
literal, and each `if` either has a condition read alike or writes no name of `U` and has no
`break` or `continue`. -/
def uniS (U : List Name) (pm : Value → Bool) : Statement → Bool
  | .branch c yes no =>
    (uniC U pm c && uniL U pm yes && uniL U pm no) ||
    (U.all (fun x => !(writesL yes).contains x && !(writesL no).contains x) &&
      decide ((deltasL probeN yes).map normalOnly = some Bool.true) &&
      decide ((deltasL probeN no).map normalOnly = some Bool.true))
  | .whileLoop c b => uniC U pm c && uniL U pm b
  | .continueLoop => Bool.true
  | .breakLoop => Bool.true
  | st => uniLeaf U st
def uniL (U : List Name) (pm : Value → Bool) : List Statement → Bool
  | [] => Bool.true
  | st :: ss => uniS U pm st && uniL U pm ss
end

theorem uniC_det {R : Reading σ} {U : List Name} {pm : Value → Bool} {Inv : σ → Prop}
    (hmem : ∀ c s t b b', pm c = Bool.true → Inv s → Inv t → Agree R U s t → R.test s c b →
      R.test t c b' → b = b')
    (c : Value) : uniC U pm c = Bool.true → ∀ s t b b', Inv s → Inv t → Agree R U s t →
      R.test s c b → R.test t c b' → b = b' := by
  fun_induction uniC U pm c with
  | case1 a x =>
    intro h s t b b' _ _ ha hs ht
    simp at h
    rw [test_lt_ident] at hs ht
    rw [hs, ht, ha a h.1, ha x h.2]
  | case2 p q ihp ihq =>
    intro h s t b b' i₁ i₂ ha hs ht
    simp only [Bool.and_eq_true] at h
    obtain ⟨bp, bq, hp, hq, rfl⟩ := (R.test_and _ _ _ _).mp hs
    obtain ⟨bp', bq', hp', hq', rfl⟩ := (R.test_and _ _ _ _).mp ht
    rw [ihp h.1 s t bp bp' i₁ i₂ ha hp hp', ihq h.2 s t bq bq' i₁ i₂ ha hq hq']
  | case3 c =>
    intro h s t b b' i₁ i₂ ha hs ht
    exact hmem c s t b b' h i₁ i₂ ha hs ht

theorem uniS_plain {U : List Name} {pm : Value → Bool} {st : Statement}
    (hp : plain st = Bool.true) : uniS U pm st = uniLeaf U st := by
  cases st <;> simp_all [plain, uniS]

theorem litWrite_cases {st : Statement} (h : litWrite st = Bool.true) :
    (∃ y n, st = .update (.variable y) .add (.integer n)) ∨
      (∃ y n, st = .assign (.variable y) (.integer n)) := by
  unfold litWrite at h
  split at h
  · exact .inl ⟨_, _, rfl⟩
  · exact .inr ⟨_, _, rfl⟩
  · cases h

theorem leaf_agree {R : Reading σ} {U : List Name} {st : Statement} {s t s₁ t₁ : σ}
    (hu : uniLeaf U st = Bool.true) (h₁ : R.leaf s st s₁) (h₂ : R.leaf t st t₁)
    (ha : Agree R U s t) : Agree R U s₁ t₁ := by
  intro x hx
  unfold uniLeaf at hu
  simp only [Bool.or_eq_true] at hu
  rcases hu with hw | hw
  · have hxw : x ∉ writes st := by
      have := List.all_eq_true.mp hw x hx
      simpa using this
    rw [R.frame _ _ _ _ h₁ hxw, R.frame _ _ _ _ h₂ hxw]
    exact ha x hx
  · rcases litWrite_cases hw with ⟨y, n, rfl⟩ | ⟨y, n, rfl⟩
    · by_cases hxy : x = y
      · subst hxy
        rw [R.add _ _ _ _ _ h₁ (R.eval_int _ _), R.add _ _ _ _ _ h₂ (R.eval_int _ _), ha x hx]
      · have hxw : x ∉ writes (.update (.variable y) .add (.integer n)) := by
          simp [writes, Params.writtenNames, ldS, Params.placeTargets, Params.placeCoords,
            Params.valueCoords, hxy]
        rw [R.frame _ _ _ _ h₁ hxw, R.frame _ _ _ _ h₂ hxw]
        exact ha x hx
    · by_cases hxy : x = y
      · subst hxy
        rw [R.assign _ _ _ _ _ h₁ (R.eval_int _ _), R.assign _ _ _ _ _ h₂ (R.eval_int _ _)]
      · have hxw : x ∉ writes (.assign (.variable y) (.integer n)) := by
          simp [writes, Params.writtenNames, ldS, Params.placeTargets, Params.placeCoords,
            Params.valueCoords, hxy]
        rw [R.frame _ _ _ _ h₁ hxw, R.frame _ _ _ _ h₂ hxw]
        exact ha x hx

theorem arm_all {ok : Statement → Bool} {yes no : List Statement}
    (hy : (rleavesL yes).all ok = Bool.true)
    (hn : (rleavesL no).all ok = Bool.true) (b : Bool) :
    (rleavesL (if b then yes else no)).all ok = Bool.true := by
  cases b <;> first | exact hn | exact hy

theorem arm_uni {U : List Name} {pm : Value → Bool} {yes no : List Statement}
    (hy : uniL U pm yes = Bool.true) (hn : uniL U pm no = Bool.true) (b : Bool) :
    uniL U pm (if b then yes else no) = Bool.true := by
  cases b <;> first | exact hn | exact hy

theorem arm_frame {R : Reading σ} {U : List Name} {yes no : List Statement} {s s₁ : σ} {e : Exit}
    (hU : U.all (fun x => !(writesL yes).contains x && !(writesL no).contains x) = Bool.true)
    (b : Bool) (h : Run R s (if b then yes else no) s₁ e) : ∀ x ∈ U, R.val s₁ x = R.val s x := by
  intro x hx
  have := List.all_eq_true.mp hU x hx
  simp at this
  cases b
  · exact run_frame h this.2
  · exact run_frame h this.1

theorem arm_normal {R : Reading σ} {yes no : List Statement} {s s₁ : σ} {e : Exit}
    (hy : (deltasL probeN yes).map normalOnly = some Bool.true)
    (hn : (deltasL probeN no).map normalOnly = some Bool.true)
    (b : Bool) (h : Run R s (if b then yes else no) s₁ e) : e = .normal := by
  cases b
  · obtain ⟨A, hA, hnA⟩ := exists_of_map hn; exact run_normal (by simpa using h) hA hnA
  · obtain ⟨A, hA, hnA⟩ := exists_of_map hy; exact run_normal (by simpa using h) hA hnA

/-- **Two runs of one list from `U`-agreeing states end `U`-agreeing, with the same exit**, when
`uniL` accepts the list, every leaf keeps `Inv`, and the conditions `pm` selects are read alike
under `Inv` (`hmem`). -/
theorem run_uniform {R : Reading σ} {U : List Name} {pm : Value → Bool} {Inv : σ → Prop}
    {ok : Statement → Bool}
    (hmem : ∀ c s t b b', pm c = Bool.true → Inv s → Inv t → Agree R U s t → R.test s c b →
      R.test t c b' → b = b')
    (hkeep : ∀ s st s', ok st = Bool.true → R.leaf s st s' → Inv s → Inv s')
    {s s' : σ} {l : List Statement} {e : Exit} (h : Run R s l s' e) :
    ∀ {t t' : σ} {e' : Exit}, Run R t l t' e' → uniL U pm l = Bool.true →
      (rleavesL l).all ok = Bool.true → Inv s → Inv t → Agree R U s t →
      Agree R U s' t' ∧ e = e' := by
  induction h with
  | nil =>
    intro t t' e' h₂ _ _ _ _ ha
    cases h₂ with
    | nil => exact ⟨ha, rfl⟩
  | leaf hp hl hr ih =>
    intro t t' e' h₂ hu hw i₁ i₂ ha
    obtain ⟨t₁, hl₂, hr₂⟩ := run_leaf_cons hp h₂
    simp only [uniL, Bool.and_eq_true] at hu
    rw [rleaves_cons_plain hp] at hw
    simp only [List.all_cons, Bool.and_eq_true] at hw
    exact ih hr₂ hu.2 hw.2 (hkeep _ _ _ hw.1 hl i₁) (hkeep _ _ _ hw.1 hl₂ i₂)
      (leaf_agree (by rw [← uniS_plain hp]; exact hu.1) hl hl₂ ha)
  | @branch s₀ s₁ s₂ c yes no ss e b ht ha₁ hr ih₁ ih₂ =>
    intro t t' e' h₂ hu hw i₁ i₂ ha
    simp only [uniL, uniS, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at hu
    simp only [rleavesL, rleavesS, List.all_append, Bool.and_eq_true] at hw
    obtain ⟨⟨hwy, hwn⟩, hws⟩ := hw
    obtain ⟨hu₁, hus⟩ := hu
    have j₁ := run_keeps hkeep ha₁ (arm_all hwy hwn b) i₁
    cases h₂ with
    | leaf hp' => simp [plain] at hp'
    | @branch _ t₁ _ _ _ _ _ _ b' ht' ha₂ hr₂ =>
      have j₂ := run_keeps hkeep ha₂ (arm_all hwy hwn b') i₂
      rcases hu₁ with ⟨⟨hc, hy⟩, hn⟩ | ⟨⟨hU, hny⟩, hnn⟩
      · have hb := uniC_det hmem c hc _ _ _ _ i₁ i₂ ha ht ht'
        subst hb
        obtain ⟨ha₃, -⟩ := ih₁ ha₂ (arm_uni hy hn b) (arm_all hwy hwn b) i₁ i₂ ha
        exact ih₂ hr₂ hus hws j₁ j₂ ha₃
      · have ha₃ : Agree R U s₁ t₁ := fun x hx => by
          rw [arm_frame hU b ha₁ x hx, arm_frame hU b' ha₂ x hx]; exact ha x hx
        exact ih₂ hr₂ hus hws j₁ j₂ ha₃
    | branchJump b' ht' ha₂ hne' =>
      rcases hu₁ with ⟨⟨hc, hy⟩, hn⟩ | ⟨⟨hU, hny⟩, hnn⟩
      · have hb := uniC_det hmem c hc _ _ _ _ i₁ i₂ ha ht ht'
        subst hb
        exact absurd (ih₁ ha₂ (arm_uni hy hn b) (arm_all hwy hwn b) i₁ i₂ ha).2.symm hne'
      · exact absurd (arm_normal hny hnn b' ha₂) hne'
  | @branchJump s₀ s₂ c yes no ss e b ht ha₁ hne ih =>
    intro t t' e' h₂ hu hw i₁ i₂ ha
    simp only [uniL, uniS, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at hu
    simp only [rleavesL, rleavesS, List.all_append, Bool.and_eq_true] at hw
    obtain ⟨⟨hwy, hwn⟩, hws⟩ := hw
    obtain ⟨hu₁, hus⟩ := hu
    rcases hu₁ with ⟨⟨hc, hy⟩, hn⟩ | ⟨⟨hU, hny⟩, hnn⟩
    · cases h₂ with
      | leaf hp' => simp [plain] at hp'
      | branch b' ht' ha₂ hr₂ =>
        have hb := uniC_det hmem c hc _ _ _ _ i₁ i₂ ha ht ht'
        subst hb
        exact absurd (ih ha₂ (arm_uni hy hn b) (arm_all hwy hwn b) i₁ i₂ ha).2 hne
      | branchJump b' ht' ha₂ hne' =>
        have hb := uniC_det hmem c hc _ _ _ _ i₁ i₂ ha ht ht'
        subst hb
        exact ih ha₂ (arm_uni hy hn b) (arm_all hwy hwn b) i₁ i₂ ha
    · exact absurd (arm_normal hny hnn b ha₁) hne
  | cont =>
    intro t t' e' h₂ _ _ _ _ ha
    cases h₂ with
    | leaf hp' => simp [plain] at hp'
    | cont => exact ⟨ha, rfl⟩
  | brk =>
    intro t t' e' h₂ _ _ _ _ ha
    cases h₂ with
    | leaf hp' => simp [plain] at hp'
    | brk => exact ⟨ha, rfl⟩
  | @whileDone s₀ s₂ c b ss e ht hr ih =>
    intro t t' e' h₂ hu hw i₁ i₂ ha
    have hu' := hu
    simp only [uniL, uniS, Bool.and_eq_true] at hu'
    have hw' := hw
    simp only [rleavesL, rleavesS, List.all_append, Bool.and_eq_true] at hw'
    cases h₂ with
    | leaf hp' => simp [plain] at hp'
    | whileDone ht' hr₂ => exact ih hr₂ hu'.2 hw'.2 i₁ i₂ ha
    | whileRound ht' =>
      exact absurd (uniC_det hmem c hu'.1.1 _ _ _ _ i₁ i₂ ha ht ht') (by decide)
    | whileBreak ht' =>
      exact absurd (uniC_det hmem c hu'.1.1 _ _ _ _ i₁ i₂ ha ht ht') (by decide)
  | @whileRound s₀ s₁ s₂ c b ss e e₁ ht hb hne hr ih₁ ih₂ =>
    intro t t' e' h₂ hu hw i₁ i₂ ha
    have hu' := hu
    simp only [uniL, uniS, Bool.and_eq_true] at hu'
    have hw' := hw
    simp only [rleavesL, rleavesS, List.all_append, Bool.and_eq_true] at hw'
    have j₁ := run_keeps hkeep hb hw'.1 i₁
    cases h₂ with
    | leaf hp' => simp [plain] at hp'
    | whileDone ht' =>
      exact absurd (uniC_det hmem c hu'.1.1 _ _ _ _ i₁ i₂ ha ht ht') (by decide)
    | whileRound ht' hb₂ hne' hr₂ =>
      obtain ⟨ha₃, _⟩ := ih₁ hb₂ hu'.1.2 hw'.1 i₁ i₂ ha
      exact ih₂ hr₂ hu hw j₁ (run_keeps hkeep hb₂ hw'.1 i₂) ha₃
    | whileBreak ht' hb₂ hr₂ =>
      exact absurd (ih₁ hb₂ hu'.1.2 hw'.1 i₁ i₂ ha).2 hne
  | @whileBreak s₀ s₁ s₂ c b ss e ht hb hr ih₁ ih₂ =>
    intro t t' e' h₂ hu hw i₁ i₂ ha
    have hu' := hu
    simp only [uniL, uniS, Bool.and_eq_true] at hu'
    have hw' := hw
    simp only [rleavesL, rleavesS, List.all_append, Bool.and_eq_true] at hw'
    have j₁ := run_keeps hkeep hb hw'.1 i₁
    cases h₂ with
    | leaf hp' => simp [plain] at hp'
    | whileDone ht' =>
      exact absurd (uniC_det hmem c hu'.1.1 _ _ _ _ i₁ i₂ ha ht ht') (by decide)
    | whileRound ht' hb₂ hne' =>
      exact absurd (ih₁ hb₂ hu'.1.2 hw'.1 i₁ i₂ ha).2.symm hne'
    | whileBreak ht' hb₂ hr₂ =>
      obtain ⟨ha₃, _⟩ := ih₁ hb₂ hu'.1.2 hw'.1 i₁ i₂ ha
      exact ih₂ hr₂ hu'.2 hw'.2 j₁ (run_keeps hkeep hb₂ hw'.1 i₂) ha₃

/-! ### K26: the writers of one word run the same token rounds -/

/-- The scalars of the token rounds. -/
def k26U : List Name :=
  [`token_idx, `token_end_idx, `num_max_send_tokens, `chunk_token_idx, `cached_channel_tail_idx,
   `responsible_rank]
/-- The same without `chunk_token_idx`, which each round allocates and sets to `0`. -/
def k26U' : List Name :=
  [`token_idx, `token_end_idx, `num_max_send_tokens, `cached_channel_tail_idx, `responsible_rank]

/-- `not is_token_in_rank[token_idx, responsible_rank]` (`DD:616`). -/
def memC : Value :=
  .not (.index `is_token_in_rank [.atIndex (.ident `token_idx), .atIndex (.ident `responsible_rank)])

def isMemC : Value → Bool
  | .not (.index n [.atIndex (.ident a), .atIndex (.ident b)]) =>
    decide (n = `is_token_in_rank) && decide (a = `token_idx) && decide (b = `responsible_rank)
  | _ => Bool.false

theorem isMemC_eq {c : Value} (h : isMemC c = Bool.true) : c = memC := by
  unfold isMemC at h
  split at h
  · simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨⟨rfl, rfl⟩, rfl⟩ := h
    rfl
  · cases h

theorem k26_uniform_checks :
    uniL k26U' (fun _ => Bool.false) (k26Outer.take 3) = Bool.true ∧
    uniL k26U isMemC (.whileLoop innerC k26Inner :: k26Outer.drop 5) = Bool.true ∧
    (deltasL probeN (k26Outer.take 3)).map normalOnly = some Bool.true ∧
    k26U'.all (fun x => !(writes (.assign (.variable `chunk_token_idx) (.integer 0))).contains x)
      = Bool.true ∧
    noWriteTo `is_token_in_rank (.assign (.variable `chunk_token_idx) (.integer 0)) = Bool.true ∧
    (rleavesL (k26Outer.take 3)).all (noWriteTo `is_token_in_rank) = Bool.true ∧
    (rleavesL (.whileLoop innerC k26Inner :: k26Outer.drop 5)).all
      (noWriteTo `is_token_in_rank) = Bool.true := by decide +kernel

theorem rleavesL_append (a b : List Statement) : rleavesL (a ++ b) = rleavesL a ++ rleavesL b := by
  induction a with
  | nil => rfl
  | cons s a ih => simp [rleavesL, ih]

/-- A predicate on the leaves of the sender round holds on each of its three parts. -/
theorem k26_ok_split {ok : Statement → Bool} (hok : (rleavesL k26Outer).all ok = Bool.true) :
    (rleavesL (k26Outer.take 3)).all ok = Bool.true ∧
    ok (.assign (.variable `chunk_token_idx) (.integer 0)) = Bool.true ∧
    (rleavesL (.whileLoop innerC k26Inner :: k26Outer.drop 5)).all ok = Bool.true := by
  have h := hok
  rw [k26Outer_split, rleavesL_append] at h
  simp only [List.all_append, Bool.and_eq_true] at h
  refine ⟨h.1, ?_, ?_⟩
  · have h2 := h.2
    simp only [rleavesL, rleavesS, List.all_append, List.all_cons, List.all_nil, Bool.and_true,
      Bool.and_eq_true] at h2
    exact h2.1
  · have h2 := h.2
    simp only [rleavesL, rleavesS, List.all_append, List.all_cons, List.all_nil, Bool.and_true,
      Bool.and_eq_true] at h2 ⊢
    exact h2.2

theorem k26U_of {x : Name} (hx : x ∈ k26U) (hc : x ≠ `chunk_token_idx) : x ∈ k26U' := by
  simp only [k26U, k26U', List.mem_cons, List.not_mem_nil, or_false] at hx ⊢
  rcases hx with h | h | h | h | h | h <;> simp_all

theorem k26U'_sub {x : Name} (hx : x ∈ k26U') : x ∈ k26U := by
  simp only [k26U, k26U', List.mem_cons, List.not_mem_nil, or_false] at hx ⊢
  rcases hx with h | h | h | h | h <;> simp [h]

/-- **One K26 sender round from two `k26U'`-agreeing states ends `k26U'`-agreeing**, given the
memory lemma (`hkeep`, `hread_only`) for the leaves `ok` accepts (round 5: any predicate that
accepts every leaf of the round, `hok`). -/
theorem k26_round_uniform {R : Reading σ} {Inv : σ → Prop} {ok : Statement → Bool}
    (hok : (rleavesL k26Outer).all ok = Bool.true)
    (hread_only : ∀ s t b b', Inv s → Inv t → Agree R k26U s t → R.test s memC b →
      R.test t memC b' → b = b')
    (hkeep : ∀ s st s', ok st = Bool.true → R.leaf s st s' → Inv s → Inv s')
    {s t s' t' : σ} {e e' : Exit} (hs : Run R s k26Outer s' e) (ht : Run R t k26Outer t' e')
    (i₁ : Inv s) (i₂ : Inv t) (ha : Agree R k26U' s t) :
    Agree R k26U' s' t' ∧ Inv s' ∧ Inv t' := by
  obtain ⟨c₁, c₂, c₃, c₄, -, -, -⟩ := k26_uniform_checks
  obtain ⟨c₆, c₅, c₇⟩ := k26_ok_split hok
  have c₈ := hok
  refine ⟨?_, run_keeps hkeep hs c₈ i₁, run_keeps hkeep ht c₈ i₂⟩
  have hm : ∀ c s t b b', isMemC c = Bool.true → Inv s → Inv t → Agree R k26U s t →
      R.test s c b → R.test t c b' → b = b' := fun c s t b b' hc => by
    rw [isMemC_eq hc]; exact hread_only s t b b'
  have hm₀ : ∀ c s t b b', (fun _ => Bool.false) c = Bool.true → Inv s → Inv t →
      Agree R k26U' s t → R.test s c b → R.test t c b' → b = b' := fun _ _ _ _ _ h => by
    cases h
  obtain ⟨A, hA, hnA⟩ := exists_of_map c₃
  rw [k26Outer_split] at hs ht
  rcases run_append hs with ⟨s₁, hs₁, hs₂⟩ | ⟨hs₁, hne⟩
  · rcases run_append ht with ⟨t₁, ht₁, ht₂⟩ | ⟨ht₁, hne⟩
    · have ha₁ := (run_uniform hm₀ hkeep hs₁ ht₁ c₁ c₆ i₁ i₂ ha).1
      have j₁ := run_keeps hkeep hs₁ c₆ i₁
      have j₂ := run_keeps hkeep ht₁ c₆ i₂
      obtain ⟨s₂, l₁, r₁⟩ := run_leaf_cons rfl hs₂
      obtain ⟨t₂, l₂, r₂⟩ := run_leaf_cons rfl ht₂
      have ha₂ : Agree R k26U s₂ t₂ := by
        intro x hx
        by_cases hxc : x = `chunk_token_idx
        · subst hxc
          rw [R.assign _ _ _ _ _ l₁ (R.eval_int _ _), R.assign _ _ _ _ _ l₂ (R.eval_int _ _)]
        · have hx' : x ∈ k26U' := k26U_of hx hxc
          have hw := List.all_eq_true.mp c₄ x hx'
          have hxw : x ∉ writes (.assign (.variable `chunk_token_idx) (.integer 0)) := by
            simpa using hw
          rw [R.frame _ _ _ _ l₁ hxw, R.frame _ _ _ _ l₂ hxw]
          exact ha₁ x hx'
      have ha₃ := (run_uniform hm hkeep r₁ r₂ c₂ c₇ (hkeep _ _ _ c₅ l₁ j₁) (hkeep _ _ _ c₅ l₂ j₂)
        ha₂).1
      intro x hx
      exact ha₃ x (k26U'_sub hx)
    · exact absurd (run_normal ht₁ hA hnA) hne
  · exact absurd (run_normal hs₁ hA hnA) hne

/-- **`huniform` from the read-only input.** Sender threads `w a` that start the token loop
agreeing on `k26U'` agree on it at every round end, so the writers of one tail word store the same
values. -/
theorem k26_uniform_rounds {R : Reading σ} {Inv : σ → Prop} {ok : Statement → Bool}
    (hok : (rleavesL k26Outer).all ok = Bool.true)
    (hread_only : ∀ s t b b', Inv s → Inv t → Agree R k26U s t → R.test s memC b →
      R.test t memC b' → b = b')
    (hkeep : ∀ s st s', ok st = Bool.true → R.leaf s st s' → Inv s → Inv s')
    (Rounds : Nat) (w : Nat → Nat → σ)
    (hsend : ∀ a, ∀ k < Rounds, ∃ e, Run R (w a k) k26Outer (w a (k + 1)) e)
    (hInv0 : ∀ a, Inv (w a 0)) (hentry : ∀ a b, Agree R k26U' (w a 0) (w b 0)) :
    ∀ a b, ∀ k ≤ Rounds, R.val (w a k) `cached_channel_tail_idx =
      R.val (w b k) `cached_channel_tail_idx := by
  have key : ∀ a b, ∀ k ≤ Rounds, Agree R k26U' (w a k) (w b k) ∧ Inv (w a k) ∧ Inv (w b k) := by
    intro a b k hk
    induction k with
    | zero => exact ⟨hentry a b, hInv0 a, hInv0 b⟩
    | succ k ih =>
      obtain ⟨ha, i₁, i₂⟩ := ih (by omega)
      obtain ⟨e₁, h₁⟩ := hsend a k (by omega)
      obtain ⟨e₂, h₂⟩ := hsend b k (by omega)
      exact k26_round_uniform hok hread_only hkeep h₁ h₂ i₁ i₂ ha
  intro a b k hk
  exact (key a b k hk).1 _ (by simp [k26U'])

/-- **`DD:693` progress, K26 (round 4).** As `k26_recv_progress_of_uniform`, with `huniform`
derived (`k26_uniform_rounds`) from the read-only `is_token_in_rank` (footprint lemma
`k26_is_token_in_rank_read_only`), the sender text, the loop-entry agreement `hentry`, and the
memory lemma stated as `hkeep` and `hread_only`. -/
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
    (Inv : σ' → Prop) (hInv0 : ∀ a, Inv (w a 0))
    (hentry : ∀ a b, Agree R' k26U' (w a 0) (w b 0))
    (hkeep : ∀ s st s', noWriteTo `is_token_in_rank st = Bool.true → R'.leaf s st s' →
      Inv s → Inv s')
    (hread_only : ∀ s t b b', Inv s → Inv t → Agree R' k26U s t → R'.test s memC b →
      R'.test t memC b' → b = b')
    (pos : Nat → Nat) (hcoh : Monotone pos) (hposM : ∀ r, pos r ≤ M)
    (hread : ∀ r < N, R.val (p0 r) tailN = L (pos r))
    (hpub_1557_row12 : ∀ r < N, R.val (u0 (r + 1)) tailN = R.val (p0 r) tailN ∧
      R.val (u (r + 1)) tailN = R.val (p0 r) tailN) :
    ∀ r < N, R.val (u (r + 1)) numN ≤ R.val (u r) numN - 1 :=
  k26_recv_progress_of_uniform R R' N M u0 p0 u h0 hj hrid0 hhead0 hheadj Rounds w hsend hw0
    writer rnd hrnd L hL0 hstore hround_1557_row1
    (k26_uniform_rounds k26_is_token_in_rank_read_only.2 hread_only hkeep Rounds w hsend hInv0
      hentry)
    pos hcoh hposM hread hpub_1557_row12


/-! ### The memory lemma in the executor reading: the open premises

The executor does not give the two facts below; they are the premises `hkeep` and `hread_only`
of `k26_uniform_rounds` for `execReading`. `K26TokenInv V σ₀` says the name `is_token_in_rank`
is bound to the view `V` and every cell of `V`'s region holds its launch value in `σ₀`.
- `K26ReadOnlyKeep` (not in the model): a step that neither writes `is_token_in_rank` by name
  nor passes it to a call keeps those cells. The model gives the cell frame only for a step's own
  write set (`Fx.Sound.frame`); it does not say that another view's index store, or the write set
  of a call's contract, avoids `V`'s region. That is a no-alias fact about the launch frame (the
  tensors bound at entry occupy distinct regions) and a fact that contract write sets lie in the
  regions of their buffer arguments.
- `K26ReadOnlyRead` (in the model, not proved here): two such states that agree on `k26U` read
  `memC` alike. It needs a names congruence for `Expr.eval` (the existing `eval_congr` covers
  memory only), and `k26U` agreement on `ival` is on `Int`, so it also needs the two threads to
  bind `token_idx` and `responsible_rank` with the same `Scalar` constructor.

Round 5 (section 25) proves (b) without the constructor premise and replaces (a) by
`k26_sender_keep`.
-/

def K26TokenInv (V : Expr.Region) (σ₀ : VeriTile.Dist.DistState)
    (s : Expr.Frame × (Name → Int)) : Prop :=
  s.1.names.lookup `is_token_in_rank = some (.region V) ∧
    ∀ p : VeriTile.Dist.Addr, p.space = V.base.space → p.region = V.base.region →
      s.1.memory.cell p = σ₀.cell p

/-- **Premise (a) as stated in round 4.** Round 5: false in general (a frame may bind another
name to the region of `V`, and an index store through it changes `V`'s cells); section 25 proves
the form the sender round needs, `k26_sender_keep`. -/
def K26ReadOnlyKeep (ctx : Exec.Context) (K : List Name) (V : Expr.Region)
    (σ₀ : VeriTile.Dist.DistState) : Prop :=
  ∀ s st s', noWriteTo `is_token_in_rank st = Bool.true → (execReading ctx K).leaf s st s' →
    K26TokenInv V σ₀ s → K26TokenInv V σ₀ s'

/-- **Premise (b).** Proved in round 5 (`k26_read_only_read`, section 25). -/
def K26ReadOnlyRead (ctx : Exec.Context) (K : List Name) (V : Expr.Region)
    (σ₀ : VeriTile.Dist.DistState) : Prop :=
  ∀ s t b b', K26TokenInv V σ₀ s → K26TokenInv V σ₀ t →
    Agree (execReading ctx K).toReading k26U s t → (execReading ctx K).test s memC b →
    (execReading ctx K).test t memC b' → b = b'

/-- `huniform` in the executor reading, from the two open premises. -/
theorem exec_k26_uniform_rounds (ctx : Exec.Context) (K : List Name) (V : Expr.Region)
    (σ₀ : VeriTile.Dist.DistState) (hkeep : K26ReadOnlyKeep ctx K V σ₀)
    (hread_only : K26ReadOnlyRead ctx K V σ₀)
    (Rounds : Nat) (w : Nat → Nat → Expr.Frame × (Name → Int))
    (hsend : ∀ a, ∀ k < Rounds, ∃ e, Run (execReading ctx K).toReading (w a k) k26Outer (w a (k + 1)) e)
    (hInv0 : ∀ a, K26TokenInv V σ₀ (w a 0))
    (hentry : ∀ a b, Agree (execReading ctx K).toReading k26U' (w a 0) (w b 0)) :
    ∀ a b, ∀ k ≤ Rounds, (execReading ctx K).val (w a k) `cached_channel_tail_idx =
      (execReading ctx K).val (w b k) `cached_channel_tail_idx :=
  k26_uniform_rounds k26_is_token_in_rank_read_only.2 hread_only hkeep Rounds w hsend hInv0 hentry

/-! ## 25. The memory lemma in the executor reading (round 5)

Round 5 proves the two premises that round 4 left open, and finds that the executor reading has
no run of the K26 sender round.

- **`K26ReadOnlyRead` is proved** (`k26_read_only_read`) for every fresh-name list that leaves out
  `token_idx` and `responsible_rank` (`k26Fresh` does, `k26Fresh_off`). No constructor premise is
  needed: `memC` reads only when both indices evaluate to `.integer` or `.int64`, and then the
  index is the integer view `ival` (`memC_ok`). The cell it reads lies in the space and region of
  `V` (`k26_select_base`), where the invariant fixes it to its launch value.
- **The memory side, restricted to the leaves of the sender round** (`k26_sender_keep`). Every
  leaf of `k26Outer` is a call with no local contract, a scalar write to a name other than
  `is_token_in_rank` and `send_head`, or the store `send_head[...] = ...` (`k26_leaves_ok`).
  - (ii) A call: the local library (`Ops.libraryAt`: copy, gemm, reductions, cumsum, fill, clear)
    has no contract for `T.wait_ge`, `T.sync_warp`, `T.put_warp`, `T.st` or `T.sync_threads`,
    and neither signature table lists them, so the executor refuses each of them
    (`exec_invoke_refused`). Their write sets lie in their buffer arguments vacuously: in this
    reading no such call steps.
  - (i) The store through `send_head` writes one cell of the view `send_head` is bound to. The
    invariant `K26SenderInv` adds that this view has another space or region label than `V`.
    At launch both are global tensors with labels `storage send_head` and
    `storage is_token_in_rank`, so the clause is the input requirement `K26DistinctViews`
    (`k26_distinct_clause`). The executor's default map is `Name.toString`, which gives the labels
    `"send_head"` and `"is_token_in_rank"`; that step is not evaluated in the kernel here
    (reduction stops in `Name.escapePart`), so for the default map it is checked by reading, not
    proved.
- **The executor reading has no run of the sender round from the elected lane**
  (`exec_k26_elected_no_round`; round 6 replaces round 5's `exec_k26_no_sender_round`, which
  #2934 made false: `T.shuffle_elect(32)` now evaluates and `T.sync_warp()` is a no-op step).
  The elected lane's branch enters `T.wait_ge`, which the executor refuses. Hence
  `exec_k26_rounds_zero`: on `execReading`, `hsend` forces `Rounds = 0` once some thread starts
  as the elected lane, and then `exec_k26_uniform_rounds_proved` is true only at round 0. The
  prefix before the loop has the same obstacle (the elected lane of warp 0 enters the refused
  `T.st`), so `hentry` cannot be derived
  from the text on this reading either. The premises proved here are about the leaf and test
  relations; they carry over to a reading in which the calls step by their cut-site semantics,
  where (ii) is a real obligation for the `T.st` and `T.put_warp` steps.
-/

open private lookupView read integer boolean assign from VeriTile.TileLang.DSL.Expr
open private assign_index from VeriTile.TileLang.Exec.Footprint

theorem k26_select_base {v d : Expr.Region} {subs : List Expr.Subscript}
    (h : v.select subs = .ok d) : d.base.space = v.base.space ∧ d.base.region = v.base.region := by
  unfold Expr.Region.select at h
  simp only [pure_bind] at h
  split at h
  · obtain ⟨r, -, h⟩ := Expr.bind_ok h
    simp only [pure, Except.pure, Except.ok.injEq] at h
    subst h
    exact ⟨rfl, rfl⟩
  · cases h

theorem read_ok_bool {f : Expr.Frame} {r : Expr.Region} {c : Bool}
    (h : read f r = Except.ok (Expr.Scalar.boolean c)) :
    r.dtype = .bool ∧ r.axes = [] ∧ (f.memory.cell r.base).readAs .bool = some c := by
  revert h
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.read
  by_cases ha : r.axes = []
  · cases hd : r.dtype <;> simp [ha, bind, Except.bind, pure, Except.pure] <;>
      (try split) <;> (try split) <;> (try split) <;> simp_all
  · simp [ha, bind, Except.bind]

/-- `memC` reads the cell of `V` at the integer views of `token_idx` and `responsible_rank`. -/
theorem memC_ok {f : Expr.Frame} {V : Expr.Region}
    (hV : f.names.lookup `is_token_in_rank = some (.region V)) {b : Bool}
    (h : Expr.eval f memC = .ok (.boolean b)) :
    ∃ r, V.select [.point (ival f `token_idx), .point (ival f `responsible_rank)] = .ok r ∧
      r.dtype = .bool ∧ r.axes = [] ∧ (f.memory.cell r.base).readAs .bool = some (!b) := by
  unfold memC at h
  simp only [Expr.eval, Expr.subscripts, lookupView, hV] at h
  rcases hx : f.names.lookup `token_idx with _ | (_ | _ | _ | _ | _) <;>
  rcases hy : f.names.lookup `responsible_rank with _ | (_ | _ | _ | _ | _) <;>
  simp [hx, hy, integer, bind, Except.bind, pure, Except.pure] at h
  all_goals
    rename_i i j
    have ex : ival f `token_idx = i := by simp [ival, hx]
    have ey : ival f `responsible_rank = j := by simp [ival, hy]
    rw [ex, ey]
    cases hs : V.select [.point i, .point j] with
    | error e => simp [hs] at h
    | ok r =>
      simp only [hs] at h
      refine ⟨r, rfl, ?_⟩
      have hr : read f r = Except.ok (Expr.Scalar.boolean !b) := by
        generalize read f r = X at h ⊢
        rcases X with _ | (_ | _ | _ | _ | _) <;> simp [boolean] at h ⊢
        simp [← h]
      obtain ⟨h1, h2, h3⟩ := read_ok_bool hr
      exact ⟨h1, h2, by simpa using h3⟩

theorem frameTest_some {f : Expr.Frame} {c : Value} {b : Bool} (h : frameTest f c = some b) :
    Expr.eval f c = .ok (.boolean b) := by
  unfold frameTest at h
  split at h <;> simp_all

theorem test_memC {ctx : Exec.Context} {K : List Name} {s : Expr.Frame × (Name → Int)} {b : Bool}
    (h : (execReading ctx K).test s memC b) : Expr.eval s.1 memC = .ok (.boolean b) := by
  have h' : frameTest s.1 memC = some b := by simpa [execReading, memC, itestG] using h
  exact frameTest_some h'

/-- **`K26ReadOnlyRead` holds** for every fresh-name list without `token_idx` and
`responsible_rank`. -/
theorem k26_read_only_read (ctx : Exec.Context) (K : List Name) (V : Expr.Region)
    (σ₀ : VeriTile.Dist.DistState) (hK : `token_idx ∉ K) (hK' : `responsible_rank ∉ K) :
    K26ReadOnlyRead ctx K V σ₀ := by
  intro s t b b' i₁ i₂ ha hs ht
  obtain ⟨r, hr, -, -, hc⟩ := memC_ok i₁.1 (test_memC hs)
  obtain ⟨r', hr', -, -, hc'⟩ := memC_ok i₂.1 (test_memC ht)
  have e₁ : ival s.1 `token_idx = ival t.1 `token_idx := by
    have := ha `token_idx (by simp [k26U])
    simpa [execReading, valP, hK] using this
  have e₂ : ival s.1 `responsible_rank = ival t.1 `responsible_rank := by
    have := ha `responsible_rank (by simp [k26U])
    simpa [execReading, valP, hK'] using this
  rw [e₁, e₂, hr'] at hr
  cases hr
  obtain ⟨hsp, hrg⟩ := k26_select_base hr'
  rw [i₁.2 _ hsp hrg] at hc
  rw [i₂.2 _ hsp hrg] at hc'
  rw [hc] at hc'
  simpa using hc'

theorem k26Fresh_off : `token_idx ∉ k26Fresh ∧ `responsible_rank ∉ k26Fresh := by decide

/-! ### Calls with no local contract -/

/-- The calls of the K26 sender round. -/
def k26CommCalls : List Name := [`T.wait_ge, `T.sync_warp, `T.put_warp, `T.st, `T.sync_threads]

/-- The calls of the sender round that neither signature table lists. Since #2934,
`T.sync_warp` is listed in TileScale mode with the no-op contract `Ops.syncWarpContract`. -/
def k26Refused : List Name := [`T.wait_ge, `T.put_warp, `T.st, `T.sync_threads]

theorem k26Refused_unlisted :
    ∀ n ∈ k26Refused, tileSignature? n = none ∧ tileSignatureAt .tileScale n = none := by
  intro n hn
  simp only [k26Refused, List.mem_cons, List.not_mem_nil, or_false] at hn
  rcases hn with rfl | rfl | rfl | rfl <;> exact ⟨rfl, rfl⟩

theorem k26CommCalls_split {n : Name} (h : n ∈ k26CommCalls) : n = `T.sync_warp ∨ n ∈ k26Refused := by
  simp only [k26CommCalls, k26Refused, List.mem_cons, List.not_mem_nil, or_false] at h ⊢
  tauto

/-- Binding `T.sync_warp` names the contract `T.sync_warp`, whatever the operands. -/
theorem sync_warp_call {mode : Mode} {args : List Argument} {call : TileOpCall}
    (h : (Statement.invoke `T.sync_warp args).tileOpAt mode = .ok call) :
    call.contract = `T.sync_warp := by
  cases mode with
  | tileLang =>
    have h₁ : tileSignature? `T.sync_warp = none := rfl
    simp [Statement.tileOpAt, Statement.tileOp, h₁, bind, Except.bind, pure, Except.pure, throw,
      throwThe, MonadExceptOf.throw, show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl] at h
  | tileScale =>
    simp only [Statement.tileOpAt, show (Mode.tileScale == Mode.tileLang) = Bool.false from rfl,
      tileSignatureAt, bind, Except.bind, pure, Except.pure, throw, throwThe,
      MonadExceptOf.throw] at h
    repeat' split at h
    all_goals first | (cases h; done) | (injection h with h; subst h; rfl) | simp_all

/-- **A successful `T.sync_warp` step leaves the frame unchanged**, in both modes and for any
operands: the only contract it can bind is `Ops.syncWarpContract` (identity effect). -/
theorem exec_sync_warp_frame (ctx : Exec.Context) {f f' : Expr.Frame} {args : List Argument}
    (h : Exec.execStmt ctx f (.invoke `T.sync_warp args) = .ok f') : f' = f := by
  rw [Exec.execStmt_invoke] at h
  obtain ⟨k, hk, h⟩ := Expr.bind_ok h
  unfold Exec.contractFor at hk
  obtain ⟨call, hc, hk⟩ := Expr.bind_ok hk
  rw [sync_warp_call hc] at hk
  simp only [Ops.libraryAt] at hk
  cases hk
  simp [Ops.Contract.run, Ops.syncWarpContract, pure, Except.pure] at h
  cases h
  rfl

/-- **The executor refuses a call that neither signature table lists**, in both modes. -/
theorem exec_invoke_refused (ctx : Exec.Context) (f f' : Expr.Frame) (n : Name)
    (args : List Argument) (h₁ : tileSignature? n = none)
    (h₂ : tileSignatureAt .tileScale n = none) :
    Exec.execStmt ctx f (.invoke n args) ≠ .ok f' := by
  rw [Exec.execStmt_invoke]
  intro h
  obtain ⟨k, hk, -⟩ := Expr.bind_ok h
  revert hk
  obtain ⟨mode, _, _, _, _, _⟩ := ctx
  cases mode <;>
    simp [Exec.contractFor, Statement.tileOpAt, Statement.tileOp, h₁, h₂, bind, Except.bind,
      pure, Except.pure, throw, throwThe, MonadExceptOf.throw,
      show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl,
      show (Mode.tileScale == Mode.tileLang) = Bool.false from rfl]

theorem exec_comm_no_leaf (ctx : Exec.Context) (K : List Name) {s s' : Expr.Frame × (Name → Int)}
    {n : Name} {args : List Argument} (hn : n ∈ k26Refused) :
    ¬ (execReading ctx K).leaf s (.invoke n args) s' := by
  intro hl
  cases hl with
  | step _ hs =>
    obtain ⟨h₁, h₂⟩ := k26Refused_unlisted n hn
    exact exec_invoke_refused ctx _ _ n args h₁ h₂ hs.1

/-! ### No run of the sender round for the elected lane on the executor reading

Since #2934, `T.shuffle_elect(32)` evaluates on `Expr.eval` (from the reserved bindings
`#thread_idx_x`, `#elect_lane` and `#block_threads`) and `T.sync_warp()` steps as a no-op. The
round-5 statement "no run for any thread" is therefore withdrawn. What remains: the elected lane
enters `T.wait_ge`, which no signature table lists, so it has no run on this local reading. The
wait belongs to the cursor. -/

def k26ElectCond : Value := .call `T.shuffle_elect [.pos (.integer 32)]

theorem k26Outer_head : ∃ args ss, k26Outer =
    .branch k26ElectCond [.invoke `T.wait_ge args] [] :: ss := ⟨_, _, rfl⟩

/-- **The executor reading has no run of the K26 sender round from a frame whose thread is the
elected lane** (`T.shuffle_elect(32)` evaluates to `True`): the branch enters `T.wait_ge`, which
the executor refuses. -/
theorem exec_k26_elected_no_round (ctx : Exec.Context) (K : List Name)
    {s s' : Expr.Frame × (Name → Int)} {e : Exit}
    (helect : frameTest s.1 k26ElectCond = some Bool.true) :
    ¬ Run (execReading ctx K).toReading s k26Outer s' e := by
  intro h
  obtain ⟨args, ss, hk⟩ := k26Outer_head
  rw [hk] at h
  have hb : ∀ b, (execReading ctx K).test s k26ElectCond b → b = Bool.true := by
    intro b hb
    have h' : frameTest s.1 k26ElectCond = some b := by
      simpa [execReading, itestG, k26ElectCond] using hb
    rw [helect] at h'
    exact (Option.some.inj h').symm
  have hw : ∀ {s₁ : Expr.Frame × (Name → Int)} {e₁ : Exit},
      ¬ Run (execReading ctx K).toReading s [.invoke `T.wait_ge args] s₁ e₁ := by
    intro s₁ e₁ hr
    cases hr with
    | leaf _ hl _ => exact exec_comm_no_leaf ctx K (by simp [k26Refused]) hl
  cases h with
  | leaf hp => simp [plain] at hp
  | branch b htest hr _ => cases hb b htest; exact hw hr
  | branchJump b htest hr _ => cases hb b htest; exact hw hr

/-- A frame for the election hypothesis of `exec_k26_elected_no_round`: thread 0 of a 256-thread block
whose elected lane is 0. -/
def k26ElectWitness : Expr.Frame :=
  ⟨VeriTile.Dist.DistState.single default,
    [(Expr.threadIdxName, .integer 0), (Expr.electLaneName, .integer 0),
     (Expr.blockThreadsName, .integer 256)], [], none⟩

-- The hypothesis `helect` holds on that frame (pre-review item 5). This is an executable check of the
-- compiled `frameTest`, not a kernel proof: `decide` is stuck on `Expr.eval`'s instance.
#guard frameTest k26ElectWitness k26ElectCond == some Bool.true

/-- On the executor reading, `hsend` holds only for `Rounds = 0` when some thread starts round 0
as the elected lane. -/
theorem exec_k26_rounds_zero (ctx : Exec.Context) (K : List Name) (Rounds : Nat)
    (w : Nat → Nat → Expr.Frame × (Name → Int))
    (hsend : ∀ a, ∀ k < Rounds, ∃ e, Run (execReading ctx K).toReading (w a k) k26Outer (w a (k + 1)) e)
    (a : Nat) (helect : frameTest (w a 0).1 k26ElectCond = some Bool.true) : Rounds = 0 := by
  rcases Nat.eq_zero_or_pos Rounds with h | h
  · exact h
  · obtain ⟨e, he⟩ := hsend a 0 h
    exact absurd he (exec_k26_elected_no_round ctx K helect)

/-! ### The memory side on the leaves of the sender round -/

/-- The leaves of the sender round: a call with no local contract, a scalar write to a name other
than `is_token_in_rank` and `send_head`, or a store through `send_head`. -/
def k26LeafOk : Statement → Bool
  | .invoke n _ => k26CommCalls.contains n
  | .assign (.variable x) _ => !([`is_token_in_rank, `send_head].contains x)
  | .update (.variable x) _ _ => !([`is_token_in_rank, `send_head].contains x)
  | .assign (.index n _) _ => n == `send_head
  | _ => Bool.false

theorem k26_leaves_ok : (rleavesL k26Outer).all k26LeafOk = Bool.true := by decide +kernel

/-- `K26TokenInv`, and the view bound to `send_head` has another space or region label than `V`. -/
def K26SenderInv (V : Expr.Region) (σ₀ : VeriTile.Dist.DistState)
    (s : Expr.Frame × (Name → Int)) : Prop :=
  K26TokenInv V σ₀ s ∧ ∀ W : Expr.Region, s.1.names.lookup `send_head = some (.region W) →
    W.base.space ≠ V.base.space ∨ W.base.region ≠ V.base.region

/-- **Input requirement `K26DistinctViews`**: the storage map gives `send_head` and
`is_token_in_rank` different region labels. -/
def K26DistinctViews (storage : Name → String) : Prop :=
  storage `send_head ≠ storage `is_token_in_rank

/-- Launch-form views (region label `storage n`) satisfy the `send_head` clause under
`K26DistinctViews`. -/
theorem k26_distinct_clause {storage : Name → String} (hd : K26DistinctViews storage)
    {V W : Expr.Region} (hV : V.base.region = ⟨storage `is_token_in_rank⟩)
    (hW : W.base.region = ⟨storage `send_head⟩) :
    W.base.space ≠ V.base.space ∨ W.base.region ≠ V.base.region := by
  refine .inr fun h => hd ?_
  rw [hV, hW] at h
  exact congrArg (·.name) h

theorem assign_lookup {f g : Expr.Frame} {dst : Place} {v : Expr.Scalar} {n : Name}
    (h : assign f dst v = .ok g) (hx : ∀ x, dst = .variable x → x ≠ n) :
    g.names.lookup n = f.names.lookup n := by
  cases dst with
  | «variable» x =>
    have hne := hx x rfl
    revert h
    unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.assign
    simp only
    intro h
    repeat' split at h
    all_goals simp_all [bind, Except.bind, pure, Except.pure]
    all_goals
      subst_vars
      have hb : (n == x) = Bool.false := by simpa using Ne.symm hne
      simp only [List.lookup, hb]
  | index m cs =>
    obtain ⟨p, c, rfl, -, -⟩ := assign_index f f.memory m cs v rfl g h
    rfl
  | unpack _ =>
    revert h
    unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.assign
    simp [throw, throwThe, MonadExceptOf.throw]

theorem step_lookup {f f' : Expr.Frame} {st : Statement} {n : Name}
    (h : Expr.step f st = .ok f') (hv : ∀ v, st ≠ .assign (.variable n) v)
    (hu : ∀ o v, st ≠ .update (.variable n) o v) (hp : ∀ ns v, st ≠ .assign (.unpack ns) v) :
    f'.names.lookup n = f.names.lookup n := by
  cases st with
  | assign dst x =>
    cases dst with
    | unpack ns => exact absurd rfl (hp ns x)
    | «variable» y =>
      simp only [Expr.step] at h
      obtain ⟨sv, -, h⟩ := Expr.bind_ok h
      exact assign_lookup h fun z hz hzn => hv x (by cases hz; rw [hzn])
    | index m cs =>
      simp only [Expr.step] at h
      obtain ⟨sv, -, h⟩ := Expr.bind_ok h
      exact assign_lookup h fun z hz => by cases hz
  | update dst o x =>
    cases dst with
    | «variable» y =>
      simp only [Expr.step] at h
      obtain ⟨old, -, h⟩ := Expr.bind_ok h
      obtain ⟨xv, -, h⟩ := Expr.bind_ok h
      obtain ⟨nv, -, h⟩ := Expr.bind_ok h
      exact assign_lookup h fun z hz hzn => hu o x (by cases hz; rw [hzn])
    | index m cs =>
      simp only [Expr.step] at h
      obtain ⟨old, -, h⟩ := Expr.bind_ok h
      obtain ⟨xv, -, h⟩ := Expr.bind_ok h
      obtain ⟨nv, -, h⟩ := Expr.bind_ok h
      exact assign_lookup h fun z hz => by cases hz
    | unpack _ => simp [Expr.step, bind, Except.bind] at h
  | _ => simp [Expr.step, throw, throwThe, MonadExceptOf.throw] at h

theorem alloc_shape {storage : Name → String} {cta : VeriTile.Dist.Cta} {f f' : Expr.Frame}
    {a : Allocation} {tid : Option Nat} {consts : List (Name × Expr.Scalar)}
    (h : Exec.allocate storage cta f a tid consts = .ok f') :
    f'.memory = f.memory ∧ ∃ r, f'.names = (a.name, .region r) :: f.names := by
  unfold Exec.allocate at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  repeat' split at h
  all_goals first
    | (cases h; done)
    | (injection h with h; subst h; exact ⟨rfl, _, rfl⟩)

theorem lookupView_ok' {f : Expr.Frame} {n : Name} {r : Expr.Region} :
    lookupView f n = .ok r → f.names.lookup n = some (.region r) := by
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.lookupView
  split <;> intro h <;> cases h; assumption

/-- A store through `send_head` misses every cell of `V` when the two views have different
labels. -/
theorem send_head_cell {f : Expr.Frame} {V : Expr.Region} {cs : List Index} {p : VeriTile.Dist.Addr}
    (hW : ∀ W : Expr.Region, f.names.lookup `send_head = some (.region W) →
      W.base.space ≠ V.base.space ∨ W.base.region ≠ V.base.region)
    (hsp : p.space = V.base.space) (hrg : p.region = V.base.region) :
    p ∉ Expr.indexCell f `send_head cs := by
  intro hp
  unfold Expr.indexCell at hp
  split at hp
  · rename_i d hd
    simp only [Set.mem_singleton_iff] at hp
    subst hp
    obtain ⟨view, hv, hd⟩ := Expr.bind_ok hd
    obtain ⟨subs, -, hd⟩ := Expr.bind_ok hd
    obtain ⟨e₁, e₂⟩ := k26_select_base hd
    rcases hW view (lookupView_ok' hv) with h | h
    · exact h (e₁ ▸ hsp)
    · exact h (e₂ ▸ hrg)
  · simp at hp

/-- **The memory lemma on the leaves of the sender round.** -/
theorem k26_sender_keep (ctx : Exec.Context) (K : List Name) (V : Expr.Region)
    (σ₀ : VeriTile.Dist.DistState) :
    ∀ s st s', k26LeafOk st = Bool.true → (execReading ctx K).leaf s st s' →
      K26SenderInv V σ₀ s → K26SenderInv V σ₀ s' := by
  intro s st s' hok hl hi
  cases hl with
  | ownSet _ _ => exact hi
  | ownInc _ => exact hi
  | @step f f' c _ _ hs =>
    obtain ⟨⟨hV, hcell⟩, hW⟩ := hi
    have hx := hs.1
    -- the names `is_token_in_rank` and `send_head` keep their bindings
    have keepN : ∀ n ∈ [`is_token_in_rank, `send_head], f'.names.lookup n = f.names.lookup n ∧
        ∀ p : VeriTile.Dist.Addr, p.space = V.base.space → p.region = V.base.region →
          f'.memory.cell p = f.memory.cell p := by
      intro n hn
      cases st with
      | invoke m args =>
        rcases k26CommCalls_split (by simpa [k26LeafOk] using hok) with rfl | hr
        · rw [exec_sync_warp_frame ctx hx]; exact ⟨rfl, fun _ _ _ => rfl⟩
        · obtain ⟨h₁, h₂⟩ := k26Refused_unlisted m hr
          exact absurd hx (exec_invoke_refused ctx f f' m args h₁ h₂)
      | assign dst v =>
        cases dst with
        | «variable» y =>
          have hy : y ∉ [`is_token_in_rank, `send_head] := by simpa [k26LeafOk] using hok
          have hne : y ≠ n := fun h => hy (h ▸ hn)
          rw [Exec.execStmt_assign] at hx
          have viaStep : Expr.step f (.assign (.variable y) v) = .ok f' →
              f'.names.lookup n = f.names.lookup n ∧
              ∀ p : VeriTile.Dist.Addr, p.space = V.base.space → p.region = V.base.region →
                f'.memory.cell p = f.memory.cell p := fun h =>
            ⟨step_lookup h (fun _ h' => by cases h'; exact hne rfl) (fun _ _ h' => by cases h')
              (fun _ _ h' => by cases h'),
             fun p _ _ => (Exec.stepFx_sound (ctx : Exec.Worker) (.assign (.variable y) v)).frame
               f f' h p (by simp [Exec.stepFx, Expr.stepWrites])⟩
          cases v with
          | call g gargs =>
            simp only at hx
            split at hx
            · rename_i a ha
              obtain ⟨hm, r, hn'⟩ := alloc_shape hx
              have han : a.name = y := by
                have := List.find?_some ha
                simpa using this
              refine ⟨?_, fun p _ _ => by rw [hm]⟩
              rw [hn', han]
              have hb : (n == y) = Bool.false := by simpa using Ne.symm hne
              simp only [List.lookup, hb]
            · exact viaStep hx
          | _ => exact viaStep hx
        | index m cs =>
          have hm : m = `send_head := by simpa [k26LeafOk] using hok
          subst hm
          rw [Exec.execStmt_assign] at hx
          change Expr.step f (.assign (.index `send_head cs) v) = .ok f' at hx
          refine ⟨step_lookup hx (fun _ h' => by cases h') (fun _ _ h' => by cases h')
            (fun _ _ h' => by cases h'),
            fun p hsp hrg => (Exec.stepFx_sound (ctx : Exec.Worker)
              (.assign (.index `send_head cs) v)).frame f f' hx p ?_⟩
          simpa [Exec.stepFx, Expr.stepWrites] using send_head_cell hW hsp hrg
        | unpack _ => simp [k26LeafOk] at hok
      | update dst o v =>
        cases dst with
        | «variable» y =>
          have hy : y ∉ [`is_token_in_rank, `send_head] := by simpa [k26LeafOk] using hok
          have hne : y ≠ n := fun h => hy (h ▸ hn)
          rw [Exec.execStmt_update] at hx
          exact ⟨step_lookup hx (fun _ h' => by cases h') (fun _ _ h' => by cases h'; exact hne rfl)
            (fun _ _ h' => by cases h'),
            fun p _ _ => (Exec.stepFx_sound (ctx : Exec.Worker) (.update (.variable y) o v)).frame
              f f' hx p (by simp [Exec.stepFx, Expr.stepWrites])⟩
        | _ => simp [k26LeafOk] at hok
      | _ => simp [k26LeafOk] at hok
    obtain ⟨h₁, hm⟩ := keepN `is_token_in_rank (by simp)
    obtain ⟨h₂, -⟩ := keepN `send_head (by simp)
    refine ⟨⟨by rw [h₁]; exact hV, fun p hsp hrg => by rw [hm p hsp hrg]; exact hcell p hsp hrg⟩,
      fun W hw => hW W (by rw [← h₂]; exact hw)⟩

/-- **`huniform` in the executor reading with both premises proved**: from `K26SenderInv` at
loop entry and the entry agreement. By `exec_k26_rounds_zero` its `hsend` holds only for
`Rounds = 0` on this reading when some thread starts as the elected lane. -/
theorem exec_k26_uniform_rounds_proved (ctx : Exec.Context) (K : List Name) (V : Expr.Region)
    (σ₀ : VeriTile.Dist.DistState) (hK : `token_idx ∉ K) (hK' : `responsible_rank ∉ K)
    (Rounds : Nat) (w : Nat → Nat → Expr.Frame × (Name → Int))
    (hsend : ∀ a, ∀ k < Rounds, ∃ e, Run (execReading ctx K).toReading (w a k) k26Outer (w a (k + 1)) e)
    (hInv0 : ∀ a, K26SenderInv V σ₀ (w a 0))
    (hentry : ∀ a b, Agree (execReading ctx K).toReading k26U' (w a 0) (w b 0)) :
    ∀ a b, ∀ k ≤ Rounds, (execReading ctx K).val (w a k) `cached_channel_tail_idx =
      (execReading ctx K).val (w b k) `cached_channel_tail_idx :=
  k26_uniform_rounds k26_leaves_ok
    (fun s t b b' i₁ i₂ => k26_read_only_read ctx K V σ₀ hK hK' s t b b' i₁.1 i₂.1)
    (k26_sender_keep ctx K V σ₀) Rounds w hsend hInv0 hentry

/-! ## #3031 F4. One positive round in a scalar reading

This is a consistency witness for the abstract progress premises. The poll load and
the shared tail read return the sender's one token. The token is selected and the
lane is elected. Other opaque leaves, including barriers and copies, stutter. No
executor, memory ordering, visibility, or progress property of hardware follows. -/
namespace OneRound

abbrev Store := Name → Int

private def number (s : Store) (v : Value) : Int := (ievalG s v).getD 0

private def guardB (s : Store) : Value → Bool
  | .binary .lt a b => decide (number s a < number s b)
  | .binary .gt a b => decide (number s b < number s a)
  | .binary .ne a b => decide (number s a ≠ number s b)
  | .binary .eq a b => decide (number s a = number s b)
  | .binary .and a b => guardB s a && guardB s b
  | .call `T.shuffle_elect _ => Bool.true
  | _ => Bool.false

private def nextVal (s : Store) (st : Statement) (x : Name) : Int :=
  match st with
  | .assign (.variable _) v => (ievalG s v).getD (if x = tailN then 1 else s x)
  | .update (.variable _) .add v => s x + number s v
  | .update (.variable _) .sub v => s x - number s v
  | .invoke `T.ld _ => if x = tailN then 1 else s x
  | _ => s x

private def advance (s : Store) (st : Statement) : Store :=
  fun x => if x ∈ writes st then nextVal s st x else s x

private def toy : RecvReading Store where
  val s := s
  eval := ievalG
  leaf s st t := t = advance s st
  test s c b := b = guardB s c
  eval_ident _ _ := by simp [ievalG]
  eval_int _ _ := by simp [ievalG]
  eval_sub _ _ _ _ _ ha hb := by simp [ievalG, ha, hb]
  eval_min _ _ _ _ _ ha hb := by simp [ievalG, ha, hb]
  test_lt _ _ _ _ _ _ ha hb := by simp [guardB, number, ha, hb]
  test_and _ _ _ _ := by simp [guardB]
  test_det _ _ _ _ h k := h.trans k.symm
  frame _ _ _ _ h hx := by rw [h]; simp [advance, hx]
  assign _ _ _ _ _ h hv := by rw [h]; simp [advance, written_assign_self, nextVal, hv]
  add _ _ _ _ _ h hv := by rw [h]; simp [advance, written_update_self, nextVal, number, hv]
  sub _ _ _ _ _ h hv := by rw [h]; simp [advance, written_update_self, nextVal, number, hv]
  test_eq _ _ _ _ _ _ ha hb := by simp [guardB, number, ha, hb]
  test_ne _ _ _ _ _ _ ha hb := by simp [guardB, number, ha, hb]
  test_gt _ _ _ _ _ _ ha hb := by simp [guardB, number, ha, hb]

-- A successful check carries the Run derivation for the exact quoted list.
private abbrev Result (s : Store) (l : List Statement) :=
  {p : Store × Exit // Run toy.toReading s l p.1 p.2}

private def trace : (n : Nat) → (s : Store) → (l : List Statement) → Option (Result s l)
  | 0, _, _ => none
  | _ + 1, s, [] => some ⟨(s, .normal), .nil s⟩
  | _ + 1, s, .breakLoop :: _ => some ⟨(s, .brk), .brk⟩
  | _ + 1, s, .continueLoop :: _ => some ⟨(s, .cont), .cont⟩
  | n + 1, s, .branch c y z :: rest => do
    let ⟨⟨t, e⟩, h⟩ ← trace n s (if guardB s c then y else z)
    if he : e = .normal then
      let ⟨p, k⟩ ← trace n t rest
      return ⟨p, .branch (guardB s c) rfl (he ▸ h) k⟩
    else return ⟨(t, e), .branchJump (guardB s c) rfl h he⟩
  | n + 1, s, .whileLoop c b :: rest => do
    if hc : guardB s c = Bool.true then
      let ⟨⟨t, e⟩, h⟩ ← trace n s b
      if he : e = .brk then
        let ⟨p, k⟩ ← trace n t rest
        return ⟨p, .whileBreak hc.symm (he ▸ h) k⟩
      else
        let ⟨p, k⟩ ← trace n t (.whileLoop c b :: rest)
        return ⟨p, .whileRound hc.symm h he k⟩
    else
      let ⟨p, k⟩ ← trace n s rest
      return ⟨p, .whileDone (Bool.eq_false_iff.mpr hc).symm k⟩
  | n + 1, s, st :: rest => do
    if hp : plain st then
      let ⟨p, k⟩ ← trace n (advance s st) rest
      return ⟨p, .leaf hp rfl k⟩
    else none

private def init (id : Int) : Store := fun x =>
  if x = ridN then id else if x ∈ [numN, `token_end_idx, `num_max_send_tokens] then 1 else 0

private def out (s : Store) (l : List Statement) : Store :=
  match trace 32 s l with
  | some p => p.val.1
  | none => s

private def normal (s : Store) (l : List Statement) : Bool :=
  match trace 32 s l with
  | some p => decide (p.val.2 = .normal)
  | none => Bool.false

private theorem checked {s : Store} {l : List Statement} (h : normal s l = Bool.true) :
    Run toy.toReading s l (out s l) .normal := by
  unfold normal at h
  unfold out
  cases ht : trace 32 s l with
  | none => simp [ht] at h
  | some p =>
    have h' : p.val.2 = .normal := by simpa [ht] using h
    exact h' ▸ p.property

private def sent (a : List Statement) (i : Nat) : Store :=
  if i = 0 then init 0 else out (init 0) a

private def polled (b : List Statement) : Store := out (init 0) [b.headD .breakLoop]

private def lead (b : List Statement) (i : Nat) : Store :=
  if i = 0 then init 0 else out (polled b) (b.drop 1)

private def peer (b : List Statement) (i : Nat) : Store :=
  if i = 0 then init 1 else out (init 1) b

-- Use different threads for the split poll and the full-body run. Require the
-- receiver guard to enter, the sender to advance its tail and both receivers
-- to consume the token. No assumption on a symbolic counter is introduced.
private def checks (a b : List Statement) : Bool :=
  normal (init 0) a && normal (init 0) [b.headD .breakLoop] &&
  normal (polled b) (b.drop 1) && normal (init 1) b &&
  guardB (init 0) outerC && guardB (init 0) recvC &&
  sent a 1 tailN == 1 && polled b tailN == 1 && lead b 1 tailN == 1 &&
  peer b 1 tailN == 1 && lead b 1 numN == 0 && peer b 1 numN == 0

set_option maxRecDepth 6000 in
set_option maxHeartbeats 2000000 in
private theorem check25 : checks k25Outer k25Recv = Bool.true := by decide +kernel

set_option maxRecDepth 6000 in
set_option maxHeartbeats 2000000 in
private theorem check26 : checks k26Outer k26Recv = Bool.true := by decide +kernel

private structure Evidence (a b : List Statement) : Prop where
  send : ∀ i < 1, ∃ e, Run toy.toReading (sent a i) a (sent a (i+1)) e
  split : ∀ i < 1, Run toy.toReading (lead b i) [b.headD .breakLoop] (polled b) .normal ∧
    ∃ e, Run toy.toReading (polled b) (b.drop 1) (lead b (i+1)) e
  receive : ∀ i < 1, ∃ e, Run toy.toReading (peer b i) b (peer b (i+1)) e
  store : ∀ i < 1, (Int.ofNat (i+1)) = sent a (i+1) tailN
  read : polled b tailN = 1
  publish : ∀ i < 1, lead b (i+1) tailN = polled b tailN ∧ peer b (i+1) tailN = polled b tailN

private theorem evidence (a b : List Statement) (h : checks a b = Bool.true) : Evidence a b := by
  simp only [checks, Bool.and_eq_true, beq_iff_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hs, hp⟩, hl⟩, hj⟩, _⟩, _⟩, ht⟩, hr⟩, hu⟩, hv⟩, _⟩, _⟩ := h
  refine ⟨?_, ?_, ?_, ?_, hr, ?_⟩ <;> intro i hi <;> have he : i = 0 := by omega
  · subst i; exact ⟨_, checked hs⟩
  · subst i; exact ⟨checked hp, _, checked hl⟩
  · subst i; exact ⟨_, checked hj⟩
  · subst i; exact ht.symm
  · subst i; exact ⟨hu.trans hr.symm, hv.trans hr.symm⟩

/-- One sender round, one store, one receiver round. Instantiates the abstract
K25 theorem with the actual quoted lists and a positive initial token count. -/
theorem k25_one_round : ∀ i < 1, peer k25Recv (i+1) numN ≤ peer k25Recv i numN - 1 := by
  have h := evidence _ _ check25
  exact k25_recv_progress toy toy.toReading 1 1 (lead k25Recv) (fun _ => polled k25Recv)
    (peer k25Recv) h.split h.receive rfl rfl rfl (sent k25Outer) h.send rfl
    0 96 (by decide) (fun _ => (0, 0)) 0 0 (fun _ => by dsimp; decide)
    Int.ofNat rfl (fun _ => h.store) (fun _ => 1) (fun _ _ _ => le_rfl)
    (fun _ => le_rfl) (fun _ _ => h.read) h.publish

/-- K26 uses identical scalar sender inputs for each writer and a single ordered store.
The selected-token test is constant in this toy reading. -/
theorem k26_one_round : ∀ i < 1, peer k26Recv (i+1) numN ≤ peer k26Recv i numN - 1 := by
  have h := evidence _ _ check26
  exact k26_recv_progress toy toy.toReading 1 1 (lead k26Recv) (fun _ => polled k26Recv)
    (peer k26Recv) h.split h.receive rfl rfl rfl 1 (fun _ => sent k26Outer) (fun _ => h.send)
    (fun _ => rfl) (fun _ => 0) (fun _ => 0) (fun _ _ => Nat.zero_lt_one)
    Int.ofNat rfl (by
      intro i hi
      have : i = 0 := by omega
      subst i
      exact h.store 0 Nat.zero_lt_one)
    (fun _ _ _ _ => le_rfl) (fun _ => True) (fun _ => trivial)
    (fun _ _ _ _ => rfl) (fun _ _ _ _ _ _ => trivial)
    (fun _ _ _ _ _ _ _ hb hb' => hb.trans hb'.symm)
    (fun _ => 1) (fun _ _ _ => le_rfl) (fun _ => le_rfl) (fun _ _ => h.read) h.publish

#print axioms k25_one_round
#print axioms k26_one_round

end OneRound

end VeriTile.Bench.TileScaleDeepEPV1.TokenLoops
