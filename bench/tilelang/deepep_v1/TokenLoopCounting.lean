import bench.tilelang.deepep_v1.intranode.References.DispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CombinePatched
import VeriTile.TileLang.Exec.Stmt

/-! # Token loops of K25, K26 and K28: progress from the loop body and the counting form

UNSIGNED, candidate (owner list 80 item 7a, list 81 item 6c; #2597).

The front end runs a local `while` only in the executor's counter form (`Exec.counterShape`:
condition `i < bound`, a final `i += 1`). None of the token loops has that form (DL-122). Owner
list 80 item 7 chose option (b): a named per-kernel rewrite into the counter form, whose
progress premise must be **proved from the loop body**, not registered.

**Loops.** The token loops are `DD:332` and `DD:343` (K25, `dispatch_main`), `DD:601` and
`DD:612` (K26, the cached dispatch), and `DC:171` (K28, the combine sender). They are found in
the quoted patched references by their conditions (§3). The receiver loops `DD:451` and `DD:693`
are not here: see "Not proved" below.

**Reading (§1).** `Reading σ` is any source reading of the scalars: a state type, an integer
view `val` of each scalar, an evaluator for the integer expressions the loops use, a condition
relation and a leaf relation. Its fields are the meaning of `<`, `and`, `-`, `T.min`, `=` and
`+=` on scalars, determinism of conditions, and the frame rule: a leaf statement whose written
names (`writes`: `Params.writtenNames` and, since round 3, every `T.ld` result operand at any
depth, the store #2804 F1 and `Cursor.resolveLd` give it) do not include `x` leaves `x`
unchanged. The arithmetic of `-`, `T.min` and `+=` is over unbounded `Int`: a reading that wraps
at int32 is not a `Reading` (`cached_channel_tail_idx += 1` breaks `add` at the wrap), while a
reading that refuses on overflow, as the executor's `Expr.eval` does, is one. Every communication call, `T.sync_warp`, the named
barrier `T.sync_threads(id, n)`, `T.shuffle_elect` and every nested `for` loop is a leaf, so the
proofs do not depend on the reading of any of them; in particular they hold for each of the
named-barrier readings (a), (b) and (c) of #1557, and for any lane `T.shuffle_elect` elects
(DL-152). `Run` is the big-step meaning of a statement list with `continue`, `break` and
unbounded `while`, over any reading.

**Proved (§2, §4).**
- `deltasL_sound`: a syntactic per-path analysis of the net change of one scalar is sound for
  every reading.
- `while_count` and `count_while`: a `while c` loop whose rounds advance `x` by at least one,
  keep `E` and an invariant, and whose condition implies `x < E`, has exactly the runs of the
  counting form: `(E - x).toNat` rounds of `if c: body` (`CountRun`). This is the shape of
  `Exec.runCounter`, which folds the body over `List.range (bound - start).toNat`.
- Per loop, the progress premise from the body (`k25_inner_progress`, `k25_outer_progress`,
  `k26_inner_progress`, `k26_outer_progress`, `k28_progress`), and the counting-form
  equivalence (`k25_outer_counting`, …).
- `countForm` is the rewrite and `k25Rewritten`, `k26Rewritten`, `k28Rewritten` apply it;
  `rewritten_counter_shape` checks that `Exec.counterShape` accepts all five rewritten loops
  with their fresh counter and bound, and `token_loops_found` that it refuses the source loops.
- `elimCont` removes the inner loops' `continue` (`DD:352–354`, `DD:621–623`); a `continue`
  would skip the counter's final increment. `k25_inner_elimCont` and `k26_inner_elimCont`
  prove every source round is a normal round of the rewritten body with the same final state.

**Premises of the progress theorems.** `num_max_send_tokens ≥ 1` (the outer loops and `DC:171`
need it; with 0 the source loops never end). It is a launch argument, not a body fact.

**Not proved.**
- `DD:451` and `DD:693` (`while num_tokens_to_recv > 0`). Each round subtracts
  `tail - head`, where `tail` is the word the poll loop `DD:452` read and `head` the receiver's
  own count. The body gives only `tail ≠ head` (the poll exit); `tail - head > 0` needs the
  sender's tail to be monotone and ahead of the receiver's head, a cross-agent fact.
  Per owner list 80 item 7a this goes back to the owner; it is not registered.
- No connection to the generated launch: the cursor still refuses a site inside a `while`
  (DL-121), so neither the source loops nor their counting forms run on `Nested.threadLaunch`.
- The poll loops (A3 clause (c), #2882) are not touched.
- `countForm` and `k25Rewritten`, `k26Rewritten`, `k28Rewritten` are only shape-checked here:
  no theorem in this module links a `CountRun` to a `Run` of the `countForm` statement (with its
  fresh counter and bound), and none nests the rewritten inner loop inside the outer body. Both
  steps are in `TokenLoopRewrite` (`count_to_countForm`, `seq_sim`, `k25_to_rewritten`, …), in
  the source-to-rewritten direction only.
-/
namespace VeriTile.Bench.TileScaleDeepEPV1.TokenLoops
open Lean VeriTile.TileLang

/-! ## 1. A source reading and the meaning of a statement list -/

inductive Exit where
  | normal | cont | brk
  deriving DecidableEq, Repr

/-- The name a `T.ld` result operand writes: `x` or the buffer of `x[..]`. -/
def placeOf : Value → List Name
  | .ident n | .index n _ => [n]
  | _ => []

/-- The `value` operand of `T.ld(src, value, ..)`, positional or by keyword. -/
def ldOut : List Argument → List Name
  | .pos _ :: .pos v :: _ => placeOf v
  | args => args.flatMap fun
    | .keyword `value v => placeOf v
    | _ => []

mutual
/-- The `T.ld` result operands of a statement, at any depth (#2804 F1: a `T.ld` result operand
is a store, `Cursor.resolveLd`). -/
def ldS : Statement → List Name
  | .invoke `T.ld args => ldOut args
  | .branch _ a b => ldL a ++ ldL b
  | .loop _ _ _ b | .kernel _ _ b | .role _ b | .whileLoop _ b => ldL b
  | _ => []
def ldL : List Statement → List Name
  | [] => []
  | s :: ss => ldS s ++ ldL ss
end

/-- The names a statement may change: `Params.writtenNames` and the `T.ld` result operands. -/
def writes (st : Statement) : List Name := Params.writtenNames st ++ ldS st

def writesL (l : List Statement) : List Name := Params.writtenList l ++ ldL l

/-- Any source reading of the scalars (see the module comment). -/
structure Reading (σ : Type) where
  val : σ → Name → Int
  eval : σ → Value → Option Int
  leaf : σ → Statement → σ → Prop
  test : σ → Value → Bool → Prop
  eval_ident : ∀ s x, eval s (.ident x) = some (val s x)
  eval_int : ∀ s (n : Nat), eval s (.integer n) = some n
  eval_sub : ∀ s a b i j, eval s a = some i → eval s b = some j →
    eval s (.binary .sub a b) = some (i - j)
  eval_min : ∀ s a b i j, eval s a = some i → eval s b = some j →
    eval s (.call `T.min [.pos a, .pos b]) = some (min i j)
  test_lt : ∀ s a b i j bb, eval s a = some i → eval s b = some j →
    (test s (.binary .lt a b) bb ↔ bb = decide (i < j))
  test_and : ∀ s p q b, test s (.binary .and p q) b ↔
    ∃ bp bq, test s p bp ∧ test s q bq ∧ b = (bp && bq)
  test_det : ∀ s c b b', test s c b → test s c b' → b = b'
  frame : ∀ s st s' x, leaf s st s' → x ∉ writes st → val s' x = val s x
  assign : ∀ s s' x v i, leaf s (.assign (.variable x) v) s' → eval s v = some i → val s' x = i
  add : ∀ s s' x v i, leaf s (.update (.variable x) .add v) s' → eval s v = some i →
    val s' x = val s x + i

/-- Statements the reading runs as one leaf. -/
def plain : Statement → Bool
  | .branch .. | .whileLoop .. | .breakLoop | .continueLoop => false
  | _ => true

variable {σ : Type}

/-- Big-step meaning of a statement list: final state and how the list was left. -/
inductive Run (R : Reading σ) : σ → List Statement → σ → Exit → Prop
  | nil (s : σ) : Run R s [] s .normal
  | leaf {s s₁ s' : σ} {st : Statement} {ss : List Statement} {e : Exit} :
      plain st = true → R.leaf s st s₁ → Run R s₁ ss s' e → Run R s (st :: ss) s' e
  | branch {s s₁ s' : σ} {c : Value} {yes no ss : List Statement} {e : Exit} (b : Bool) :
      R.test s c b → Run R s (if b then yes else no) s₁ .normal → Run R s₁ ss s' e →
      Run R s (.branch c yes no :: ss) s' e
  | branchJump {s s' : σ} {c : Value} {yes no ss : List Statement} {e : Exit} (b : Bool) :
      R.test s c b → Run R s (if b then yes else no) s' e → e ≠ .normal →
      Run R s (.branch c yes no :: ss) s' e
  | cont {s : σ} {ss : List Statement} : Run R s (.continueLoop :: ss) s .cont
  | brk {s : σ} {ss : List Statement} : Run R s (.breakLoop :: ss) s .brk
  | whileDone {s s' : σ} {c : Value} {b ss : List Statement} {e : Exit} :
      R.test s c false → Run R s ss s' e → Run R s (.whileLoop c b :: ss) s' e
  | whileRound {s s₁ s' : σ} {c : Value} {b ss : List Statement} {e e₁ : Exit} :
      R.test s c true → Run R s b s₁ e₁ → e₁ ≠ .brk →
      Run R s₁ (.whileLoop c b :: ss) s' e → Run R s (.whileLoop c b :: ss) s' e
  | whileBreak {s s₁ s' : σ} {c : Value} {b ss : List Statement} {e : Exit} :
      R.test s c true → Run R s b s₁ .brk → Run R s₁ ss s' e →
      Run R s (.whileLoop c b :: ss) s' e

/-! ## 2. Frame and the per-path change of one scalar -/

theorem notin_writesL_cons {x : Name} {st : Statement} {ss : List Statement} :
    x ∉ writesL (st :: ss) ↔ x ∉ writes st ∧ x ∉ writesL ss := by
  simp only [writesL, writes, Params.writtenList, ldL, List.mem_append, not_or]; tauto

theorem notin_writes_branch {x : Name} {c : Value} {yes no : List Statement}
    (h : x ∉ writes (.branch c yes no)) : x ∉ writesL yes ∧ x ∉ writesL no := by
  simp only [writes, writesL, Params.writtenNames, ldS, List.mem_append, not_or] at h ⊢; tauto

theorem notin_writes_while {x : Name} {c : Value} {b : List Statement}
    (h : x ∉ writes (.whileLoop c b)) : x ∉ writesL b := by
  simp only [writes, writesL, Params.writtenNames, ldS, List.mem_append, not_or] at h ⊢; tauto

/-- A list that writes no `x` keeps `x`, however it is left. -/
theorem run_frame {R : Reading σ} {x : Name} {s s' : σ} {l : List Statement} {e : Exit}
    (h : Run R s l s' e) (hx : x ∉ writesL l) : R.val s' x = R.val s x := by
  induction h with
  | nil => rfl
  | leaf _ hl _ ih =>
    obtain ⟨h₁, h₂⟩ := notin_writesL_cons.mp hx
    rw [ih h₂, R.frame _ _ _ _ hl h₁]
  | branch b _ _ _ ih₁ ih₂ =>
    obtain ⟨h₁, h₂⟩ := notin_writesL_cons.mp hx
    obtain ⟨hy, hn⟩ := notin_writes_branch h₁
    rw [ih₂ h₂, ih₁ (by cases b <;> simpa)]
  | branchJump b _ _ _ ih =>
    obtain ⟨h₁, _⟩ := notin_writesL_cons.mp hx
    obtain ⟨hy, hn⟩ := notin_writes_branch h₁
    exact ih (by cases b <;> simpa)
  | cont => rfl
  | brk => rfl
  | whileDone _ _ ih => exact ih (notin_writesL_cons.mp hx).2
  | whileRound _ _ _ _ ih₁ ih₂ =>
    rw [ih₂ hx, ih₁ (notin_writes_while (notin_writesL_cons.mp hx).1)]
  | whileBreak _ _ _ ih₁ ih₂ =>
    obtain ⟨h₁, h₂⟩ := notin_writesL_cons.mp hx
    rw [ih₂ h₂, ih₁ (notin_writes_while h₁)]


/-- `(exit, change)` pairs: one per path. -/
abbrev Deltas := List (Exit × Int)

def shift (d : Int) (r : Deltas) : Deltas := r.map fun p => (p.1, d + p.2)

/-- Sequence: a path that leaves normally continues with every path of the rest. -/
def seqA (a r : Deltas) : Deltas :=
  a.flatMap fun p => if p.1 = .normal then shift p.2 r else [p]

/-- `x += c` with a literal `c`. -/
def incOf (x : Name) : Statement → Option Int
  | .update (.variable y) .add (.integer c) => if y = x then some (c : Int) else none
  | _ => none

/-- A plain statement: no change to `x` unless it writes `x`, and then only as `x += c`. -/
def deltasPlain (x : Name) (st : Statement) : Option Deltas :=
  if x ∈ writes st then (incOf x st).map fun c => [(.normal, c)]
  else some [(.normal, 0)]

mutual
/-- The paths of one statement and the change each makes to `x`; `none` when `x` is written in
a way the analysis does not follow (a `while` that writes `x` included). -/
def deltasS (x : Name) : Statement → Option Deltas
  | .continueLoop => some [(.cont, 0)]
  | .breakLoop => some [(.brk, 0)]
  | .branch _ yes no => do
    let a ← deltasL x yes
    let b ← deltasL x no
    return a ++ b
  | .assign p v => deltasPlain x (.assign p v)
  | .annotate n sh d => deltasPlain x (.annotate n sh d)
  | .update p o v => deltasPlain x (.update p o v)
  | .invoke f as => deltasPlain x (.invoke f as)
  | .ret v => deltasPlain x (.ret v)
  | .loop bs it as b => deltasPlain x (.loop bs it as b)
  | .kernel g bs b => deltasPlain x (.kernel g bs b)
  | .role n b => deltasPlain x (.role n b)
  | .assertStatic c m => deltasPlain x (.assertStatic c m)
  | .whileLoop c b => deltasPlain x (.whileLoop c b)
def deltasL (x : Name) : List Statement → Option Deltas
  | [] => some [(.normal, 0)]
  | st :: ss => do
    let a ← deltasS x st
    let r ← deltasL x ss
    return seqA a r
end

theorem mem_seqA_normal {a r : Deltas} {d₀ d : Int} {e : Exit} (ha : (.normal, d₀) ∈ a)
    (hr : (e, d) ∈ r) : (e, d₀ + d) ∈ seqA a r := by
  simp only [seqA, List.mem_flatMap]
  exact ⟨_, ha, by simp only [if_true, shift, List.mem_map]; exact ⟨_, hr, rfl⟩⟩

theorem mem_seqA_jump {a r : Deltas} {d : Int} {e : Exit} (ha : (e, d) ∈ a) (he : e ≠ .normal) :
    (e, d) ∈ seqA a r := by
  simp only [seqA, List.mem_flatMap]
  exact ⟨_, ha, by simp [he]⟩

theorem deltasL_cons {x : Name} {st : Statement} {ss : List Statement} {A : Deltas}
    (h : deltasL x (st :: ss) = some A) :
    ∃ a r, deltasS x st = some a ∧ deltasL x ss = some r ∧ A = seqA a r := by
  simp only [deltasL] at h
  cases ha : deltasS x st with
  | none => simp [ha] at h
  | some a =>
    cases hr : deltasL x ss with
    | none => simp [ha, hr] at h
    | some r =>
      simp only [ha, hr, Option.bind_eq_bind, Option.bind_some, Option.pure_def,
        Option.some.injEq] at h
      exact ⟨a, r, rfl, rfl, h.symm⟩

theorem deltasS_branch {x : Name} {c : Value} {yes no : List Statement} {a : Deltas}
    (h : deltasS x (.branch c yes no) = some a) :
    ∃ ay an, deltasL x yes = some ay ∧ deltasL x no = some an ∧ a = ay ++ an := by
  simp only [deltasS] at h
  cases hy : deltasL x yes with
  | none => simp [hy] at h
  | some ay =>
    cases hn : deltasL x no with
    | none => simp [hy, hn] at h
    | some an =>
      simp only [hy, hn, Option.bind_eq_bind, Option.bind_some, Option.pure_def,
        Option.some.injEq] at h
      exact ⟨ay, an, rfl, rfl, h.symm⟩

theorem incOf_some {x : Name} {st : Statement} {c : Int} (h : incOf x st = some c) :
    ∃ n : Nat, st = .update (.variable x) .add (.integer n) ∧ c = n := by
  unfold incOf at h
  split at h
  · rename_i y n
    split at h
    · cases h; rename_i hy; subst hy; exact ⟨n, rfl, rfl⟩
    · cases h
  · cases h

theorem deltasPlain_sound {R : Reading σ} {x : Name} {st : Statement} {a : Deltas} {s s₁ : σ}
    (h : deltasPlain x st = some a) (hl : R.leaf s st s₁) :
    ∃ d, a = [(.normal, d)] ∧ R.val s₁ x = R.val s x + d := by
  unfold deltasPlain at h
  split at h
  · obtain ⟨c, hc, rfl⟩ := Option.map_eq_some_iff.mp h
    obtain ⟨n, rfl, rfl⟩ := incOf_some hc
    exact ⟨n, rfl, R.add _ _ _ _ _ hl (R.eval_int _ _)⟩
  · cases h
    exact ⟨0, rfl, by rw [R.frame _ _ _ _ hl ‹_›]; simp⟩

theorem deltasS_plain {R : Reading σ} {x : Name} {st : Statement} {a : Deltas} {s s₁ : σ}
    (hp : plain st = true) (h : deltasS x st = some a) (hl : R.leaf s st s₁) :
    ∃ d, a = [(.normal, d)] ∧ R.val s₁ x = R.val s x + d := by
  cases st
  all_goals first
    | exact deltasPlain_sound (by simpa only [deltasS] using h) hl
    | simp [plain] at hp

theorem deltasS_while {x : Name} {c : Value} {b : List Statement} {a : Deltas}
    (h : deltasS x (.whileLoop c b) = some a) :
    x ∉ writesL b ∧ a = [(.normal, 0)] := by
  simp only [deltasS, deltasPlain] at h
  split at h
  · obtain ⟨_, hc, _⟩ := Option.map_eq_some_iff.mp h
    simp [incOf] at hc
  · rename_i hx
    exact ⟨notin_writes_while hx, by cases h; rfl⟩

/-- **Soundness of the path analysis**, for every reading: the exit of a run and its change to
`x` are one of the computed pairs. -/
theorem deltasL_sound {R : Reading σ} {x : Name} {s s' : σ} {l : List Statement} {e : Exit}
    (h : Run R s l s' e) : ∀ {A : Deltas}, deltasL x l = some A →
      ∃ d, (e, d) ∈ A ∧ R.val s' x = R.val s x + d := by
  induction h with
  | nil => intro A hA; simp only [deltasL, Option.some.injEq] at hA; subst hA; exact ⟨0, by simp, by simp⟩
  | leaf hp hl _ ih =>
    intro A hA
    obtain ⟨a, r, ha, hr, rfl⟩ := deltasL_cons hA
    obtain ⟨d₀, rfl, h₀⟩ := deltasS_plain hp ha hl
    obtain ⟨d, hd, h₁⟩ := ih hr
    exact ⟨d₀ + d, mem_seqA_normal (by simp) hd, by rw [h₁, h₀]; ring⟩
  | @branch s₀ s₁ _ _ _ _ _ _ b _ _ _ ih₁ ih₂ =>
    intro A hA
    obtain ⟨a, r, ha, hr, rfl⟩ := deltasL_cons hA
    obtain ⟨ay, an, hy, hn, rfl⟩ := deltasS_branch ha
    obtain ⟨d, hd, h₂⟩ := ih₂ hr
    have harm : ∃ d₁, (Exit.normal, d₁) ∈ ay ++ an ∧ R.val s₁ x = R.val s₀ x + d₁ := by
      cases b
      · obtain ⟨d₁, h₁, h₁'⟩ := ih₁ hn; exact ⟨d₁, List.mem_append_right _ h₁, h₁'⟩
      · obtain ⟨d₁, h₁, h₁'⟩ := ih₁ hy; exact ⟨d₁, List.mem_append_left _ h₁, h₁'⟩
    obtain ⟨d₁, h₁, h₁'⟩ := harm
    exact ⟨d₁ + d, mem_seqA_normal h₁ hd, by rw [h₂, h₁']; ring⟩
  | branchJump b _ _ he ih =>
    intro A hA
    obtain ⟨a, r, ha, hr, rfl⟩ := deltasL_cons hA
    obtain ⟨ay, an, hy, hn, rfl⟩ := deltasS_branch ha
    cases b
    · obtain ⟨d₁, h₁, h₁'⟩ := ih hn
      exact ⟨d₁, mem_seqA_jump (List.mem_append_right _ h₁) he, h₁'⟩
    · obtain ⟨d₁, h₁, h₁'⟩ := ih hy
      exact ⟨d₁, mem_seqA_jump (List.mem_append_left _ h₁) he, h₁'⟩
  | cont =>
    intro A hA
    obtain ⟨a, r, ha, hr, rfl⟩ := deltasL_cons hA
    simp only [deltasS, Option.some.injEq] at ha; subst ha
    exact ⟨0, mem_seqA_jump (by simp) (by decide), by simp⟩
  | brk =>
    intro A hA
    obtain ⟨a, r, ha, hr, rfl⟩ := deltasL_cons hA
    simp only [deltasS, Option.some.injEq] at ha; subst ha
    exact ⟨0, mem_seqA_jump (by simp) (by decide), by simp⟩
  | whileDone _ _ ih =>
    intro A hA
    obtain ⟨a, r, ha, hr, rfl⟩ := deltasL_cons hA
    obtain ⟨_, rfl⟩ := deltasS_while ha
    obtain ⟨d, hd, h₁⟩ := ih hr
    exact ⟨0 + d, mem_seqA_normal (by simp) hd, by rw [h₁]; ring⟩
  | whileRound _ hb _ _ _ ih₂ =>
    intro A hA
    obtain ⟨a, r, ha, hr, hA'⟩ := deltasL_cons hA
    obtain ⟨hx, _⟩ := deltasS_while ha
    obtain ⟨d, hd, h₂⟩ := ih₂ hA
    exact ⟨d, hd, by rw [h₂, run_frame hb hx]⟩
  | whileBreak _ hb _ _ ih₂ =>
    intro A hA
    obtain ⟨a, r, ha, hr, rfl⟩ := deltasL_cons hA
    obtain ⟨hx, rfl⟩ := deltasS_while ha
    obtain ⟨d, hd, h₂⟩ := ih₂ hr
    exact ⟨0 + d, mem_seqA_normal (by simp) hd, by rw [h₂, run_frame hb hx]; ring⟩

/-- Every path leaves normally and does not change `x`. -/
def stays (A : Deltas) : Bool := A.all fun p => decide (p.1 = .normal) && decide (p.2 = 0)

/-- Every path leaves normally or by `continue`, and adds exactly one to `x`. -/
def unitPaths (A : Deltas) : Bool := A.all fun p => decide (p.1 ≠ .brk) && decide (p.2 = 1)

theorem run_stays {R : Reading σ} {x : Name} {s s' : σ} {l : List Statement} {e : Exit}
    {A : Deltas} (h : Run R s l s' e) (hA : deltasL x l = some A) (hs : stays A = true) :
    e = .normal ∧ R.val s' x = R.val s x := by
  obtain ⟨d, hd, h₁⟩ := deltasL_sound h hA
  have := List.all_eq_true.mp hs _ hd
  simp only [Bool.and_eq_true, decide_eq_true_eq] at this
  exact ⟨this.1, by rw [h₁, this.2]; ring⟩

theorem run_unit {R : Reading σ} {x : Name} {s s' : σ} {l : List Statement} {e : Exit}
    {A : Deltas} (h : Run R s l s' e) (hA : deltasL x l = some A) (hs : unitPaths A = true) :
    e ≠ .brk ∧ R.val s' x = R.val s x + 1 := by
  obtain ⟨d, hd, h₁⟩ := deltasL_sound h hA
  have := List.all_eq_true.mp hs _ hd
  simp only [Bool.and_eq_true, decide_eq_true_eq] at this
  exact ⟨this.1, by rw [h₁, this.2]⟩

/-! ## 3. Splitting a run at an append -/

theorem run_append {R : Reading σ} {s s' : σ} {l₁ l₂ : List Statement} {e : Exit}
    (h : Run R s (l₁ ++ l₂) s' e) :
    (∃ s₁, Run R s l₁ s₁ .normal ∧ Run R s₁ l₂ s' e) ∨ (Run R s l₁ s' e ∧ e ≠ .normal) := by
  generalize hl : l₁ ++ l₂ = l at h
  induction h generalizing l₁ with
  | nil s =>
    obtain ⟨rfl, rfl⟩ := List.append_eq_nil_iff.mp hl
    exact .inl ⟨s, .nil s, .nil s⟩
  | leaf hp hl' hr ih =>
    cases l₁ with
    | nil => subst hl; exact .inl ⟨_, .nil _, .leaf hp hl' hr⟩
    | cons st l₁ =>
      injection hl with h₁ h₂; subst h₁
      rcases ih h₂ with ⟨s₂, h₃, h₄⟩ | ⟨h₃, h₄⟩
      · exact .inl ⟨s₂, .leaf hp hl' h₃, h₄⟩
      · exact .inr ⟨.leaf hp hl' h₃, h₄⟩
  | branch b ht ha hr _ ih =>
    cases l₁ with
    | nil => subst hl; exact .inl ⟨_, .nil _, .branch b ht ha hr⟩
    | cons st l₁ =>
      injection hl with h₁ h₂; subst h₁
      rcases ih h₂ with ⟨s₂, h₃, h₄⟩ | ⟨h₃, h₄⟩
      · exact .inl ⟨s₂, .branch b ht ha h₃, h₄⟩
      · exact .inr ⟨.branch b ht ha h₃, h₄⟩
  | branchJump b ht ha he =>
    cases l₁ with
    | nil => subst hl; exact .inl ⟨_, .nil _, .branchJump b ht ha he⟩
    | cons st l₁ =>
      injection hl with h₁ h₂; subst h₁
      exact .inr ⟨.branchJump b ht ha he, he⟩
  | cont =>
    cases l₁ with
    | nil => subst hl; exact .inl ⟨_, .nil _, .cont⟩
    | cons st l₁ => injection hl with h₁ h₂; subst h₁; exact .inr ⟨.cont, by decide⟩
  | brk =>
    cases l₁ with
    | nil => subst hl; exact .inl ⟨_, .nil _, .brk⟩
    | cons st l₁ => injection hl with h₁ h₂; subst h₁; exact .inr ⟨.brk, by decide⟩
  | whileDone ht hr ih =>
    cases l₁ with
    | nil => subst hl; exact .inl ⟨_, .nil _, .whileDone ht hr⟩
    | cons st l₁ =>
      injection hl with h₁ h₂; subst h₁
      rcases ih h₂ with ⟨s₂, h₃, h₄⟩ | ⟨h₃, h₄⟩
      · exact .inl ⟨s₂, .whileDone ht h₃, h₄⟩
      · exact .inr ⟨.whileDone ht h₃, h₄⟩
  | whileRound ht hb hne hr _ ih =>
    cases l₁ with
    | nil => subst hl; exact .inl ⟨_, .nil _, .whileRound ht hb hne hr⟩
    | cons st l₁ =>
      rcases ih hl with ⟨s₂, h₃, h₄⟩ | ⟨h₃, h₄⟩
      · injection hl with h₁ h₂; subst h₁; exact .inl ⟨s₂, .whileRound ht hb hne h₃, h₄⟩
      · injection hl with h₁ h₂; subst h₁; exact .inr ⟨.whileRound ht hb hne h₃, h₄⟩
  | whileBreak ht hb hr _ ih =>
    cases l₁ with
    | nil => subst hl; exact .inl ⟨_, .nil _, .whileBreak ht hb hr⟩
    | cons st l₁ =>
      injection hl with h₁ h₂; subst h₁
      rcases ih h₂ with ⟨s₂, h₃, h₄⟩ | ⟨h₃, h₄⟩
      · exact .inl ⟨s₂, .whileBreak ht hb h₃, h₄⟩
      · exact .inr ⟨.whileBreak ht hb h₃, h₄⟩

/-! ## 4. Progress gives the counting form -/

/-- One round of `while c: b` from a state with `I` and a true condition advances `x` by at least
one, keeps `E` and `I`, and is not left by `break`. -/
def Advances (R : Reading σ) (I : σ → Prop) (c : Value) (b : List Statement) (x E : Name) : Prop :=
  ∀ s s₁ e, I s → R.test s c true → Run R s b s₁ e →
    e ≠ .brk ∧ R.val s x + 1 ≤ R.val s₁ x ∧ R.val s₁ E = R.val s E ∧ I s₁

/-- The condition implies `x < E`. -/
def Guards (R : Reading σ) (c : Value) (x E : Name) : Prop :=
  ∀ s, R.test s c true → R.val s x < R.val s E

/-- **The counting form**: `n` rounds of `if c: b`. -/
inductive CountRun (R : Reading σ) (c : Value) (b : List Statement) : Nat → σ → σ → Prop
  | zero (s : σ) : CountRun R c b 0 s s
  | skip {n : Nat} {s s' : σ} : R.test s c false → CountRun R c b n s s' →
      CountRun R c b (n + 1) s s'
  | round {n : Nat} {s s₁ s' : σ} (e : Exit) : R.test s c true → Run R s b s₁ e → e ≠ .brk →
      CountRun R c b n s₁ s' → CountRun R c b (n + 1) s s'

theorem count_skips {R : Reading σ} {c : Value} {b : List Statement} {s : σ}
    (h : R.test s c false) : ∀ n, CountRun R c b n s s
  | 0 => .zero s
  | n + 1 => .skip h (count_skips h n)

theorem count_stuck {R : Reading σ} {c : Value} {b : List Statement} {n : Nat} {s s' : σ}
    (h : CountRun R c b n s s') (hf : R.test s c false) : s' = s := by
  induction h with
  | zero => rfl
  | skip _ _ ih => exact ih hf
  | round _ ht _ _ _ _ => exact absurd (R.test_det _ _ _ _ ht hf) (by decide)

/-- **Source loop to counting form.** Every run of the source loop leaves normally with a false
condition, and is a run of the counting form with any `n ≥ E - x` rounds. -/
theorem while_count {R : Reading σ} {I : σ → Prop} {c : Value} {b : List Statement} {x E : Name}
    (hA : Advances R I c b x E) (hG : Guards R c x E) {s s' : σ} {e : Exit}
    (h : Run R s [.whileLoop c b] s' e) (hI : I s) :
    e = .normal ∧ R.test s' c false ∧ I s' ∧ R.val s x ≤ R.val s' x ∧
      R.val s' E = R.val s E ∧ (R.test s c true → R.val s x + 1 ≤ R.val s' x) ∧
      ∀ n : Nat, R.val s E - R.val s x ≤ n → CountRun R c b n s s' := by
  generalize hl : [Statement.whileLoop c b] = l at h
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
    exact ⟨rfl, ht, hI, le_refl _, rfl, fun ht' => absurd (R.test_det _ _ _ _ ht' ht) (by decide),
      fun n _ => count_skips ht n⟩
  | @whileRound s s₁ s' c' b' ss e e₁ ht hb hne hr _ ih =>
    injection hl with h₁ h₂; injection h₁ with h₃ h₄; subst h₃ h₄ h₂
    obtain ⟨_, hx₁, hE₁, hI₁⟩ := hA _ _ _ hI ht hb
    obtain ⟨he, hf, hI', hx', hE', _, hc⟩ := ih hI₁ rfl
    have hlt := hG _ ht
    refine ⟨he, hf, hI', by omega, by rw [hE', hE₁], fun _ => by omega, fun n hn => ?_⟩
    obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
    exact .round e₁ ht hb hne (hc m (by push_cast at hn; omega))
  | whileBreak ht hb =>
    injection hl with h₁ h₂; injection h₁ with h₃ h₄; subst h₃ h₄ h₂
    exact absurd rfl (hA _ _ _ hI ht hb).1

/-- **Counting form to source loop.** Conversely, `n ≥ E - x` rounds of the counting form are a
run of the source loop. -/
theorem count_while {R : Reading σ} {I : σ → Prop} {c : Value} {b : List Statement} {x E : Name}
    (hA : Advances R I c b x E) (hG : Guards R c x E)
    (htot : ∀ s, R.test s c true ∨ R.test s c false) {n : Nat} {s s' : σ}
    (h : CountRun R c b n s s') (hI : I s) (hn : R.val s E - R.val s x ≤ n) :
    Run R s [.whileLoop c b] s' .normal := by
  induction h with
  | zero s =>
    rcases htot s with ht | hf
    · have := hG _ ht; push_cast at hn; omega
    · exact .whileDone hf (.nil s)
  | skip hf hc =>
    rw [count_stuck hc hf]
    exact .whileDone hf (.nil _)
  | round e ht hb hne _ ih =>
    obtain ⟨_, hx₁, hE₁, hI₁⟩ := hA _ _ _ hI ht hb
    exact .whileRound ht hb hne (ih hI₁ (by push_cast at hn ⊢; omega))

/-- Both directions at `n = (E - x).toNat`. -/
theorem while_iff_count {R : Reading σ} {I : σ → Prop} {c : Value} {b : List Statement}
    {x E : Name} (hA : Advances R I c b x E) (hG : Guards R c x E)
    (htot : ∀ s, R.test s c true ∨ R.test s c false) {s s' : σ} (hI : I s) :
    Run R s [.whileLoop c b] s' .normal ↔
      CountRun R c b (R.val s E - R.val s x).toNat s s' :=
  ⟨fun h => (while_count hA hG h hI).2.2.2.2.2.2 _ (Int.self_le_toNat _),
   fun h => count_while hA hG htot h hI (Int.self_le_toNat _)⟩

/-! ## 5. Conditions -/

theorem test_lt_ident {R : Reading σ} {s : σ} {a b : Name} {bb : Bool} :
    R.test s (.binary .lt (.ident a) (.ident b)) bb ↔ bb = decide (R.val s a < R.val s b) :=
  R.test_lt _ _ _ _ _ _ (R.eval_ident _ _) (R.eval_ident _ _)

theorem guards_lt {R : Reading σ} {x E : Name} :
    Guards R (.binary .lt (.ident x) (.ident E)) x E := fun _ h => by
  simpa using test_lt_ident.mp h

theorem guards_and {R : Reading σ} {p q : Value} {x E : Name} (h : Guards R q x E) :
    Guards R (.binary .and p q) x E := fun s ht => by
  obtain ⟨bp, bq, _, hq, hb⟩ := (R.test_and _ _ _ _).mp ht
  cases bq
  · simp at hb
  · exact h s hq

theorem total_lt {R : Reading σ} {x E : Name} (s : σ) :
    R.test s (.binary .lt (.ident x) (.ident E)) true ∨
      R.test s (.binary .lt (.ident x) (.ident E)) false := by
  by_cases h : R.val s x < R.val s E
  · exact .inl (test_lt_ident.mpr (by simp [h]))
  · exact .inr (test_lt_ident.mpr (by simp [h]))

theorem total_and_lt {R : Reading σ} {a b x E : Name} (s : σ) :
    R.test s (.binary .and (.binary .lt (.ident a) (.ident b)) (.binary .lt (.ident x) (.ident E))) true ∨
      R.test s (.binary .and (.binary .lt (.ident a) (.ident b))
        (.binary .lt (.ident x) (.ident E))) false := by
  have hp : ∀ bb, R.test s (.binary .lt (.ident a) (.ident b)) bb ↔
      bb = decide (R.val s a < R.val s b) := fun _ => test_lt_ident
  have hq : ∀ bb, R.test s (.binary .lt (.ident x) (.ident E)) bb ↔
      bb = decide (R.val s x < R.val s E) := fun _ => test_lt_ident
  cases h : (decide (R.val s a < R.val s b) && decide (R.val s x < R.val s E))
  · exact .inr ((R.test_and _ _ _ _).mpr ⟨_, _, (hp _).mpr rfl, (hq _).mpr rfl, h.symm⟩)
  · exact .inl ((R.test_and _ _ _ _).mpr ⟨_, _, (hp _).mpr rfl, (hq _).mpr rfl, h.symm⟩)

/-! ## 6. Progress from the loop body: the three shapes -/

/-- Inner loops (`DD:343`, `DD:612`): every path adds exactly one to `x`. -/
theorem advances_of_unit {R : Reading σ} {c : Value} {b : List Statement} {x E : Name}
    {A : Deltas} (hA : deltasL x b = some A) (hu : unitPaths A = true)
    (hE : E ∉ writesL b) : Advances R (fun _ => True) c b x E :=
  fun _ _ _ _ _ hr => by
    obtain ⟨hne, hx⟩ := run_unit hr hA hu
    exact ⟨hne, by omega, run_frame hr hE, trivial⟩

/-- The inner condition `ch < M and x < E` (`DD:343`, `DD:612`). -/
def innerCond (ch M x E : Name) : Value :=
  .binary .and (.binary .lt (.ident ch) (.ident M)) (.binary .lt (.ident x) (.ident E))

/-- Outer loops (`DD:332`, `DD:601`): `ch = 0` and then the inner loop. With `M ≥ 1` and the outer
condition, the inner condition holds on entry, so the inner loop runs at least one round. -/
theorem outer_advances {R : Reading σ} {x E M ch : Name} {pre ib post : List Statement}
    {Apre Aib Apost : Deltas}
    (hpre : deltasL x pre = some Apre) (hspre : stays Apre = true)
    (hib : deltasL x ib = some Aib) (huib : unitPaths Aib = true)
    (hpost : deltasL x post = some Apost) (hspost : stays Apost = true)
    (hEpre : E ∉ writesL pre) (hMpre : M ∉ writesL pre)
    (hxa : x ∉ writes (.assign (.variable ch) (.integer 0)))
    (hEa : E ∉ writes (.assign (.variable ch) (.integer 0)))
    (hMa : M ∉ writes (.assign (.variable ch) (.integer 0)))
    (hEib : E ∉ writesL ib)
    (hEw : E ∉ writesL [.whileLoop (innerCond ch M x E) ib])
    (hMw : M ∉ writesL [.whileLoop (innerCond ch M x E) ib])
    (hEpost : E ∉ writesL post) (hMpost : M ∉ writesL post) :
    Advances R (fun s => 1 ≤ R.val s M) (.binary .lt (.ident x) (.ident E))
      (pre ++ .assign (.variable ch) (.integer 0) :: .whileLoop (innerCond ch M x E) ib :: post)
      x E := by
  intro s s₁ e hM ht hr
  have hxE := guards_lt s ht
  have hadv : Advances R (fun _ => True) (innerCond ch M x E) ib x E :=
    advances_of_unit hib huib hEib
  rcases run_append hr with ⟨s₂, hrp, hrest⟩ | ⟨hrp, hne⟩
  · obtain ⟨_, hx₂⟩ := run_stays hrp hpre hspre
    have hE₂ := run_frame hrp hEpre
    have hM₂ := run_frame hrp hMpre
    cases hrest with
    | @leaf _ s₃ _ _ _ _ _ hl hrest' =>
      have hch : R.val s₃ ch = 0 := by
        have := R.assign _ _ _ _ _ hl (R.eval_int _ 0); simpa using this
      have hx₃ := R.frame _ _ _ _ hl hxa
      have hE₃ := R.frame _ _ _ _ hl hEa
      have hM₃ := R.frame _ _ _ _ hl hMa
      have hsplit : Run R s₃ ([.whileLoop (innerCond ch M x E) ib] ++ post) s₁ e := hrest'
      have htrue : R.test s₃ (innerCond ch M x E) true :=
        (R.test_and _ _ _ _).mpr ⟨true, true, test_lt_ident.mpr (by simp; omega),
          test_lt_ident.mpr (by simp; omega), rfl⟩
      rcases run_append hsplit with ⟨s₄, hw, hpo⟩ | ⟨hw, hne⟩
      · obtain ⟨_, _, _, _, _, hgo, _⟩ := while_count hadv (guards_and guards_lt) hw trivial
        have hx₄ := hgo htrue
        have hE₄ := run_frame hw hEw
        have hM₄ := run_frame hw hMw
        obtain ⟨he, hx₁⟩ := run_stays hpo hpost hspost
        have hE₁ := run_frame hpo hEpost
        have hM₁ := run_frame hpo hMpost
        exact ⟨by rw [he]; decide, by omega, by rw [hE₁, hE₄, hE₃, hE₂], by omega⟩
      · exact absurd (while_count hadv (guards_and guards_lt) hw trivial).1 hne
  · exact absurd (run_stays hrp hpre hspre).1 hne

/-- `n = T.min(M, E - x)` (`DC:172`). -/
def roundMin (n M x E : Name) : Statement :=
  .assign (.variable n) (.call `T.min [.pos (.ident M), .pos (.binary .sub (.ident E) (.ident x))])

/-- The K28 sender loop (`DC:171`): `n = T.min(M, E - x)`, then `x += n`. With `M ≥ 1` and
`x < E`, `n ≥ 1`. -/
theorem minRound_advances {R : Reading σ} {x E M n : Name} {mid post : List Statement}
    {Amid Apost : Deltas}
    (hmid : deltasL x mid = some Amid) (hsmid : stays Amid = true)
    (hpost : deltasL x post = some Apost) (hspost : stays Apost = true)
    (hxa : x ∉ writes (roundMin n M x E))
    (hEa : E ∉ writes (roundMin n M x E))
    (hMa : M ∉ writes (roundMin n M x E))
    (hnmid : n ∉ writesL mid) (hEmid : E ∉ writesL mid)
    (hMmid : M ∉ writesL mid)
    (hEu : E ∉ writes (.update (.variable x) .add (.ident n)))
    (hMu : M ∉ writes (.update (.variable x) .add (.ident n)))
    (hEpost : E ∉ writesL post) (hMpost : M ∉ writesL post) :
    Advances R (fun s => 1 ≤ R.val s M) (.binary .lt (.ident x) (.ident E))
      (roundMin n M x E :: (mid ++ .update (.variable x) .add (.ident n) :: post)) x E := by
  intro s s₁ e hM ht hr
  have hxE := guards_lt s ht
  cases hr with
  | @leaf _ s₂ _ _ _ _ _ hl hr' =>
    have hn₂ : R.val s₂ n = min (R.val s M) (R.val s E - R.val s x) :=
      R.assign _ _ _ _ _ hl (R.eval_min _ _ _ _ _ (R.eval_ident _ _)
        (R.eval_sub _ _ _ _ _ (R.eval_ident _ _) (R.eval_ident _ _)))
    have hx₂ := R.frame _ _ _ _ hl hxa
    have hE₂ := R.frame _ _ _ _ hl hEa
    have hM₂ := R.frame _ _ _ _ hl hMa
    rcases run_append hr' with ⟨s₃, hm, hrest⟩ | ⟨hm, hne⟩
    · obtain ⟨_, hx₃⟩ := run_stays hm hmid hsmid
      have hn₃ := run_frame hm hnmid
      have hE₃ := run_frame hm hEmid
      have hM₃ := run_frame hm hMmid
      cases hrest with
      | @leaf _ s₄ _ _ _ _ _ hl' hpo =>
        have hx₄ := R.add _ _ _ _ _ hl' (R.eval_ident _ _)
        have hE₄ := R.frame _ _ _ _ hl' hEu
        have hM₄ := R.frame _ _ _ _ hl' hMu
        obtain ⟨he, hx₁⟩ := run_stays hpo hpost hspost
        have hE₁ := run_frame hpo hEpost
        have hM₁ := run_frame hpo hMpost
        have hmin : 1 ≤ min (R.val s M) (R.val s E - R.val s x) := le_min hM (by omega)
        exact ⟨by rw [he]; decide, by omega, by rw [hE₁, hE₄, hE₃, hE₂], by omega⟩
    · exact absurd (run_stays hm hmid hsmid).1 hne

/-! ## 7. The token loops in the quoted references -/

/-- `a < b` on two names. -/
def isLt (a b : Name) : Value → Bool
  | .binary .lt (.ident a') (.ident b') => a' == a && b' == b
  | _ => false

/-- `p and q`. -/
def isAnd (p q : Value → Bool) : Value → Bool
  | .binary .and x y => p x && q y
  | _ => false

mutual
/-- The condition and body of the first `while` loop whose condition `p` selects, at any depth. -/
def findWhile (p : Value → Bool) : Statement → Option (Value × List Statement)
  | .whileLoop c b => if p c then some (c, b) else findWhileL p b
  | .branch _ yes no => (findWhileL p yes).orElse fun _ => findWhileL p no
  | .loop _ _ _ b | .kernel _ _ b | .role _ b => findWhileL p b
  | _ => none
def findWhileL (p : Value → Bool) : List Statement → Option (Value × List Statement)
  | [] => none
  | s :: ss => (findWhile p s).orElse fun _ => findWhileL p ss
end

/-- The `prim_func` body (or the direct function body). -/
def primBody (p : Program) : List Statement :=
  match p.definition with
  | .factory _ _ pf _ => pf.body
  | .direct fn => fn.body

/-- `token_idx < token_end_idx` (`DD:332`, `DD:601`, `DC:171`). -/
def outerC : Value := .binary .lt (.ident `token_idx) (.ident `token_end_idx)

/-- `chunk_token_idx < num_max_send_tokens and token_idx < token_end_idx` (`DD:343`, `DD:612`). -/
def innerC : Value := innerCond `chunk_token_idx `num_max_send_tokens `token_idx `token_end_idx

def isOuter : Value → Bool := isLt `token_idx `token_end_idx
def isInner : Value → Bool :=
  isAnd (isLt `chunk_token_idx `num_max_send_tokens) (isLt `token_idx `token_end_idx)

def k25Outer : List Statement :=
  (findWhileL isOuter (primBody VeriTile.Bench.References.DispatchPatched.programP1P2)).elim [] Prod.snd
def k25Inner : List Statement := (findWhileL isInner k25Outer).elim [] Prod.snd
def k26Outer : List Statement :=
  (findWhileL isOuter (primBody VeriTile.Bench.References.CachedDispatchPatched.programP1)).elim [] Prod.snd
def k26Inner : List Statement := (findWhileL isInner k26Outer).elim [] Prod.snd
def k28Loop : List Statement :=
  (findWhileL isOuter (primBody VeriTile.Bench.References.CombinePatched.programP1)).elim [] Prod.snd

/-- Each loop is found, and none is in the executor's counter form (the refusal this rewrite
removes). -/
theorem token_loops_found :
    (findWhileL isOuter (primBody VeriTile.Bench.References.DispatchPatched.programP1P2)).isSome ∧
    (findWhileL isInner k25Outer).isSome ∧
    (findWhileL isOuter (primBody VeriTile.Bench.References.CachedDispatchPatched.programP1)).isSome ∧
    (findWhileL isInner k26Outer).isSome ∧
    (findWhileL isOuter (primBody VeriTile.Bench.References.CombinePatched.programP1)).isSome ∧
    (Exec.counterShape outerC k25Outer).toOption.isNone ∧
    (Exec.counterShape innerC k25Inner).toOption.isNone ∧
    (Exec.counterShape outerC k26Outer).toOption.isNone ∧
    (Exec.counterShape innerC k26Inner).toOption.isNone ∧
    (Exec.counterShape outerC k28Loop).toOption.isNone := by
  decide +kernel

/-- The found loops are `while outerC: k25Outer`, `while innerC: k25Inner`, and so on: the
statements the theorems below are about are the quoted source statements. -/
theorem token_loop_stmts :
    findWhileL isOuter (primBody VeriTile.Bench.References.DispatchPatched.programP1P2) =
      some (outerC, k25Outer) ∧
    findWhileL isInner k25Outer = some (innerC, k25Inner) ∧
    findWhileL isOuter (primBody VeriTile.Bench.References.CachedDispatchPatched.programP1) =
      some (outerC, k26Outer) ∧
    findWhileL isInner k26Outer = some (innerC, k26Inner) ∧
    findWhileL isOuter (primBody VeriTile.Bench.References.CombinePatched.programP1) =
      some (outerC, k28Loop) :=
  ⟨rfl, rfl, rfl, rfl, rfl⟩

/-- `M ≥ 1` for the send-chunk size. -/
def SendChunk (R : Reading σ) (s : σ) : Prop := 1 ≤ R.val s `num_max_send_tokens

/-! ### K25 -/

theorem exists_of_map {f : Deltas → Bool} {o : Option Deltas} (h : o.map f = some true) :
    ∃ A, o = some A ∧ f A = true := by
  cases o <;> simp_all

theorem k25_inner_unit : (deltasL `token_idx k25Inner).map unitPaths = some true ∧
    `token_end_idx ∉ writesL k25Inner := by decide +kernel

/-- **`DD:343` progress from the body**: every round adds exactly one to `token_idx`. -/
theorem k25_inner_progress (R : Reading σ) :
    Advances R (fun _ => True) innerC k25Inner `token_idx `token_end_idx := by
  obtain ⟨A, hA, hu⟩ := exists_of_map k25_inner_unit.1
  exact advances_of_unit hA hu k25_inner_unit.2

theorem k25Outer_split :
    k25Outer = k25Outer.take 3 ++ .assign (.variable `chunk_token_idx) (.integer 0) ::
      .whileLoop innerC k25Inner :: k25Outer.drop 5 := by rfl


theorem k25_outer_checks :
    (deltasL `token_idx (k25Outer.take 3)).map stays = some true ∧
    (deltasL `token_idx k25Inner).map unitPaths = some true ∧
    (deltasL `token_idx (k25Outer.drop 5)).map stays = some true ∧
    `token_end_idx ∉ writesL (k25Outer.take 3) ∧
    `num_max_send_tokens ∉ writesL (k25Outer.take 3) ∧
    `token_idx ∉ writes (.assign (.variable `chunk_token_idx) (.integer 0)) ∧
    `token_end_idx ∉ writes (.assign (.variable `chunk_token_idx) (.integer 0)) ∧
    `num_max_send_tokens ∉ writes (.assign (.variable `chunk_token_idx) (.integer 0)) ∧
    `token_end_idx ∉ writesL k25Inner ∧
    `token_end_idx ∉ writesL [.whileLoop innerC k25Inner] ∧
    `num_max_send_tokens ∉ writesL [.whileLoop innerC k25Inner] ∧
    `token_end_idx ∉ writesL (k25Outer.drop 5) ∧
    `num_max_send_tokens ∉ writesL (k25Outer.drop 5) := by decide +kernel

/-- **`DD:332` progress from the body**: with `num_max_send_tokens ≥ 1`, every round adds at least
one to `token_idx` and keeps `token_end_idx` and `num_max_send_tokens`. -/
theorem k25_outer_progress (R : Reading σ) :
    Advances R (SendChunk R) outerC k25Outer `token_idx `token_end_idx := by
  obtain ⟨h₁, h₂, h₃, h₄, h₅, h₆, h₇, h₈, h₉, h₁₀, h₁₁, h₁₂, h₁₃⟩ := k25_outer_checks
  obtain ⟨_, a₁, b₁⟩ := exists_of_map h₁
  obtain ⟨_, a₂, b₂⟩ := exists_of_map h₂
  obtain ⟨_, a₃, b₃⟩ := exists_of_map h₃
  rw [k25Outer_split]
  exact outer_advances a₁ b₁ a₂ b₂ a₃ b₃ h₄ h₅ h₆ h₇ h₈ h₉ h₁₀ h₁₁ h₁₂ h₁₃

/-- **`DD:332` counting form.** The source loop's runs are exactly `E - x` rounds of
`if token_idx < token_end_idx: body`. -/
theorem k25_outer_counting (R : Reading σ) {s s' : σ} (hM : SendChunk R s) :
    Run R s [.whileLoop outerC k25Outer] s' .normal ↔
      CountRun R outerC k25Outer (R.val s `token_end_idx - R.val s `token_idx).toNat s s' :=
  while_iff_count (k25_outer_progress R) guards_lt total_lt hM

/-- **`DD:343` counting form.** -/
theorem k25_inner_counting (R : Reading σ) {s s' : σ} :
    Run R s [.whileLoop innerC k25Inner] s' .normal ↔
      CountRun R innerC k25Inner (R.val s `token_end_idx - R.val s `token_idx).toNat s s' :=
  while_iff_count (k25_inner_progress R) (guards_and guards_lt) total_and_lt trivial

/-! ### K26 -/

theorem k26_inner_unit : (deltasL `token_idx k26Inner).map unitPaths = some true ∧
    `token_end_idx ∉ writesL k26Inner := by decide +kernel

/-- **`DD:612` progress from the body.** -/
theorem k26_inner_progress (R : Reading σ) :
    Advances R (fun _ => True) innerC k26Inner `token_idx `token_end_idx := by
  obtain ⟨A, hA, hu⟩ := exists_of_map k26_inner_unit.1
  exact advances_of_unit hA hu k26_inner_unit.2

theorem k26Outer_split :
    k26Outer = k26Outer.take 3 ++ .assign (.variable `chunk_token_idx) (.integer 0) ::
      .whileLoop innerC k26Inner :: k26Outer.drop 5 := by rfl

theorem k26_outer_checks :
    (deltasL `token_idx (k26Outer.take 3)).map stays = some true ∧
    (deltasL `token_idx k26Inner).map unitPaths = some true ∧
    (deltasL `token_idx (k26Outer.drop 5)).map stays = some true ∧
    `token_end_idx ∉ writesL (k26Outer.take 3) ∧
    `num_max_send_tokens ∉ writesL (k26Outer.take 3) ∧
    `token_idx ∉ writes (.assign (.variable `chunk_token_idx) (.integer 0)) ∧
    `token_end_idx ∉ writes (.assign (.variable `chunk_token_idx) (.integer 0)) ∧
    `num_max_send_tokens ∉ writes (.assign (.variable `chunk_token_idx) (.integer 0)) ∧
    `token_end_idx ∉ writesL k26Inner ∧
    `token_end_idx ∉ writesL [.whileLoop innerC k26Inner] ∧
    `num_max_send_tokens ∉ writesL [.whileLoop innerC k26Inner] ∧
    `token_end_idx ∉ writesL (k26Outer.drop 5) ∧
    `num_max_send_tokens ∉ writesL (k26Outer.drop 5) := by decide +kernel

/-- **`DD:601` progress from the body.** -/
theorem k26_outer_progress (R : Reading σ) :
    Advances R (SendChunk R) outerC k26Outer `token_idx `token_end_idx := by
  obtain ⟨h₁, h₂, h₃, h₄, h₅, h₆, h₇, h₈, h₉, h₁₀, h₁₁, h₁₂, h₁₃⟩ := k26_outer_checks
  obtain ⟨_, a₁, b₁⟩ := exists_of_map h₁
  obtain ⟨_, a₂, b₂⟩ := exists_of_map h₂
  obtain ⟨_, a₃, b₃⟩ := exists_of_map h₃
  rw [k26Outer_split]
  exact outer_advances a₁ b₁ a₂ b₂ a₃ b₃ h₄ h₅ h₆ h₇ h₈ h₉ h₁₀ h₁₁ h₁₂ h₁₃

theorem k26_outer_counting (R : Reading σ) {s s' : σ} (hM : SendChunk R s) :
    Run R s [.whileLoop outerC k26Outer] s' .normal ↔
      CountRun R outerC k26Outer (R.val s `token_end_idx - R.val s `token_idx).toNat s s' :=
  while_iff_count (k26_outer_progress R) guards_lt total_lt hM

theorem k26_inner_counting (R : Reading σ) {s s' : σ} :
    Run R s [.whileLoop innerC k26Inner] s' .normal ↔
      CountRun R innerC k26Inner (R.val s `token_end_idx - R.val s `token_idx).toNat s s' :=
  while_iff_count (k26_inner_progress R) (guards_and guards_lt) total_and_lt trivial

/-! ### K28 -/

theorem k28Loop_split :
    k28Loop = roundMin `num_round_tokens `num_max_send_tokens `token_idx `token_end_idx ::
      ((k28Loop.drop 1).take 3 ++
        .update (.variable `token_idx) .add (.ident `num_round_tokens) :: k28Loop.drop 5) := by rfl

theorem k28_checks :
    (deltasL `token_idx ((k28Loop.drop 1).take 3)).map stays = some true ∧
    (deltasL `token_idx (k28Loop.drop 5)).map stays = some true ∧
    `token_idx ∉ writes
      (roundMin `num_round_tokens `num_max_send_tokens `token_idx `token_end_idx) ∧
    `token_end_idx ∉ writes
      (roundMin `num_round_tokens `num_max_send_tokens `token_idx `token_end_idx) ∧
    `num_max_send_tokens ∉ writes
      (roundMin `num_round_tokens `num_max_send_tokens `token_idx `token_end_idx) ∧
    `num_round_tokens ∉ writesL ((k28Loop.drop 1).take 3) ∧
    `token_end_idx ∉ writesL ((k28Loop.drop 1).take 3) ∧
    `num_max_send_tokens ∉ writesL ((k28Loop.drop 1).take 3) ∧
    `token_end_idx ∉ writes
      (.update (.variable `token_idx) .add (.ident `num_round_tokens)) ∧
    `num_max_send_tokens ∉ writes
      (.update (.variable `token_idx) .add (.ident `num_round_tokens)) ∧
    `token_end_idx ∉ writesL (k28Loop.drop 5) ∧
    `num_max_send_tokens ∉ writesL (k28Loop.drop 5) := by decide +kernel

/-- **`DC:171` progress from the body**: with `num_max_send_tokens ≥ 1`, every round adds
`T.min(num_max_send_tokens, token_end_idx - token_idx) ≥ 1` to `token_idx`. -/
theorem k28_progress (R : Reading σ) :
    Advances R (SendChunk R) outerC k28Loop `token_idx `token_end_idx := by
  obtain ⟨h₁, h₂, h₃, h₄, h₅, h₆, h₇, h₈, h₉, h₁₀, h₁₁, h₁₂⟩ := k28_checks
  obtain ⟨_, a₁, b₁⟩ := exists_of_map h₁
  obtain ⟨_, a₂, b₂⟩ := exists_of_map h₂
  rw [k28Loop_split]
  exact minRound_advances a₁ b₁ a₂ b₂ h₃ h₄ h₅ h₆ h₇ h₈ h₉ h₁₀ h₁₁ h₁₂

theorem k28_counting (R : Reading σ) {s s' : σ} (hM : SendChunk R s) :
    Run R s [.whileLoop outerC k28Loop] s' .normal ↔
      CountRun R outerC k28Loop (R.val s `token_end_idx - R.val s `token_idx).toNat s s' :=
  while_iff_count (k28_progress R) guards_lt total_lt hM

/-! ## 8. The rewrite into the executor's counter form -/

/-- The counter round: `if c: b` and then `k += 1`. -/
def countBody (k : Name) (c : Value) (b : List Statement) : List Statement :=
  [.branch c b [], .update (.variable k) .add (.integer 1)]

/-- **The counting form** of `while c: b` with progress measure `E - x`:
`n = E - x; k = 0; while k < n: { if c: b; k += 1 }`. `k` and `n` are fresh names. -/
def countForm (k n x E : Name) (c : Value) (b : List Statement) : List Statement :=
  [.assign (.variable n) (.binary .sub (.ident E) (.ident x)),
   .assign (.variable k) (.integer 0),
   .whileLoop (.binary .lt (.ident k) (.ident n)) (countBody k c b)]

/-- `Exec.counterShape` accepts the counting form with counter `k` and bound `n`. -/
def accepted (k n : Name) (c : Value) (b : List Statement) : Bool :=
  match Exec.counterShape (.binary .lt (.ident k) (.ident n)) (countBody k c b) with
  | .ok (i, .ident m) => i == k && m == n
  | _ => false

def endsCont (yes : List Statement) : Bool :=
  match yes.getLast? with
  | some .continueLoop => true
  | _ => false

/-- Remove a `continue` that ends a one-armed branch: the rest of the round becomes the
`else` arm. In a counter loop a `continue` would skip the final `k += 1`. -/
def elimCont : List Statement → List Statement
  | [] => []
  | .branch p yes [] :: rest =>
    if endsCont yes then [.branch p yes.dropLast rest] else .branch p yes [] :: elimCont rest
  | st :: rest => st :: elimCont rest

/-- The K25 sender after the rewrite: both loops in counter form, the inner one without its
`continue` (`DD:352–354`). -/
def k25Rewritten : List Statement :=
  countForm `k25_send_round `k25_send_rounds `token_idx `token_end_idx outerC
    (k25Outer.take 4 ++
      countForm `k25_chunk_round `k25_chunk_rounds `token_idx `token_end_idx innerC
        (elimCont k25Inner) ++ k25Outer.drop 5)

def k26Rewritten : List Statement :=
  countForm `k26_send_round `k26_send_rounds `token_idx `token_end_idx outerC
    (k26Outer.take 4 ++
      countForm `k26_chunk_round `k26_chunk_rounds `token_idx `token_end_idx innerC
        (elimCont k26Inner) ++ k26Outer.drop 5)

def k28Rewritten : List Statement :=
  countForm `k28_send_round `k28_send_rounds `token_idx `token_end_idx outerC k28Loop

/-- **The rewritten loops have the executor's counter form**, the counter and bound names are
fresh, and the rewritten inner rounds have no `continue` and still add exactly one. -/
theorem rewritten_counter_shape :
    accepted `k25_send_round `k25_send_rounds outerC
      (k25Outer.take 4 ++ countForm `k25_chunk_round `k25_chunk_rounds `token_idx
        `token_end_idx innerC (elimCont k25Inner) ++ k25Outer.drop 5) ∧
    accepted `k25_chunk_round `k25_chunk_rounds innerC (elimCont k25Inner) ∧
    accepted `k26_send_round `k26_send_rounds outerC
      (k26Outer.take 4 ++ countForm `k26_chunk_round `k26_chunk_rounds `token_idx
        `token_end_idx innerC (elimCont k26Inner) ++ k26Outer.drop 5) ∧
    accepted `k26_chunk_round `k26_chunk_rounds innerC (elimCont k26Inner) ∧
    accepted `k28_send_round `k28_send_rounds outerC k28Loop ∧
    (deltasL `token_idx (elimCont k25Inner)).map
      (List.all · fun p => decide (p.1 = .normal) && decide (p.2 = 1)) = some true ∧
    (deltasL `token_idx (elimCont k26Inner)).map
      (List.all · fun p => decide (p.1 = .normal) && decide (p.2 = 1)) = some true := by
  decide +kernel


/-! ## 9. Removing the inner loops' `continue` keeps every round -/

theorem run_append_normal {R : Reading σ} {s s₁ s' : σ} {l₁ l₂ : List Statement} {e : Exit}
    (h₁ : Run R s l₁ s₁ .normal) (h₂ : Run R s₁ l₂ s' e) : Run R s (l₁ ++ l₂) s' e := by
  generalize he : Exit.normal = e₁ at h₁
  revert he h₂
  induction h₁ with
  | nil => intro h₂ _; exact h₂
  | leaf hp hl _ ih => intro h₂ he; exact .leaf hp hl (ih h₂ he)
  | branch b ht ha _ _ ih => intro h₂ he; exact .branch b ht ha (ih h₂ he)
  | branchJump _ _ _ hne => intro _ he; exact absurd he.symm hne
  | cont => intro _ he; cases he
  | brk => intro _ he; cases he
  | whileDone ht _ ih => intro h₂ he; exact .whileDone ht (ih h₂ he)
  | whileRound ht hb hne _ _ ih => intro h₂ he; exact .whileRound ht hb hne (ih h₂ he)
  | whileBreak ht hb _ _ ih => intro h₂ he; exact .whileBreak ht hb (ih h₂ he)

/-- Every path leaves normally. -/
def normalOnly (A : Deltas) : Bool := A.all fun p => decide (p.1 = .normal)

theorem run_normal {R : Reading σ} {x : Name} {s s' : σ} {l : List Statement} {e : Exit}
    {A : Deltas} (h : Run R s l s' e) (hA : deltasL x l = some A) (hn : normalOnly A = true) :
    e = .normal := by
  obtain ⟨d, hd, _⟩ := deltasL_sound h hA
  simpa [normalOnly] using List.all_eq_true.mp hn _ hd

/-- **`continue` removal.** A round `pre; if p: { A; continue }; post` whose `pre`, `A` and
`post` leave only normally is not left by `break`, and its final state is a normal run of
`pre; if p: A else: post`. -/
theorem elimCont_round {R : Reading σ} {x : Name} {pre A post : List Statement} {p : Value}
    {Ap Aa Aq : Deltas} (hp : deltasL x pre = some Ap) (hnp : normalOnly Ap = true)
    (ha : deltasL x A = some Aa) (hna : normalOnly Aa = true)
    (hq : deltasL x post = some Aq) (hnq : normalOnly Aq = true)
    {s s' : σ} {e : Exit}
    (h : Run R s (pre ++ .branch p (A ++ [.continueLoop]) [] :: post) s' e) :
    e ≠ .brk ∧ Run R s (pre ++ [.branch p A post]) s' .normal := by
  rcases run_append h with ⟨s₁, h₁, h₂⟩ | ⟨h₁, hne⟩
  · cases h₂ with
    | leaf hp' => simp [plain] at hp'
    | branch b ht harm hrest =>
      cases b
      · rw [if_neg (by decide)] at harm
        cases harm
        have he := run_normal hrest hq hnq
        subst he
        exact ⟨by decide, run_append_normal h₁ (.branch false ht hrest (.nil _))⟩
      · rw [if_pos rfl] at harm
        rcases run_append harm with ⟨_, _, hc⟩ | ⟨hA', hne'⟩
        · cases hc with
          | leaf hp' => simp [plain] at hp'
        · exact absurd (run_normal hA' ha hna) hne'
    | branchJump b ht harm hne =>
      cases b
      · rw [if_neg (by decide)] at harm
        cases harm
        exact absurd rfl hne
      · rw [if_pos rfl] at harm
        rcases run_append harm with ⟨_, hA', hc⟩ | ⟨hA', hne'⟩
        · cases hc with
          | leaf hp' => simp [plain] at hp'
          | cont => exact ⟨by decide, run_append_normal h₁ (.branch true ht hA' (.nil _))⟩
        · exact absurd (run_normal hA' ha hna) hne'
  · exact absurd (run_normal h₁ hp hnp) hne

/-- The condition of the inner loops' `continue` branch (`DD:352`, `DD:621`). -/
def contCond (b : List Statement) : Value :=
  match b.drop 1 with
  | .branch p _ _ :: _ => p
  | _ => .boolean false

/-- `token_idx += 1`. -/
def incToken : Statement := .update (.variable `token_idx) .add (.integer 1)

theorem k25Inner_split :
    k25Inner = k25Inner.take 1 ++
      .branch (contCond k25Inner) ([incToken] ++ [.continueLoop]) [] :: k25Inner.drop 2 := by rfl

theorem k25_elimCont_eq :
    elimCont k25Inner = k25Inner.take 1 ++ [.branch (contCond k25Inner) [incToken] (k25Inner.drop 2)] :=
  by rfl

theorem k26Inner_split :
    k26Inner = k26Inner.take 1 ++
      .branch (contCond k26Inner) ([incToken] ++ [.continueLoop]) [] :: k26Inner.drop 2 := by rfl

theorem k26_elimCont_eq :
    elimCont k26Inner = k26Inner.take 1 ++ [.branch (contCond k26Inner) [incToken] (k26Inner.drop 2)] :=
  by rfl

theorem inner_normal_checks :
    (deltasL `token_idx (k25Inner.take 1)).map normalOnly = some true ∧
    (deltasL `token_idx [incToken]).map normalOnly = some true ∧
    (deltasL `token_idx (k25Inner.drop 2)).map normalOnly = some true ∧
    (deltasL `token_idx (k26Inner.take 1)).map normalOnly = some true ∧
    (deltasL `token_idx (k26Inner.drop 2)).map normalOnly = some true := by decide +kernel

/-- **`DD:343` without `continue`**: every round of the source body is a normal run of the
rewritten body with the same final state. -/
theorem k25_inner_elimCont (R : Reading σ) {s s' : σ} {e : Exit} (h : Run R s k25Inner s' e) :
    e ≠ .brk ∧ Run R s (elimCont k25Inner) s' .normal := by
  obtain ⟨h₁, h₂, h₃, _, _⟩ := inner_normal_checks
  obtain ⟨_, a₁, b₁⟩ := exists_of_map h₁
  obtain ⟨_, a₂, b₂⟩ := exists_of_map h₂
  obtain ⟨_, a₃, b₃⟩ := exists_of_map h₃
  rw [k25Inner_split] at h
  rw [k25_elimCont_eq]
  exact elimCont_round a₁ b₁ a₂ b₂ a₃ b₃ h

/-- **`DD:612` without `continue`.** -/
theorem k26_inner_elimCont (R : Reading σ) {s s' : σ} {e : Exit} (h : Run R s k26Inner s' e) :
    e ≠ .brk ∧ Run R s (elimCont k26Inner) s' .normal := by
  obtain ⟨_, h₂, _, h₄, h₅⟩ := inner_normal_checks
  obtain ⟨_, a₁, b₁⟩ := exists_of_map h₄
  obtain ⟨_, a₂, b₂⟩ := exists_of_map h₂
  obtain ⟨_, a₃, b₃⟩ := exists_of_map h₅
  rw [k26Inner_split] at h
  rw [k26_elimCont_eq]
  exact elimCont_round a₁ b₁ a₂ b₂ a₃ b₃ h

end VeriTile.Bench.TileScaleDeepEPV1.TokenLoops
