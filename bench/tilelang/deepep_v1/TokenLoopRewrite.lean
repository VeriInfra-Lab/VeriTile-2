import bench.tilelang.deepep_v1.TokenLoopCounting

/-! # Token loops of K25, K26 and K28, round 2: the rewritten loops run the counting form

UNSIGNED, candidate (owner list 80 item 7a, list 81 item 6c; #2597). Adds new theorems on top of
`TokenLoopCounting` and changes none of its statements.

**Fresh names (§10).** The rewrite `countForm k n x E c b` adds a counter `k` and a bound `n`.
`FreshNames R K` says the names `K` are invisible: a statement or condition that does not refer to
a name of `K` behaves the same on two states related by `eqv` (which agrees off `K`); assigning or
incrementing a name of `K` keeps the state `eqv`-related and always succeeds. `run_sim` lifts this
to every run of a list that does not refer to `K`.

**Counting form to the rewritten loop (§11).** `count_to_counter`: `m` rounds of `if c: b` are a
run of `while k < n: { if c: b'; k += 1 }` from any related state with `n - k = m`, when every
source round is simulated by a normal run of `b'`. `count_to_countForm` adds the two fresh
assignments, and `while_to_countForm` starts from a run of the source loop.

**The executor (§12).** `runCounter_sound`: whenever `Exec.runCounter` succeeds on a loop with
counter `k` and bound `n`, its result is a `Run` of the `while` loop, in any reading whose counter
and bound agree with `Exec.counterBounds` and in which each successful body step is a run of the
body. `Exec.runCounter` runs exactly `(bound - start).toNat` rounds, so this is the same count as
`CountRun`.

**Nesting (§13).** `seq_sim`: replacing a middle part by a simulating part inside
`pre ++ mid ++ post` (with `pre`, `post` free of `K`) keeps the simulation. With it, the rewritten
inner loop is placed inside the outer body, and `k25_to_rewritten`, `k26_to_rewritten` and
`k28_to_rewritten` take every run of the source loops `DD:332`, `DD:601` and `DC:171` to a run
of `k25Rewritten`, `k26Rewritten` and `k28Rewritten` with the same values off the fresh names.

**Not proved.** The converse (every run of the rewritten loop is a source run) is not stated here.
`FreshNames` and the two hypotheses of `runCounter_sound` are not instantiated for the executor's
own frames (`Expr.Frame` with `Exec.execStmts`): no reading on `Expr.Frame` is built.

**Caveat on `Reading.frame` (from `TokenLoopCounting`).** The frame law uses
`Params.writtenNames`, which for a call is only its layout coordinates, but `T.ld(src, value)`
writes `value` (`Cursor.resolveLd`). A reading that models `T.ld` faithfully therefore does not
satisfy `frame` (the inner bodies load into `idx_value` and `weight_value`, `DD:383`, `DD:395`).
The fix is to count `T.ld` destinations as written in `frame` and in the path analyses;
`token_loops_no_counter_load` checks that no tracked scalar is such a destination.
-/
namespace VeriTile.Bench.TileScaleDeepEPV1.TokenLoops
open Lean VeriTile.TileLang

variable {σ : Type}

/-! ## 10. Fresh names -/

def placeRefs : Place → List Name
  | .variable n => [n]
  | .index b cs => b :: Params.indicesRefs cs
  | .unpack ns => ns

mutual
/-- Every name a statement refers to or writes (plain names included). -/
def stmtRefs : Statement → List Name
  | .assign p v | .update p _ v => placeRefs p ++ Params.valueRefs v
  | .annotate n s d => n :: Params.valueRefs s ++ Params.valueRefs d
  | .invoke c args => c :: Params.argumentsRefs args
  | .ret v | .assertStatic v _ => Params.valueRefs v
  | .branch c a b => Params.valueRefs c ++ stmtsRefs a ++ stmtsRefs b
  | .loop bs it args body => bs ++ it :: Params.argumentsRefs args ++ stmtsRefs body
  | .kernel grid bs body => bs ++ Params.argumentsRefs grid ++ stmtsRefs body
  | .role n body | .whileLoop n body => Params.valueRefs n ++ stmtsRefs body
  | .breakLoop | .continueLoop => []
def stmtsRefs : List Statement → List Name
  | [] => []
  | s :: ss => stmtRefs s ++ stmtsRefs ss
end

/-- The list refers to no name of `K`. -/
def Free (K : List Name) (l : List Statement) : Prop := ∀ k ∈ K, k ∉ stmtsRefs l

/-- The condition refers to no name of `K`. -/
def FreeV (K : List Name) (c : Value) : Prop := ∀ k ∈ K, k ∉ Params.valueRefs c

instance (K : List Name) (l : List Statement) : Decidable (Free K l) := by
  unfold Free; infer_instance

instance (K : List Name) (c : Value) : Decidable (FreeV K c) := by
  unfold FreeV; infer_instance

/-- The names `K` are fresh for the reading: invisible to statements that do not refer to them,
and always assignable. -/
structure FreshNames (R : Reading σ) (K : List Name) where
  eqv : σ → σ → Prop
  refl : ∀ s, eqv s s
  symm : ∀ {s t}, eqv s t → eqv t s
  trans : ∀ {s t u}, eqv s t → eqv t u → eqv s u
  val_eq : ∀ {s t y}, eqv s t → y ∉ K → R.val s y = R.val t y
  leaf_sim : ∀ {s t st s'}, eqv s t → Free K [st] → R.leaf s st s' → ∃ t', R.leaf t st t' ∧ eqv s' t'
  test_sim : ∀ {s t c b}, eqv s t → FreeV K c → R.test s c b → R.test t c b
  set_own : ∀ {s s' y v}, R.leaf s (.assign (.variable y) v) s' → y ∈ K → eqv s s'
  inc_own : ∀ {s s' y}, R.leaf s (.update (.variable y) .add (.integer 1)) s' → y ∈ K → eqv s s'
  set_total : ∀ s y v i, y ∈ K → R.eval s v = some i → ∃ s', R.leaf s (.assign (.variable y) v) s'
  inc_total : ∀ s y, y ∈ K → ∃ s', R.leaf s (.update (.variable y) .add (.integer 1)) s'

theorem free_cons {K : List Name} {st : Statement} {ss : List Statement} (h : Free K (st :: ss)) :
    Free K [st] ∧ Free K ss :=
  ⟨fun k hk hm => h k hk (by simp only [stmtsRefs, List.append_nil] at hm; simp [stmtsRefs, hm]),
   fun k hk hm => h k hk (by simp [stmtsRefs, hm])⟩

theorem free_branch {K : List Name} {c : Value} {yes no ss : List Statement}
    (h : Free K (.branch c yes no :: ss)) :
    FreeV K c ∧ Free K yes ∧ Free K no ∧ Free K ss :=
  ⟨fun k hk hm => h k hk (by simp [stmtsRefs, stmtRefs, hm]),
   fun k hk hm => h k hk (by simp [stmtsRefs, stmtRefs, hm]),
   fun k hk hm => h k hk (by simp [stmtsRefs, stmtRefs, hm]),
   fun k hk hm => h k hk (by simp [stmtsRefs, hm])⟩

theorem free_while {K : List Name} {c : Value} {b ss : List Statement}
    (h : Free K (.whileLoop c b :: ss)) : FreeV K c ∧ Free K b ∧ Free K ss :=
  ⟨fun k hk hm => h k hk (by simp [stmtsRefs, stmtRefs, hm]),
   fun k hk hm => h k hk (by simp [stmtsRefs, stmtRefs, hm]),
   fun k hk hm => h k hk (by simp [stmtsRefs, hm])⟩

theorem free_arm {K : List Name} {yes no : List Statement} (hy : Free K yes) (hn : Free K no)
    (b : Bool) : Free K (if b then yes else no) := by
  cases b
  · exact hn
  · exact hy

/-- **Fresh names are invisible to a run**: a run of a list that refers to no name of `K` has a
matching run, with the same exit, from every related state. -/
theorem run_sim {R : Reading σ} {K : List Name} (F : FreshNames R K) {s s' : σ}
    {l : List Statement} {e : Exit} (h : Run R s l s' e) :
    ∀ {t}, Free K l → F.eqv s t → ∃ t', Run R t l t' e ∧ F.eqv s' t' := by
  induction h with
  | nil s => intro t _ he; exact ⟨t, .nil t, he⟩
  | leaf hp hl _ ih =>
    intro t hf he
    obtain ⟨h₁, h₂⟩ := free_cons hf
    obtain ⟨t₁, ht₁, he₁⟩ := F.leaf_sim he h₁ hl
    obtain ⟨t', ht', he'⟩ := ih h₂ he₁
    exact ⟨t', .leaf hp ht₁ ht', he'⟩
  | branch b ht _ _ ih₁ ih₂ =>
    intro t hf he
    obtain ⟨hc, hy, hn, hs⟩ := free_branch hf
    obtain ⟨t₁, ht₁, he₁⟩ := ih₁ (free_arm hy hn b) he
    obtain ⟨t', ht', he'⟩ := ih₂ hs he₁
    exact ⟨t', .branch b (F.test_sim he hc ht) ht₁ ht', he'⟩
  | branchJump b ht _ hne ih =>
    intro t hf he
    obtain ⟨hc, hy, hn, _⟩ := free_branch hf
    obtain ⟨t', ht', he'⟩ := ih (free_arm hy hn b) he
    exact ⟨t', .branchJump b (F.test_sim he hc ht) ht' hne, he'⟩
  | cont => intro t _ he; exact ⟨t, .cont, he⟩
  | brk => intro t _ he; exact ⟨t, .brk, he⟩
  | whileDone ht _ ih =>
    intro t hf he
    obtain ⟨hc, _, hs⟩ := free_while hf
    obtain ⟨t', ht', he'⟩ := ih hs he
    exact ⟨t', .whileDone (F.test_sim he hc ht) ht', he'⟩
  | whileRound ht _ hne _ ih₁ ih₂ =>
    intro t hf he
    obtain ⟨hc, hb, _⟩ := free_while hf
    obtain ⟨t₁, ht₁, he₁⟩ := ih₁ hb he
    obtain ⟨t', ht', he'⟩ := ih₂ hf he₁
    exact ⟨t', .whileRound (F.test_sim he hc ht) ht₁ hne ht', he'⟩
  | whileBreak ht _ _ ih₁ ih₂ =>
    intro t hf he
    obtain ⟨hc, hb, hs⟩ := free_while hf
    obtain ⟨t₁, ht₁, he₁⟩ := ih₁ hb he
    obtain ⟨t', ht', he'⟩ := ih₂ hs he₁
    exact ⟨t', .whileBreak (F.test_sim he hc ht) ht₁ ht', he'⟩

/-! ## 11. The counting form is a run of the rewritten loop -/

theorem written_inc {k y : Name} (h : y ≠ k) :
    y ∉ Params.writtenNames (.update (.variable k) .add (.integer 1)) := by
  simp [Params.writtenNames, Params.placeTargets, Params.placeCoords, Params.valueCoords, h]

theorem written_set0 {k y : Name} (h : y ≠ k) :
    y ∉ Params.writtenNames (.assign (.variable k) (.integer 0)) := by
  simp [Params.writtenNames, Params.placeTargets, Params.placeCoords, Params.valueCoords, h]

/-- The counter loop of `countForm`. -/
def counterLoop (k n : Name) (c : Value) (b : List Statement) : Statement :=
  .whileLoop (.binary .lt (.ident k) (.ident n)) (countBody k c b)

/-- **Counting form to counter loop.** `m` rounds of `if c: b` from `v` are matched, from any
related `u` with `(n - k).toNat = m`, by a normal run of the counter loop over `b'`. -/
theorem count_to_counter {R : Reading σ} {K : List Name} (F : FreshNames R K) {k n : Name}
    {c : Value} {b b' : List Statement} (hk : k ∈ K) (hcK : FreeV K c)
    (hkw : k ∉ Params.writtenList b') (hnw : n ∉ Params.writtenList b') (hnk : n ≠ k)
    (hsim : ∀ {v u v' : σ} {e : Exit}, F.eqv v u → Run R v b v' e → e ≠ .brk →
      ∃ u', Run R u b' u' .normal ∧ F.eqv v' u')
    {m : Nat} {v v' : σ} (h : CountRun R c b m v v') :
    ∀ {u}, F.eqv v u → (R.val u n - R.val u k).toNat = m →
      ∃ u', Run R u [counterLoop k n c b'] u' .normal ∧ F.eqv v' u' := by
  induction h with
  | zero s =>
    intro u he hm
    have hf : R.test u (.binary .lt (.ident k) (.ident n)) false :=
      test_lt_ident.mpr (by simp; omega)
    exact ⟨u, .whileDone hf (.nil u), he⟩
  | skip hf _ ih =>
    intro u he hm
    have hfu := F.test_sim he hcK hf
    obtain ⟨u₁, hl⟩ := F.inc_total u k hk
    have hk₁ := R.add _ _ _ _ _ hl (R.eval_int _ 1)
    have hn₁ := R.frame _ _ _ _ hl (written_inc hnk)
    obtain ⟨u', hr, he'⟩ := ih (F.trans he (F.inc_own hl hk)) (by rw [hk₁, hn₁]; push_cast at hk₁; omega)
    have hlt : R.val u k < R.val u n := by omega
    refine ⟨u', .whileRound (test_lt_ident.mpr (by simp [hlt])) ?_ (show Exit.normal ≠ .brk by decide) hr, he'⟩
    exact .branch false hfu (by rw [if_neg (by decide)]; exact .nil u) (.leaf rfl hl (.nil u₁))
  | round e ht hb hne _ ih =>
    intro u he hm
    have htu := F.test_sim he hcK ht
    obtain ⟨ub, hrb, heb⟩ := hsim he hb hne
    have hkb := run_frame hrb hkw
    have hnb := run_frame hrb hnw
    obtain ⟨u₁, hl⟩ := F.inc_total ub k hk
    have hk₁ := R.add _ _ _ _ _ hl (R.eval_int _ 1)
    have hn₁ := R.frame _ _ _ _ hl (written_inc hnk)
    obtain ⟨u', hr, he'⟩ := ih (F.trans heb (F.inc_own hl hk))
      (by rw [hk₁, hn₁, hkb, hnb]; push_cast at hk₁; omega)
    have hlt : R.val u k < R.val u n := by omega
    refine ⟨u', .whileRound (test_lt_ident.mpr (by simp [hlt])) ?_ (show Exit.normal ≠ .brk by decide) hr, he'⟩
    exact .branch true htu (by rw [if_pos rfl]; exact hrb) (.leaf rfl hl (.nil u₁))

/-- **Counting form to `countForm`.** With the two fresh assignments in front. -/
theorem count_to_countForm {R : Reading σ} {K : List Name} (F : FreshNames R K)
    {k n x E : Name} {c : Value} {b b' : List Statement} (hk : k ∈ K) (hn : n ∈ K)
    (hxK : x ∉ K) (hEK : E ∉ K) (hcK : FreeV K c)
    (hkw : k ∉ Params.writtenList b') (hnw : n ∉ Params.writtenList b') (hnk : n ≠ k)
    (hsim : ∀ {v u v' : σ} {e : Exit}, F.eqv v u → Run R v b v' e → e ≠ .brk →
      ∃ u', Run R u b' u' .normal ∧ F.eqv v' u')
    {v v' : σ} (h : CountRun R c b (R.val v E - R.val v x).toNat v v') {u : σ}
    (he : F.eqv v u) : ∃ u', Run R u (countForm k n x E c b') u' .normal ∧ F.eqv v' u' := by
  have hev : R.eval u (.binary .sub (.ident E) (.ident x)) = some (R.val u E - R.val u x) :=
    R.eval_sub _ _ _ _ _ (R.eval_ident _ _) (R.eval_ident _ _)
  obtain ⟨u₁, hl₁⟩ := F.set_total u n _ _ hn hev
  have hn₁ := R.assign _ _ _ _ _ hl₁ hev
  obtain ⟨u₂, hl₂⟩ := F.set_total u₁ k (.integer 0) 0 hk (R.eval_int _ 0)
  have hk₂ := R.assign _ _ _ _ _ hl₂ (R.eval_int _ 0)
  have hn₂ := R.frame _ _ _ _ hl₂ (written_set0 hnk)
  have he₂ : F.eqv v u₂ := F.trans he (F.trans (F.set_own hl₁ hn) (F.set_own hl₂ hk))
  have hE : R.val v E = R.val u E := F.val_eq he hEK
  have hx : R.val v x = R.val u x := F.val_eq he hxK
  obtain ⟨u', hr, he'⟩ := count_to_counter F hk hcK hkw hnw hnk hsim h he₂
    (by rw [hn₂, hn₁, hk₂, hE, hx]; simp)
  exact ⟨u', .leaf rfl hl₁ (.leaf rfl hl₂ hr), he'⟩

/-- **Source loop to `countForm`.** Every run of a source loop with the progress premise is
matched by a run of its rewrite, with the same values off the fresh names. -/
theorem while_to_countForm {R : Reading σ} {K : List Name} (F : FreshNames R K) {I : σ → Prop}
    {k n x E : Name} {c : Value} {b b' : List Statement} (hk : k ∈ K) (hn : n ∈ K)
    (hxK : x ∉ K) (hEK : E ∉ K) (hcK : FreeV K c)
    (hkw : k ∉ Params.writtenList b') (hnw : n ∉ Params.writtenList b') (hnk : n ≠ k)
    (hsim : ∀ {v u v' : σ} {e : Exit}, F.eqv v u → Run R v b v' e → e ≠ .brk →
      ∃ u', Run R u b' u' .normal ∧ F.eqv v' u')
    (hA : Advances R I c b x E) (hG : Guards R c x E) {s s' : σ}
    (h : Run R s [.whileLoop c b] s' .normal) (hI : I s) {u : σ} (he : F.eqv s u) :
    ∃ u', Run R u (countForm k n x E c b') u' .normal ∧ F.eqv s' u' :=
  count_to_countForm F hk hn hxK hEK hcK hkw hnw hnk hsim
    ((while_count hA hG h hI).2.2.2.2.2.2 _ (Int.self_le_toNat _)) he

/-! ## 12. `Exec.runCounter` runs a `Run` of the counter loop -/

theorem checkCounter_ok {i : Name} {bound : Value} {start : Int × Int} {j : Nat}
    {out : Expr.Frame} {w : Unit} (h : Exec.checkCounter i bound start j out = .ok w) :
    ∃ now, Exec.counterBounds i bound out = .ok now ∧ now.1 = start.1 + j + 1 ∧ now.2 = start.2 := by
  unfold Exec.checkCounter at h
  cases hb : Exec.counterBounds i bound out with
  | error => simp only [hb, bind, Except.bind] at h; cases h
  | ok now =>
    simp only [hb, bind, Except.bind] at h
    refine ⟨now, rfl, ?_⟩
    split at h
    · rename_i hc; simpa using hc
    · cases h

/-- The fold `Exec.runCounter` runs, from round `j` of `j + m`. -/
theorem counter_fold {R : Reading Expr.Frame} {body : Expr.Frame → Except String Expr.Frame}
    {k n : Name} {code : List Statement} {start : Int × Int}
    (hval : ∀ g p, Exec.counterBounds k (.ident n) g = .ok p → R.val g k = p.1 ∧ R.val g n = p.2)
    (hbody : ∀ g g', body g = .ok g' → Run R g code g' .normal) :
    ∀ (m j : Nat) (acc f' : Expr.Frame), j + m = (start.2 - start.1).toNat →
      R.val acc k = start.1 + j → R.val acc n = start.2 →
      (List.range' j m).foldlM (fun acc' i => do
          let out ← body acc'
          Exec.checkCounter k (.ident n) start i out
          return out) acc = .ok f' →
      Run R acc [.whileLoop (.binary .lt (.ident k) (.ident n)) code] f' .normal := by
  intro m
  induction m with
  | zero =>
    intro j acc f' hj hk hn h
    simp only [List.range'_zero, List.foldlM_nil] at h
    cases h
    have hf : R.test acc (.binary .lt (.ident k) (.ident n)) false :=
      test_lt_ident.mpr (by simp; omega)
    exact .whileDone hf (.nil acc)
  | succ m ih =>
    intro j acc f' hj hk hn h
    simp only [List.range'_succ, List.foldlM_cons] at h
    cases hb : body acc with
    | error => simp only [hb, bind, Except.bind] at h; cases h
    | ok out =>
      cases hc : Exec.checkCounter k (.ident n) start j out with
      | error => simp only [hb, hc, bind, Except.bind] at h; cases h
      | ok w =>
        simp only [hb, hc, bind, Except.bind, pure, Except.pure] at h
        obtain ⟨now, hnow, h₁, h₂⟩ := checkCounter_ok hc
        obtain ⟨hk', hn'⟩ := hval _ _ hnow
        have hlt : R.val acc k < R.val acc n := by omega
        exact .whileRound (test_lt_ident.mpr (by simp [hlt])) (hbody _ _ hb) (by decide)
          (ih (j + 1) out f' (by omega) (by rw [hk', h₁]; push_cast; ring) (by rw [hn', h₂]) h)

/-- **`Exec.runCounter` is sound for the counter loop.** If the executor's counter loop succeeds,
its result is a normal `Run` of the `while` loop, in any reading whose values of the counter and
the bound are those of `Exec.counterBounds` and in which each successful body step is a run of
the body. -/
theorem runCounter_sound (R : Reading Expr.Frame) {body : Expr.Frame → Except String Expr.Frame}
    {k n : Name} {code : List Statement} {f f' : Expr.Frame}
    (hshape : Exec.counterShape (.binary .lt (.ident k) (.ident n)) code = .ok (k, .ident n))
    (hval : ∀ g p, Exec.counterBounds k (.ident n) g = .ok p → R.val g k = p.1 ∧ R.val g n = p.2)
    (hbody : ∀ g g', body g = .ok g' → Run R g code g' .normal)
    (h : Exec.runCounter body f (.binary .lt (.ident k) (.ident n)) code = .ok f') :
    Run R f [.whileLoop (.binary .lt (.ident k) (.ident n)) code] f' .normal := by
  unfold Exec.runCounter at h
  simp only [hshape, bind, Except.bind] at h
  cases hb : Exec.counterBounds k (.ident n) f with
  | error => simp only [hb] at h; cases h
  | ok start =>
    simp only [hb] at h
    obtain ⟨hk, hn⟩ := hval _ _ hb
    exact counter_fold hval hbody (start.2 - start.1).toNat 0 f f' (by omega) (by rw [hk]; simp) hn
      (by rw [List.range_eq_range'] at h; exact h)

/-! ## 13. Nesting the rewritten inner loop in the outer body -/

theorem run_append_jump {R : Reading σ} {s s' : σ} {l₁ l₂ : List Statement} {e : Exit}
    (h : Run R s l₁ s' e) (hne : e ≠ .normal) : Run R s (l₁ ++ l₂) s' e := by
  induction h with
  | nil => exact absurd rfl hne
  | leaf hp hl _ ih => exact .leaf hp hl (ih hne)
  | branch b ht ha _ _ ih => exact .branch b ht ha (ih hne)
  | branchJump b ht ha he => exact .branchJump b ht ha he
  | cont => exact .cont
  | brk => exact .brk
  | whileDone ht _ ih => exact .whileDone ht (ih hne)
  | whileRound ht hb hne' _ _ ih => exact .whileRound ht hb hne' (ih hne)
  | whileBreak ht hb _ _ ih => exact .whileBreak ht hb (ih hne)

/-- A lone `while` loop is always left normally. -/
theorem run_while_normal {R : Reading σ} {c : Value} {b : List Statement} {s s' : σ} {e : Exit}
    (h : Run R s [.whileLoop c b] s' e) : e = .normal := by
  generalize hl : [Statement.whileLoop c b] = l at h
  induction h with
  | nil => cases hl
  | leaf hp => injection hl with h₁; subst h₁; simp [plain] at hp
  | branch => injection hl with h₁; cases h₁
  | branchJump => injection hl with h₁; cases h₁
  | cont => injection hl with h₁; cases h₁
  | brk => injection hl with h₁; cases h₁
  | whileDone _ hr => injection hl with _ h₂; subst h₂; cases hr; rfl
  | whileRound _ _ _ _ _ ih => exact ih hl
  | whileBreak _ _ hr => injection hl with _ h₂; subst h₂; cases hr; rfl

/-- **Congruence for nesting.** Replacing `mid` by a part that simulates its normal runs, inside
`pre ++ mid ++ post` with `pre` and `post` free of the fresh names, keeps the simulation. -/
theorem seq_sim {R : Reading σ} {K : List Name} (F : FreshNames R K)
    {pre mid mid' post : List Statement} (hpre : Free K pre) (hpost : Free K post)
    (hmidn : ∀ {v v' : σ} {e : Exit}, Run R v mid v' e → e = .normal)
    (hmid : ∀ {v u v' : σ}, F.eqv v u → Run R v mid v' .normal →
      ∃ u', Run R u mid' u' .normal ∧ F.eqv v' u')
    {v v' : σ} {e : Exit} (h : Run R v (pre ++ mid ++ post) v' e) {u : σ} (he : F.eqv v u) :
    ∃ u', Run R u (pre ++ mid' ++ post) u' e ∧ F.eqv v' u' := by
  rw [List.append_assoc] at h ⊢
  rcases run_append h with ⟨v₁, h₁, h₂⟩ | ⟨h₁, hne⟩
  · obtain ⟨u₁, hu₁, he₁⟩ := run_sim F h₁ hpre he
    rcases run_append h₂ with ⟨v₂, h₃, h₄⟩ | ⟨h₃, hne'⟩
    · obtain ⟨u₂, hu₂, he₂⟩ := hmid he₁ h₃
      obtain ⟨u', hu', he'⟩ := run_sim F h₄ hpost he₂
      exact ⟨u', run_append_normal hu₁ (run_append_normal hu₂ hu'), he'⟩
    · exact absurd (hmidn h₃) hne'
  · obtain ⟨u', hu', he'⟩ := run_sim F h₁ hpre he
    exact ⟨u', run_append_jump hu' hne, he'⟩

/-- The rewritten inner loop simulates the source inner loop (`DD:343` or `DD:612`). -/
theorem inner_to_countForm {R : Reading σ} {K : List Name} (F : FreshNames R K) {k n : Name}
    {ib : List Statement} (hk : k ∈ K) (hn : n ∈ K)
    (hxK : `token_idx ∉ K) (hEK : `token_end_idx ∉ K) (hcK : FreeV K innerC)
    (hkw : k ∉ Params.writtenList (elimCont ib)) (hnw : n ∉ Params.writtenList (elimCont ib))
    (hnk : n ≠ k) (hfree : Free K (elimCont ib))
    (hel : ∀ {s s' : σ} {e : Exit}, Run R s ib s' e → e ≠ .brk ∧ Run R s (elimCont ib) s' .normal)
    (hA : Advances R (fun _ => True) innerC ib `token_idx `token_end_idx)
    {v u v' : σ} (he : F.eqv v u) (h : Run R v [.whileLoop innerC ib] v' .normal) :
    ∃ u', Run R u (countForm k n `token_idx `token_end_idx innerC (elimCont ib)) u' .normal ∧
      F.eqv v' u' :=
  while_to_countForm F hk hn hxK hEK hcK hkw hnw hnk
    (fun he' hr _ => run_sim F (hel hr).2 hfree he') hA (guards_and guards_lt) h trivial he

/-! ### The three kernels -/

/-- The fresh names of the K25 rewrite. -/
def k25Fresh : List Name := [`k25_send_round, `k25_send_rounds, `k25_chunk_round, `k25_chunk_rounds]
def k26Fresh : List Name := [`k26_send_round, `k26_send_rounds, `k26_chunk_round, `k26_chunk_rounds]
def k28Fresh : List Name := [`k28_send_round, `k28_send_rounds]

/-- The rewritten outer bodies. -/
def k25OuterBody : List Statement :=
  k25Outer.take 4 ++ countForm `k25_chunk_round `k25_chunk_rounds `token_idx `token_end_idx innerC
    (elimCont k25Inner) ++ k25Outer.drop 5
def k26OuterBody : List Statement :=
  k26Outer.take 4 ++ countForm `k26_chunk_round `k26_chunk_rounds `token_idx `token_end_idx innerC
    (elimCont k26Inner) ++ k26Outer.drop 5

theorem k25Rewritten_eq :
    k25Rewritten = countForm `k25_send_round `k25_send_rounds `token_idx `token_end_idx outerC
      k25OuterBody := rfl
theorem k26Rewritten_eq :
    k26Rewritten = countForm `k26_send_round `k26_send_rounds `token_idx `token_end_idx outerC
      k26OuterBody := rfl

theorem k25Outer_split4 : k25Outer = k25Outer.take 4 ++ [.whileLoop innerC k25Inner] ++ k25Outer.drop 5 := by
  rfl
theorem k26Outer_split4 : k26Outer = k26Outer.take 4 ++ [.whileLoop innerC k26Inner] ++ k26Outer.drop 5 := by
  rfl

/-- The syntactic side conditions of the K25 and K26 rewrites. -/
theorem k25_fresh_checks :
    `token_idx ∉ k25Fresh ∧ `token_end_idx ∉ k25Fresh ∧ FreeV k25Fresh innerC ∧
    FreeV k25Fresh outerC ∧ Free k25Fresh (elimCont k25Inner) ∧ Free k25Fresh (k25Outer.take 4) ∧
    Free k25Fresh (k25Outer.drop 5) ∧
    `k25_chunk_round ∉ Params.writtenList (elimCont k25Inner) ∧
    `k25_chunk_rounds ∉ Params.writtenList (elimCont k25Inner) ∧
    `k25_send_round ∉ Params.writtenList k25OuterBody ∧
    `k25_send_rounds ∉ Params.writtenList k25OuterBody ∧
    (deltasL `k25_send_round k25Outer).map normalOnly = some true := by decide +kernel

theorem k26_fresh_checks :
    `token_idx ∉ k26Fresh ∧ `token_end_idx ∉ k26Fresh ∧ FreeV k26Fresh innerC ∧
    FreeV k26Fresh outerC ∧ Free k26Fresh (elimCont k26Inner) ∧ Free k26Fresh (k26Outer.take 4) ∧
    Free k26Fresh (k26Outer.drop 5) ∧
    `k26_chunk_round ∉ Params.writtenList (elimCont k26Inner) ∧
    `k26_chunk_rounds ∉ Params.writtenList (elimCont k26Inner) ∧
    `k26_send_round ∉ Params.writtenList k26OuterBody ∧
    `k26_send_rounds ∉ Params.writtenList k26OuterBody ∧
    (deltasL `k26_send_round k26Outer).map normalOnly = some true := by decide +kernel

theorem k28_fresh_checks :
    `token_idx ∉ k28Fresh ∧ `token_end_idx ∉ k28Fresh ∧ FreeV k28Fresh outerC ∧
    Free k28Fresh k28Loop ∧
    `k28_send_round ∉ Params.writtenList k28Loop ∧ `k28_send_rounds ∉ Params.writtenList k28Loop ∧
    (deltasL `k28_send_round k28Loop).map normalOnly = some true := by decide +kernel

/-- **K25 (`DD:332` with `DD:343` inside): every run of the source loop is matched by a run of
the rewritten loop `k25Rewritten`**, with the same values off the four fresh names. The premise
`num_max_send_tokens ≥ 1` is the one of `k25_outer_progress`. -/
theorem k25_to_rewritten {R : Reading σ} (F : FreshNames R k25Fresh) {s s' : σ}
    (hM : SendChunk R s) (h : Run R s [.whileLoop outerC k25Outer] s' .normal) :
    ∃ u', Run R s k25Rewritten u' .normal ∧ F.eqv s' u' := by
  obtain ⟨hx, hE, hci, hco, hfi, hfp, hfq, hw₁, hw₂, hw₃, hw₄, hno⟩ := k25_fresh_checks
  obtain ⟨A, hA, hnA⟩ := exists_of_map hno
  have hinner : ∀ {v u v' : σ}, F.eqv v u → Run R v [.whileLoop innerC k25Inner] v' .normal →
      ∃ u', Run R u (countForm `k25_chunk_round `k25_chunk_rounds `token_idx `token_end_idx
        innerC (elimCont k25Inner)) u' .normal ∧ F.eqv v' u' :=
    fun he hr => inner_to_countForm F (by decide) (by decide) hx hE hci hw₁ hw₂ (by decide) hfi
      (fun hr' => k25_inner_elimCont R hr') (k25_inner_progress R) he hr
  have hsim : ∀ {v u v' : σ} {e : Exit}, F.eqv v u → Run R v k25Outer v' e → e ≠ .brk →
      ∃ u', Run R u k25OuterBody u' .normal ∧ F.eqv v' u' := by
    intro v u v' e he hr _
    have hen := run_normal hr hA hnA
    subst hen
    rw [k25Outer_split4] at hr
    exact seq_sim F hfp hfq run_while_normal hinner hr he
  rw [k25Rewritten_eq]
  exact while_to_countForm F (by decide) (by decide) hx hE hco hw₃ hw₄ (by decide) hsim
    (k25_outer_progress R) guards_lt h hM (F.refl s)

/-- **K26 (`DD:601` with `DD:612` inside).** -/
theorem k26_to_rewritten {R : Reading σ} (F : FreshNames R k26Fresh) {s s' : σ}
    (hM : SendChunk R s) (h : Run R s [.whileLoop outerC k26Outer] s' .normal) :
    ∃ u', Run R s k26Rewritten u' .normal ∧ F.eqv s' u' := by
  obtain ⟨hx, hE, hci, hco, hfi, hfp, hfq, hw₁, hw₂, hw₃, hw₄, hno⟩ := k26_fresh_checks
  obtain ⟨A, hA, hnA⟩ := exists_of_map hno
  have hinner : ∀ {v u v' : σ}, F.eqv v u → Run R v [.whileLoop innerC k26Inner] v' .normal →
      ∃ u', Run R u (countForm `k26_chunk_round `k26_chunk_rounds `token_idx `token_end_idx
        innerC (elimCont k26Inner)) u' .normal ∧ F.eqv v' u' :=
    fun he hr => inner_to_countForm F (by decide) (by decide) hx hE hci hw₁ hw₂ (by decide) hfi
      (fun hr' => k26_inner_elimCont R hr') (k26_inner_progress R) he hr
  have hsim : ∀ {v u v' : σ} {e : Exit}, F.eqv v u → Run R v k26Outer v' e → e ≠ .brk →
      ∃ u', Run R u k26OuterBody u' .normal ∧ F.eqv v' u' := by
    intro v u v' e he hr _
    have hen := run_normal hr hA hnA
    subst hen
    rw [k26Outer_split4] at hr
    exact seq_sim F hfp hfq run_while_normal hinner hr he
  rw [k26Rewritten_eq]
  exact while_to_countForm F (by decide) (by decide) hx hE hco hw₃ hw₄ (by decide) hsim
    (k26_outer_progress R) guards_lt h hM (F.refl s)

/-- **K28 (`DC:171`).** -/
theorem k28_to_rewritten {R : Reading σ} (F : FreshNames R k28Fresh) {s s' : σ}
    (hM : SendChunk R s) (h : Run R s [.whileLoop outerC k28Loop] s' .normal) :
    ∃ u', Run R s k28Rewritten u' .normal ∧ F.eqv s' u' := by
  obtain ⟨hx, hE, hco, hf, hw₁, hw₂, hno⟩ := k28_fresh_checks
  obtain ⟨A, hA, hnA⟩ := exists_of_map hno
  exact while_to_countForm F (by decide) (by decide) hx hE hco hw₁ hw₂ (by decide)
    (fun he hr _ => by
      have hen := run_normal hr hA hnA
      subst hen
      exact run_sim F hr hf he)
    (k28_progress R) guards_lt h hM (F.refl s)

end VeriTile.Bench.TileScaleDeepEPV1.TokenLoops
