import VeriTile.TileLang.Scale.PutCutMeta
import VeriTile.TileLang.Scale.ResolverProgram
import VeriTile.Meta.StatementAudit

/-! UNSIGNED (#2774 Phase 1 PR 3). Partition lemmas, pre-cursor empty-thread `T.put_block`
elimination (`PutBlockCut.dropEmpty`), and cursor metatheorems for `Cursor.resolveCutWithPutBlock`
and `Cursor.resolvePutBlock`, leaving `PutBlockCut.lean`, `Cursor.lean`, `CursorLoop.lean`,
`CursorNested.lean`, `ResolverProgram.lean`, and every frozen definition untouched.

- **Partition & Ownership** (`PutBlockCut.elems_disjoint`, `elems_complete`,
  `elems_empty_of_ge_chunks`, `elems_nonempty_zero`, `elems_nodup`, `elems_pairwise_lt`):
  every element `i < n` belongs to a unique thread `t < B`; any nonzero thread `t ≥ n / c`
  owns no element (`elems B c n t = []`), matching `tl::threadgroup_cp<N>` when `N / c < B`.
- **Pre-cursor empty-thread rewrite** (`PutBlockCut.isEmptyCall`, `PutBlockCut.dropEmptyStmt`,
  `PutBlockCut.dropEmpty`): computable AST rewrite that drops `.invoke `T.put_block args` iff
  the call is well-formed in the pre-cursor frame with static positive `size` and chunk length `c`
  such that `elems B c n t = []`, recursing into `.branch`, `.loop`, `.whileLoop`, `.role`, and
  `.kernel`. Never drops an active thread's call (`dropEmpty_preserves_nonempty_putBlock`),
  leaves non-empty bodies unchanged (`dropEmpty_id_of_nonempty`), and closes the empty-thread
  `T.put_block` open gap before the cursor runs.
- **Cursor metatheorems** (`Cursor.site_putBlock`, `resolveCutWithPutBlock_putBlock`,
  `putBlockSize_congr`, `putBlockPlan_congr`, `putBlockPlan_spec`, `putBlockPlan_disjoint`,
  `resolvePutBlock_spec`, `resolvePutBlock_nonThread`, `putBlock_pair`,
  `resolvePutBlock_keeps`, `resolvePutBlock_readFree`, `resolvePutBlock_scoped`):
  mirror `PutVecCutMeta.lean` for `Cursor.cutAfterWithPutBlock` / `Cursor.resolvePutBlock`. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec
open VeriTile.Triton (MemCell)

/-! ## Part 1: Partition, Ownership, and Step Lemmas -/

namespace PutBlockCut

/-- Distinct threads own disjoint sets of elements. -/
theorem elems_disjoint {B c n t₁ t₂ i : Nat} (hne : t₁ ≠ t₂)
    (h₁ : i ∈ elems B c n t₁) : i ∉ elems B c n t₂ := by
  intro h₂
  rw [mem_elems] at h₁ h₂
  exact hne (h₁.2.symm.trans h₂.2)

/-- Every element `i < n` belongs to a unique thread `t < B` in a non-empty block. -/
theorem elems_complete {B c n i : Nat} (hB : 0 < B) (hi : i < n) :
    ∃! t, t < B ∧ i ∈ elems B c n t := by
  refine ⟨owner B c n i, ⟨owner_lt hB, mem_elems.mpr ⟨hi, rfl⟩⟩, ?_⟩
  rintro t ⟨-, ht⟩
  exact (mem_elems.mp ht).2.symm

/-- Every element in `elems B c n t` is below `n`. -/
theorem elems_lt {B c n t i : Nat} (hi : i ∈ elems B c n t) : i < n :=
  (mem_elems.mp hi).1

/-- Any nonzero thread `t` at or above the whole-chunk count `n / c` owns no element. -/
theorem elems_empty_of_ge_chunks {B c n t : Nat} (ht : 0 < t) (hle : n / c ≤ t) :
    elems B c n t = [] := by
  rw [List.eq_nil_iff_forall_not_mem]
  intro i hi
  obtain ⟨-, ho⟩ := mem_elems.mp hi
  unfold owner at ho
  split at ho
  · rename_i hlt
    have hc : 0 < c := by
      cases c with
      | zero => simp at hlt
      | succ _ => exact Nat.succ_pos _
    have hdiv : i / c < n / c := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
    have hmod : i / c % B ≤ i / c := Nat.mod_le _ _
    omega
  · omega

/-- Thread 0 always owns element `0` whenever `0 < n`. -/
theorem elems_nonempty_zero {B c n : Nat} (hn : 0 < n) : elems B c n 0 ≠ [] := by
  intro h
  have h0 : 0 ∈ elems B c n 0 := by
    rw [mem_elems]
    refine ⟨hn, ?_⟩
    unfold owner
    split <;> simp
  rw [h] at h0
  cases h0

/-- Each thread's element list has no duplicates. -/
theorem elems_nodup (B c n t : Nat) : (elems B c n t).Nodup :=
  List.nodup_range.filter _

/-- Each thread's elements are strictly increasing. -/
theorem elems_pairwise_lt (B c n t : Nat) : (elems B c n t).Pairwise (· < ·) :=
  List.pairwise_lt_range.filter _

/-- An empty element list is always refused by `PutBlockCut.step`. -/
theorem step_nil {α : Type} (a : Agent) (P : PutCut.Plan) (k : Nat) (value : Option Expr.Scalar)
    (again : Nat → Option Expr.Scalar → α) (done : α) :
    step a P [] k value again done = .error "put_block thread has no element" := rfl

/-- Even event `2 * j`: plain load of source element `es[j]`. -/
theorem step_load {α : Type} {a : Agent} {P : PutCut.Plan} {es : List Nat} {j i : Nat}
    {value : Option Expr.Scalar} {again : Nat → Option Expr.Scalar → α} {done : α}
    (hi : es[j]? = some i) :
    step a P es (2 * j) value again done =
      .ok (.emitGroup ⟨a, .access .load (PutCut.shift P.src i) .plain, .noValue⟩ []
        (PutCut.loadResult (again (2 * j + 1)))) := by
  have h2 : 2 * j / 2 = j := by omega
  simp [step, h2, hi, row_args]; rfl

/-- Odd event `2 * j + 1`: plain store of the loaded cell to destination element `es[j]`. -/
theorem step_store {α : Type} {a : Agent} {P : PutCut.Plan} {es : List Nat} {j i : Nat}
    {v : Expr.Scalar} {x : MemCell} {again : Nat → Option Expr.Scalar → α} {done : α}
    (hi : es[j]? = some i) (hx : PutCut.ofScalar v = some x) :
    step a P es (2 * j + 1) (some v) again done =
      .ok (.emitGroup ⟨a, .access .store (PutCut.shift P.dst i) .plain, .store x⟩ []
        fun _ => .ok (if j + 1 < es.length then again (2 * j + 2) none else done)) := by
  have h2 : (2 * j + 1) / 2 = j := by omega
  have h3 : (2 * j + 1) % 2 = 1 := by omega
  simp [step, h2, hi, row_args, hx, h3]; rfl

/-- One event of `PutBlockCut.step`. -/
theorem step_spec {α : Type} {a : Agent} {P : PutCut.Plan} {es : List Nat} {k : Nat}
    {value : Option Expr.Scalar} {again : Nat → Option Expr.Scalar → α} {done : α}
    {n : Next (Except String α)} (h : step a P es k value again done = .ok n) :
    ∃ i, es[k / 2]? = some i ∧
      ((k % 2 = 0 ∧ n = .emitGroup ⟨a, .access .load (PutCut.shift P.src i) .plain, .noValue⟩ []
          (PutCut.loadResult (again (k + 1)))) ∨
       (k % 2 = 1 ∧ ∃ v x, value = some v ∧ PutCut.ofScalar v = some x ∧
          n = .emitGroup ⟨a, .access .store (PutCut.shift P.dst i) .plain, .store x⟩ []
            fun _ => .ok (if k / 2 + 1 < es.length then again (k + 1) none else done))) := by
  unfold step at h
  cases hi : es[k / 2]? with
  | none => simp [hi] at h
  | some i =>
    refine ⟨i, rfl, ?_⟩
    by_cases hk : k % 2 = 0
    · simp [hi, hk, row_args] at h
      exact .inl ⟨hk, by cases h; rfl⟩
    · refine .inr ⟨by omega, ?_⟩
      cases hv : value with
      | none => simp [hi, hk, hv, row_args] at h
      | some v =>
        cases hx : PutCut.ofScalar v with
        | none => simp [hi, hk, hv, hx, row_args] at h
        | some x =>
          simp [hi, hk, hv, hx, row_args] at h
          exact ⟨v, x, rfl, hx, by cases h; rfl⟩

/-! ## Part 2: Pre-cursor Empty-Thread `T.put_block` Rewrite (`dropEmpty`) -/

open private scaleArg? from VeriTile.TileLang.DSL.Accepted

/-- Computable static `T.put_block` size evaluator over `f.names`, `f.fixed`, `f.floats`,
agreeing with `Cursor.putBlockSize` on every frame with the same lexical environment. -/
def staticSize (f : Expr.Frame) : Option Value → Except String Nat
  | some (.integer n) => .ok n
  | some (.ident h) =>
    if h ∈ f.fixed then
      match f.names.lookup h with
      | some (.integer n) => if 0 ≤ n then .ok n.toNat else .error "negative put_block size"
      | _ => .error "unbound put_block size"
    else .error "unbound put_block size"
  | some v =>
    if Cursor.isStaticSizeExpr f.fixed v then
      match Expr.eval f v with
      | .ok (.integer n) => if 0 ≤ n then .ok n.toNat else .error "negative put_block size"
      | .ok _ => .error "expected an integer put_block size"
      | .error e => .error e
    else .error "expected a literal or launch-bound put_block size"
  | none => .error "expected a literal or launch-bound put_block size"

/-- Computable chunk-length extractor from a `T.address_of(buf[...])` source operand using
only the buffer binding's dtype and `int64` flag in `f.names` (so loop-bound index expressions
do not need to be evaluated pre-cursor). -/
def srcChunk (f : Expr.Frame) : Value → Option Nat
  | .call `T.address_of [.pos (.index b _)] =>
    match f.names.lookup b with
    | some (.region view) => PutVec.chunk view.dtype view.int64
    | _ => none
  | _ => none

/-- Computable predicate: returns `Bool.true` iff `args` is a syntactically well-bound
`T.put_block` call whose static size `n > 0` and source buffer chunk length `c` yield
`elems B c n t = []` for thread `t < B` in a `B`-thread block (`0 < B`). Malformed or
non-static calls return `Bool.false` so `resolvePutBlock` can report them. -/
def isEmptyCall (B t : Nat) (f : Expr.Frame) (args : List Argument) : Bool :=
  if !(0 < B && t < B) then Bool.false
  else if !TileSignature.binds ⟨[`src, `dst, `size, `dst_pe], 3, 4⟩ args then Bool.false
  else
    match scaleArg? args `src 0, staticSize f (scaleArg? args `size 2) with
    | some src, .ok n =>
      if 0 < n then
        match srcChunk f src with
        | some c => (elems B c n t).isEmpty
        | none => Bool.false
      else Bool.false
    | _, _ => Bool.false

mutual
/-- Drop a `T.put_block` call when thread `t` of a `B`-thread block owns no element of it;
recurse into structured control flow. -/
def dropEmptyStmt (B t : Nat) (f : Expr.Frame) : Statement → List Statement
  | .invoke fn args =>
    if fn == `T.put_block && isEmptyCall B t f args then [] else [.invoke fn args]
  | .branch c yes no => [.branch c (dropEmpty B t f yes) (dropEmpty B t f no)]
  | .loop bs it args body => [.loop bs it args (dropEmpty B t f body)]
  | .whileLoop c body => [.whileLoop c (dropEmpty B t f body)]
  | .role n body => [.role n (dropEmpty B t f body)]
  | .kernel grid bs body => [.kernel grid bs (dropEmpty B t f body)]
  | s => [s]

/-- Pre-cursor rewrite dropping every empty-thread `T.put_block` statement in `ss`. -/
def dropEmpty (B t : Nat) (f : Expr.Frame) : List Statement → List Statement
  | [] => []
  | s :: ss => dropEmptyStmt B t f s ++ dropEmpty B t f ss
end

mutual
/-- Proposition stating that `s` contains no `T.put_block` call for which `isEmptyCall` holds. -/
def noEmptyStmt (B t : Nat) (f : Expr.Frame) : Statement → Prop
  | .invoke fn args => fn = `T.put_block → isEmptyCall B t f args = Bool.false
  | .branch _ yes no => noEmpty B t f yes ∧ noEmpty B t f no
  | .loop _ _ _ body => noEmpty B t f body
  | .whileLoop _ body => noEmpty B t f body
  | .role _ body => noEmpty B t f body
  | .kernel _ _ body => noEmpty B t f body
  | _ => True

/-- Proposition stating that `ss` contains no `T.put_block` call for which `isEmptyCall` holds. -/
def noEmpty (B t : Nat) (f : Expr.Frame) : List Statement → Prop
  | [] => True
  | s :: ss => noEmptyStmt B t f s ∧ noEmpty B t f ss
end

private theorem isStaticSizeExpr_evalReads (f : Expr.Frame) :
    ∀ v, Cursor.isStaticSizeExpr f.fixed v = Bool.true → Expr.evalReads f v = ∅
  | .integer _, _ => rfl
  | .ident _, _ => rfl
  | .neg x, h => isStaticSizeExpr_evalReads f x h
  | .binary op x y, h => by
    cases op with
    | add | sub | mul | floorDiv | mod =>
      simp only [Cursor.isStaticSizeExpr, Bool.and_eq_true] at h
      simp [Expr.evalReads, isStaticSizeExpr_evalReads f x h.1, isStaticSizeExpr_evalReads f y h.2]
    | _ => simp [Cursor.isStaticSizeExpr] at h
  | .decimal _, h | .string _, h | .boolean _, h | .tuple _, h | .list _, h
  | .index _ _, h | .not _, h | .conditional _ _ _, h | .call _ _, h
  | .layout _ _ _, h | .layoutMap _ _, h => by
    simp [Cursor.isStaticSizeExpr] at h

private theorem eval_frame_eq {f : Expr.Frame} {q : Cursor} {v : Value}
    (hn : f.names = q.names) (hf : f.fixed = q.fixed) (hl : f.floats = q.floats)
    (hs : Cursor.isStaticSizeExpr q.fixed v = Bool.true) :
    Expr.eval (q.frame (.single default)) v = Expr.eval f v := by
  have hreads : Expr.evalReads f v = ∅ := isStaticSizeExpr_evalReads f v (by rwa [hf])
  have heq : q.frame (.single default) = { f with memory := .single default } := by
    cases f; cases q; simp only at hn hf hl; subst hn hf hl; rfl
  rw [heq]
  exact (Expr.eval_congr f (.single default) v (by rw [hreads]; intro _ hp; cases hp)).1

/-- `staticSize f` agrees with `q.putBlockSize` whenever `f` and `q` share lexical state. -/
theorem staticSize_eq_putBlockSize {f : Expr.Frame} {q : Cursor} (ov : Option Value)
    (hn : f.names = q.names) (hf : f.fixed = q.fixed) (hl : f.floats = q.floats) :
    staticSize f ov = q.putBlockSize ov := by
  cases ov with
  | none => rfl
  | some v =>
    cases v with
    | integer n => rfl
    | ident h => simp only [staticSize, Cursor.putBlockSize, hn, hf]; rfl
    | _ =>
      simp only [staticSize, Cursor.putBlockSize, hf]
      split
      · rw [eval_frame_eq hn hf hl ‹_›]; rfl
      · rfl

private theorem select_dtype_int64 {v d : Expr.Region} {subs : List Expr.Subscript}
    (h : v.select subs = .ok d) : d.dtype = v.dtype ∧ d.int64 = v.int64 := by
  unfold Expr.Region.select at h
  simp only [pure_bind] at h
  split at h
  · obtain ⟨r, -, h⟩ := Expr.bind_ok h
    simp only [pure, Except.pure, Except.ok.injEq] at h
    subst h
    exact ⟨rfl, rfl⟩
  · cases h

/-- Whenever `PutCut.range f v n = .ok r`, `srcChunk f v` yields `PutVec.chunk r.dtype r.int64`. -/
theorem range_srcChunk {f : Expr.Frame} {v : Value} {n : Nat} {r : Expr.Region}
    (h : PutCut.range f v n = .ok r) :
    srcChunk f v = PutVec.chunk r.dtype r.int64 := by
  unfold PutCut.range at h
  dsimp only [Bind.bind, Except.bind, Pure.pure, Except.pure] at h
  split at h; swap; · cases h
  rename_i b cs
  split at h; swap; · cases h
  split at h; swap; · cases h
  rename_i view hlu
  obtain ⟨subs, -, h⟩ := Expr.bind_ok h
  split at h; swap; · cases h
  obtain ⟨r', hsel, h⟩ := Expr.bind_ok h
  split at h; swap; · cases h
  cases h
  obtain ⟨hd, hi⟩ := select_dtype_int64 hsel
  simp [srcChunk, hlu, hd, hi]

/-- Any non-`T.put_block` leaf statement is left unchanged by `dropEmptyStmt`. -/
theorem dropEmpty_other (B t : Nat) (f : Expr.Frame) (s : Statement)
    (hpb : ∀ args, s ≠ .invoke `T.put_block args)
    (hbr : ∀ c y n, s ≠ .branch c y n)
    (hlp : ∀ bs it a b, s ≠ .loop bs it a b)
    (hwh : ∀ c b, s ≠ .whileLoop c b)
    (hro : ∀ n b, s ≠ .role n b)
    (hke : ∀ g bs b, s ≠ .kernel g bs b) :
    dropEmptyStmt B t f s = [s] := by
  cases s with
  | invoke fn args =>
    by_cases hfn : fn = `T.put_block
    · exact absurd (by subst hfn; rfl) (hpb args)
    · simp [dropEmptyStmt, hfn]
  | branch c y n => exact absurd rfl (hbr c y n)
  | loop bs it a b => exact absurd rfl (hlp bs it a b)
  | whileLoop c b => exact absurd rfl (hwh c b)
  | role n b => exact absurd rfl (hro n b)
  | kernel g bs b => exact absurd rfl (hke g bs b)
  | _ => rfl

/-- An empty-thread `T.put_block` at the head of a statement list is dropped. -/
theorem dropEmpty_drops_empty (B t : Nat) (f : Expr.Frame) (args : List Argument)
    (rest : List Statement) (h : isEmptyCall B t f args = Bool.true) :
    dropEmpty B t f (.invoke `T.put_block args :: rest) = dropEmpty B t f rest := by
  simp [dropEmpty, dropEmptyStmt, h]

/-- A non-empty `T.put_block` at the head of a statement list is preserved. -/
theorem dropEmpty_keeps_nonempty (B t : Nat) (f : Expr.Frame) (args : List Argument)
    (rest : List Statement) (h : isEmptyCall B t f args = Bool.false) :
    dropEmpty B t f (.invoke `T.put_block args :: rest) =
      .invoke `T.put_block args :: dropEmpty B t f rest := by
  simp [dropEmpty, dropEmptyStmt, h]

/-- `dropEmpty` distributes over list append. -/
theorem dropEmpty_append (B t : Nat) (f : Expr.Frame) :
    ∀ xs ys : List Statement,
      dropEmpty B t f (xs ++ ys) = dropEmpty B t f xs ++ dropEmpty B t f ys
  | [], _ => rfl
  | s :: xs, ys => by
    simp [dropEmpty, dropEmpty_append B t f xs ys, List.append_assoc]

mutual
/-- A statement with no empty `T.put_block` call is unchanged by `dropEmptyStmt`. -/
theorem dropEmptyStmt_id_of_nonempty (B t : Nat) (f : Expr.Frame) :
    ∀ s : Statement, noEmptyStmt B t f s → dropEmptyStmt B t f s = [s]
  | .invoke fn args, h => by
    by_cases hfn : fn = `T.put_block
    · subst hfn
      simp [dropEmptyStmt, h rfl]
    · simp [dropEmptyStmt, hfn]
  | .branch c yes no, ⟨hy, hn⟩ => by
    simp [dropEmptyStmt, dropEmpty_id_of_nonempty B t f yes hy,
      dropEmpty_id_of_nonempty B t f no hn]
  | .loop bs it args body, h => by
    simp [dropEmptyStmt, dropEmpty_id_of_nonempty B t f body h]
  | .whileLoop c body, h => by
    simp [dropEmptyStmt, dropEmpty_id_of_nonempty B t f body h]
  | .role n body, h => by
    simp [dropEmptyStmt, dropEmpty_id_of_nonempty B t f body h]
  | .kernel g bs body, h => by
    simp [dropEmptyStmt, dropEmpty_id_of_nonempty B t f body h]
  | .assign _ _, _ | .annotate _ _ _, _ | .update _ _ _, _ | .ret _, _
  | .assertStatic _ _, _ | .breakLoop, _ | .continueLoop, _ => rfl

/-- If no `T.put_block` call in `ss` is empty for `(B, t, f)`, `dropEmpty` is the identity. -/
theorem dropEmpty_id_of_nonempty (B t : Nat) (f : Expr.Frame) :
    ∀ ss : List Statement, noEmpty B t f ss → dropEmpty B t f ss = ss
  | [], _ => rfl
  | s :: ss, ⟨hs, hss⟩ => by
    simp [dropEmpty, dropEmptyStmt_id_of_nonempty B t f s hs,
      dropEmpty_id_of_nonempty B t f ss hss]
end

private theorem noEmpty_append (B t : Nat) (f : Expr.Frame) :
    ∀ (xs ys : List Statement), noEmpty B t f xs → noEmpty B t f ys →
      noEmpty B t f (xs ++ ys)
  | [], _, _, hy => hy
  | _ :: xs, ys, ⟨hx, hxs⟩, hy => ⟨hx, noEmpty_append B t f xs ys hxs hy⟩

mutual
/-- Every statement emitted by `dropEmptyStmt` satisfies `noEmpty`. -/
theorem noEmpty_dropEmptyStmt (B t : Nat) (f : Expr.Frame) :
    ∀ s : Statement, noEmpty B t f (dropEmptyStmt B t f s)
  | .invoke fn args => by
    by_cases hfn : fn = `T.put_block
    · subst hfn
      cases h : isEmptyCall B t f args <;> simp [dropEmptyStmt, h, noEmpty, noEmptyStmt]
    · simp [dropEmptyStmt, hfn, noEmpty, noEmptyStmt]
  | .branch c yes no =>
    ⟨⟨noEmpty_dropEmpty B t f yes, noEmpty_dropEmpty B t f no⟩, trivial⟩
  | .loop bs it args body => ⟨noEmpty_dropEmpty B t f body, trivial⟩
  | .whileLoop c body => ⟨noEmpty_dropEmpty B t f body, trivial⟩
  | .role n body => ⟨noEmpty_dropEmpty B t f body, trivial⟩
  | .kernel g bs body => ⟨noEmpty_dropEmpty B t f body, trivial⟩
  | .assign _ _ | .annotate _ _ _ | .update _ _ _ | .ret _
  | .assertStatic _ _ | .breakLoop | .continueLoop => ⟨trivial, trivial⟩

/-- The output of `dropEmpty` contains no empty-thread `T.put_block` calls. -/
theorem noEmpty_dropEmpty (B t : Nat) (f : Expr.Frame) :
    ∀ ss : List Statement, noEmpty B t f (dropEmpty B t f ss)
  | [] => trivial
  | s :: ss => noEmpty_append B t f _ _ (noEmpty_dropEmptyStmt B t f s) (noEmpty_dropEmpty B t f ss)
end

/-- `dropEmpty` is idempotent. -/
theorem dropEmpty_idem (B t : Nat) (f : Expr.Frame) (ss : List Statement) :
    dropEmpty B t f (dropEmpty B t f ss) = dropEmpty B t f ss :=
  dropEmpty_id_of_nonempty B t f _ (noEmpty_dropEmpty B t f ss)

/-- Decompose an admitted `Cursor.putBlockPlan` into its validated fields. -/
private theorem putBlockPlan_ok_parts {q : Cursor} {a : Agent} {args : List Argument}
    {P : PutCut.Plan} {c : Nat} (h : q.putBlockPlan a args = .ok (P, c)) :
    TileSignature.binds ⟨[`src, `dst, `size, `dst_pe], 3, 4⟩ args = Bool.true ∧
    (∃ src s, scaleArg? args `src 0 = some src ∧
      PutCut.range (q.frame (.single default)) src P.size = .ok s ∧
      PutVec.chunk s.dtype s.int64 = some c) ∧
    q.putBlockSize (scaleArg? args `size 2) = .ok P.size ∧
    0 < P.size ∧ P.src.offset % c = 0 ∧ P.dst.offset % c = 0 ∧
    PutCut.disjoint P.src P.dst P.size = Bool.true := by
  unfold Cursor.putBlockPlan at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  repeat' (split at h)
  all_goals first | (cases h; done) | skip
  all_goals
    cases h
    have hal : (decide (_ % _ = 0) && decide (_ % _ = 0)) = Bool.true := ‹_›
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hal
    exact ⟨‹_›, ⟨_, _, ‹_›, ‹_›, ‹_›⟩, ‹_›, ‹_›, hal.1, hal.2, ‹_›⟩

/-- Helper connecting an admitted `putBlockPlan` to `isEmptyCall`. -/
private theorem isEmptyCall_of_putBlockPlan {q : Cursor} {a : Agent} {args : List Argument}
    {P : PutCut.Plan} {c B t : Nat} {f : Expr.Frame}
    (hn : f.names = q.names) (hf : f.fixed = q.fixed) (hl : f.floats = q.floats)
    (hP : q.putBlockPlan a args = .ok (P, c)) (hB : 0 < B) (ht : t < B) :
    isEmptyCall B t f args = (elems B c P.size t).isEmpty := by
  obtain ⟨hbinds, ⟨src, s, hsrc, hsrange, hchunk⟩, hsz, hnpos, -, -, -⟩ := putBlockPlan_ok_parts hP
  have hst : staticSize f (scaleArg? args `size 2) = .ok P.size :=
    (staticSize_eq_putBlockSize _ hn hf hl).trans hsz
  have hsc : srcChunk f src = some c := by
    have h1 := range_srcChunk hsrange
    have h2 : srcChunk f src = srcChunk (q.frame (.single default)) src := by
      cases src with
      | call fn as =>
        simp only [srcChunk]
        split <;> simp [Cursor.frame, hn]
      | _ => rfl
    rw [h2, h1, hchunk]
  simp [isEmptyCall, hB, ht, hbinds, hsrc, hst, hnpos, hsc]

/-- **Soundness (never drops an active thread):** whenever `putBlockPlan` admits the call with
`(P, c)` and thread `t` owns at least one element (`elems B c P.size t ≠ []`), `isEmptyCall`
is `Bool.false` — so `dropEmpty` never drops an active thread's `T.put_block`. -/
theorem dropEmpty_preserves_nonempty_putBlock {q : Cursor} {a : Agent} {args : List Argument}
    {P : PutCut.Plan} {c B t : Nat} {f : Expr.Frame}
    (hn : f.names = q.names) (hf : f.fixed = q.fixed) (hl : f.floats = q.floats)
    (hP : q.putBlockPlan a args = .ok (P, c)) (hne : elems B c P.size t ≠ []) :
    isEmptyCall B t f args = Bool.false := by
  by_cases hbt : 0 < B ∧ t < B
  · rw [isEmptyCall_of_putBlockPlan hn hf hl hP hbt.1 hbt.2]
    cases he : elems B c P.size t with
    | nil => exact absurd he hne
    | cons _ _ => rfl
  · unfold isEmptyCall
    have : (0 < B && t < B) = Bool.false := by
      simp only [Bool.and_eq_false_iff, decide_eq_false_iff_not]
      by_cases hB : 0 < B
      · exact Or.inr fun ht => hbt ⟨hB, ht⟩
      · exact Or.inl hB
    simp [this]

/-- **Completeness (drops every empty admitted call):** whenever `putBlockPlan` admits the call
with `(P, c)`, `0 < B`, `t < B`, and `elems B c P.size t = []`, `isEmptyCall` is `Bool.true`. -/
theorem isEmptyCall_of_empty_putBlock {q : Cursor} {a : Agent} {args : List Argument}
    {P : PutCut.Plan} {c B t : Nat} {f : Expr.Frame}
    (hn : f.names = q.names) (hf : f.fixed = q.fixed) (hl : f.floats = q.floats)
    (hP : q.putBlockPlan a args = .ok (P, c)) (hB : 0 < B) (ht : t < B)
    (he : elems B c P.size t = []) :
    isEmptyCall B t f args = Bool.true := by
  rw [isEmptyCall_of_putBlockPlan hn hf hl hP hB ht, he]
  rfl

/-- Any nonzero thread `t < B` with `P.size / c ≤ t` has `isEmptyCall = Bool.true`. -/
theorem isEmptyCall_of_ge_chunks {q : Cursor} {a : Agent} {args : List Argument}
    {P : PutCut.Plan} {c B t : Nat} {f : Expr.Frame}
    (hn : f.names = q.names) (hf : f.fixed = q.fixed) (hl : f.floats = q.floats)
    (hP : q.putBlockPlan a args = .ok (P, c)) (hB : 0 < B) (ht0 : 0 < t) (ht : t < B)
    (hle : P.size / c ≤ t) :
    isEmptyCall B t f args = Bool.true :=
  isEmptyCall_of_empty_putBlock hn hf hl hP hB ht (elems_empty_of_ge_chunks ht0 hle)

end PutBlockCut

/-! ## Part 3: `Cursor.resolveCutWithPutBlock` / `resolvePutBlock` Metatheorems -/

namespace Cursor

/-- `T.put_block` is always a communication site. -/
theorem site_putBlock (signals : List Name) (args : List Argument) :
    site signals (.invoke `T.put_block args) = Bool.true := by
  simp [site]

/-- **Admission.** `resolveCutWithPutBlock` dispatches `T.put_block` directly to `resolvePutBlock`. -/
theorem resolveCutWithPutBlock_putBlock (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (args : List Argument) :
    q.resolveCutWithPutBlock (.invoke `T.put_block args) a layout =
      q.resolvePutBlock (.invoke `T.put_block args) a args :=
  rfl

/-- `putBlockSize` depends only on `q.names`, `q.fixed`, and `q.floats`. -/
theorem putBlockSize_congr {q q' : Cursor} (ov : Option Value)
    (hn : q.names = q'.names) (hf : q.fixed = q'.fixed) (hl : q.floats = q'.floats) :
    q.putBlockSize ov = q'.putBlockSize ov := by
  obtain ⟨_, _, _, _, _, _, _⟩ := q
  obtain ⟨_, _, _, _, _, _, _⟩ := q'
  simp only at hn hf hl
  subst hn hf hl
  rfl

/-- `putBlockPlan` depends only on `q.names`, `q.fixed`, and `q.floats`. -/
theorem putBlockPlan_congr {q q' : Cursor} (a : Agent) (args : List Argument)
    (hn : q.names = q'.names) (hf : q.fixed = q'.fixed) (hl : q.floats = q'.floats) :
    q.putBlockPlan a args = q'.putBlockPlan a args := by
  obtain ⟨_, _, _, _, _, _, _⟩ := q
  obtain ⟨_, _, _, _, _, _, _⟩ := q'
  simp only at hn hf hl
  subst hn hf hl
  rfl

/-- **Plan.** An admitted `T.put_block` call has positive chunk length `c`, positive size,
chunk-aligned start offsets, and disjoint source and destination ranges. -/
theorem putBlockPlan_spec {q : Cursor} {a : Agent} {args : List Argument}
    {P : PutCut.Plan} {c : Nat} (h : q.putBlockPlan a args = .ok (P, c)) :
    0 < c ∧ 0 < P.size ∧ P.src.offset % c = 0 ∧ P.dst.offset % c = 0 ∧
      PutCut.disjoint P.src P.dst P.size = Bool.true := by
  obtain ⟨-, ⟨_, _, -, -, hch⟩, -, hnpos, hs0, hd0, hdisj⟩ := PutBlockCut.putBlockPlan_ok_parts h
  exact ⟨PutVec.chunk_pos hch, hnpos, hs0, hd0, hdisj⟩

/-- Source and destination element cells of an admitted `putBlockPlan` are pairwise distinct. -/
theorem putBlockPlan_disjoint {q : Cursor} {a : Agent} {args : List Argument}
    {P : PutCut.Plan} {c : Nat} (h : q.putBlockPlan a args = .ok (P, c))
    {i j : Nat} (hi : i < P.size) (hj : j < P.size) :
    PutCut.shift P.src i ≠ PutCut.shift P.dst j :=
  PutCut.disjoint_ne (putBlockPlan_spec h).2.2.2.2 hi hj

/-- **ValidWork, `put_block`.** A successful cut is issued by a thread `t < B` in a `B`-thread
block and is one `PutBlockCut.step` on `PutBlockCut.elems B c P.size t`. -/
theorem resolvePutBlock_spec {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (h : q.resolvePutBlock s a args = .ok n) :
    ∃ cta g t B P c k, a = .thread cta g t ∧ SyncCut.threadsOf q.names = .ok B ∧ t < B ∧
      q.putDone.putBlockPlan a args = .ok (P, c) ∧ PutCut.stepOf q.names = .ok k ∧
      PutBlockCut.step a P (PutBlockCut.elems B c P.size t) k (q.names.lookup PutCut.valueName)
        (q.putNext s) q.putDone = .ok n := by
  unfold resolvePutBlock at h
  split at h
  · rename_i cta g t
    dsimp only [Bind.bind, Except.bind] at h
    obtain ⟨B, hB, h⟩ := Expr.bind_ok h
    split at h; swap; · cases h
    rename_i ht
    obtain ⟨⟨P, c⟩, hP, h⟩ := Expr.bind_ok h
    obtain ⟨k, hk, h⟩ := Expr.bind_ok h
    exact ⟨cta, g, t, B, P, c, k, rfl, hB, ht, hP, hk, h⟩
  · cases h

/-- `resolvePutBlock` refuses any non-thread agent. -/
theorem resolvePutBlock_nonThread {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    (ha : ∀ c g t, a ≠ .thread c g t) :
    q.resolvePutBlock s a args = .error "put_block needs a thread agent" := by
  cases a with
  | thread c g t => exact absurd rfl (ha c g t)
  | _ => rfl

private theorem after_empty {ctx : Worker} {p : Cursor} (hc : p.code = []) (hp : p.pending = none)
    (σ : DistState) : p.after ctx σ = .ok (p.frame σ) := by
  have hl : p.localPrefix = .ok [] := by simp [localPrefix, hc, Macro.anyNestedList]
  simp [after, effect, hl, hp, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx, bind, Except.bind]

private theorem lookup_clear_ne {names : List (Name × Expr.Scalar)} {k : Name}
    (hk : PutCut.reserved k = Bool.false) :
    (PutCut.clear names).lookup k = names.lookup k := by
  induction names with
  | nil => rfl
  | cons x xs ih =>
    obtain ⟨n, v⟩ := x
    by_cases hkn : k == n
    · have heq : k = n := beq_iff_eq.mp hkn
      subst heq
      simp [PutCut.clear, hk, List.lookup]
    · simp only [PutCut.clear, List.filter_cons]
      split
      · simp only [List.lookup, hkn]; exact ih
      · simp only [List.lookup, hkn]; exact ih

private theorem threadsOf_bind (k : Nat) (v : Option Expr.Scalar)
    (names : List (Name × Expr.Scalar)) :
    SyncCut.threadsOf (PutCut.bind k v (PutCut.clear names)) = SyncCut.threadsOf names := by
  have h1 : (SyncCut.threadsName == PutCut.stepName) = Bool.false := by decide
  have h2 : (SyncCut.threadsName == PutCut.valueName) = Bool.false := by decide
  have hres : PutCut.reserved SyncCut.threadsName = Bool.false := by decide
  unfold SyncCut.threadsOf
  cases v with
  | none =>
    simp [PutCut.bind, List.lookup, h1, lookup_clear_ne hres]
  | some w =>
    simp [PutCut.bind, List.lookup, h1, h2, lookup_clear_ne hres]

/-- **WorkRuns, `put_block`.** At a `T.put_block` cut of thread `t < B` at event `2 * j` with
element `i = (PutBlockCut.elems B c P.size t)[j]`, `cutAfterWithPutBlock` issues the plain load
of source element `i`; for every returned cell of a supported dtype, the continuation has an
empty segment and its cut is the plain store of exactly that cell to destination element `i`;
after it the cursor is at the same call with event `2 * j + 2` if `j + 1` is below the thread's
element count, and otherwise at the statements after the call with the reserved bindings dropped. -/
theorem putBlock_pair {ctx : Worker} {p : Cursor}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {f : Expr.Frame} {ss : List Statement}
    {args : List Argument} {cta : Cta} {g t B j c i : Nat} {P : PutCut.Plan}
    (hag : ctx.agent = .thread cta g t) (hterm : p.terminal = none)
    (hrest : p.rest = .invoke `T.put_block args :: ss)
    (hB : SyncCut.threadsOf f.names = .ok B) (ht : t < B)
    (hP : (start f ss p.signals).putDone.putBlockPlan ctx.agent args = .ok (P, c))
    (hk : PutCut.stepOf f.names = .ok (2 * j))
    (hi : (PutBlockCut.elems B c P.size t)[j]? = some i) :
    ∃ k1, p.cutAfterWithPutBlock ctx layout f =
        .ok (.emitGroup ⟨ctx.agent, .access .load (PutCut.shift P.src i) .plain, .noValue⟩ [] k1) ∧
      ∀ cell v, PutCut.toScalar cell = some v → ∃ p1, k1 [some cell] = .ok p1 ∧ p1.code = [] ∧
        (∀ σ, p1.after ctx σ = .ok (p1.frame σ)) ∧
        ∀ σ, ∃ k2, p1.cutAfterWithPutBlock ctx layout (p1.frame σ) =
            .ok (.emitGroup ⟨ctx.agent, .access .store (PutCut.shift P.dst i) .plain,
              .store cell⟩ [] k2) ∧
          ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.signals = p.signals ∧ p2.fixed = f.fixed ∧
            p2.floats = f.floats ∧ p2.pending = none ∧ p2.terminal = none ∧
            PutCut.clear p2.names = PutCut.clear f.names ∧
            (if j + 1 < (PutBlockCut.elems B c P.size t).length then
              p2.todo = .invoke `T.put_block args :: ss ∧ PutCut.stepOf p2.names = .ok (2 * j + 2)
            else p2.todo = ss ∧ p2.names = PutCut.clear f.names) := by
  let s : Statement := .invoke `T.put_block args
  let q := start f ss p.signals
  have h1 : p.cutAfterWithPutBlock ctx layout f = q.resolvePutBlock s ctx.agent args := by
    simp [cutAfterWithPutBlock, cutAfterWith, hterm, hrest, resolveCutWithPutBlock_putBlock, q, s]
  have hk' : PutCut.stepOf q.names = .ok (2 * j) := hk
  have hB' : SyncCut.threadsOf q.names = .ok B := hB
  have hP' : q.putDone.putBlockPlan ctx.agent args = .ok (P, c) := hP
  have hload : q.resolvePutBlock s ctx.agent args =
      .ok (.emitGroup ⟨ctx.agent, .access .load (PutCut.shift P.src i) .plain, .noValue⟩ []
        (PutCut.loadResult (q.putNext s (2 * j + 1)))) := by
    rw [hag] at hP' ⊢
    simp only [resolvePutBlock, hB', ht, ↓reduceIte, hP', hk', bind, Except.bind, pure, Except.pure,
      PutBlockCut.step_load hi]
  refine ⟨_, h1.trans hload, fun cell v hcv => ⟨q.putNext s (2 * j + 1) (some v), ?_, ?_, ?_, ?_⟩⟩
  · simp [PutCut.loadResult, hcv]
  · simp [code, putNext, q, s, site_putBlock]
  · exact after_empty (by simp [code, putNext, q, s, site_putBlock]) rfl
  · intro σ
    let p1 := q.putNext s (2 * j + 1) (some v)
    let q1 := start (p1.frame σ) ss p1.signals
    have h2 : p1.cutAfterWithPutBlock ctx layout (p1.frame σ) =
        q1.resolvePutBlock s ctx.agent args := by
      have hr1 : p1.rest = s :: ss := by simp [p1, rest, putNext, q, s, start, site_putBlock]
      simp only [cutAfterWithPutBlock, cutAfterWith, hr1]
      exact resolveCutWithPutBlock_putBlock _ _ _ _
    have hB1 : SyncCut.threadsOf q1.names = .ok B := by
      change SyncCut.threadsOf (PutCut.bind (2 * j + 1) (some v) (PutCut.clear f.names)) = .ok B
      rw [threadsOf_bind]
      exact hB
    have hP1 : q1.putDone.putBlockPlan ctx.agent args = .ok (P, c) := by
      rw [← hP]
      apply putBlockPlan_congr
      · simp [q1, p1, q, putDone, putNext, start, frame, PutCut.clear_bind, PutCut.clear_clear]
      · rfl
      · rfl
    have hk1 : PutCut.stepOf q1.names = .ok (2 * j + 1) :=
      PutCut.stepOf_bind (2 * j + 1) (some v) (PutCut.clear q.names)
    have hv1 : q1.names.lookup PutCut.valueName = some v :=
      PutCut.lookup_value_bind (2 * j + 1) v (PutCut.clear q.names)
    have hc := PutCut.ofScalar_toScalar hcv
    have hst : q1.resolvePutBlock s ctx.agent args =
        .ok (.emitGroup ⟨ctx.agent, .access .store (PutCut.shift P.dst i) .plain,
          .store cell⟩ [] fun _ => .ok (if j + 1 < (PutBlockCut.elems B c P.size t).length then
            q1.putNext s (2 * j + 2) none else q1.putDone)) := by
      rw [hag] at hP1 ⊢
      simp only [resolvePutBlock, hB1, ht, ↓reduceIte, hP1, hk1, hv1, bind, Except.bind, pure,
        Except.pure, PutBlockCut.step_store hi hc]
    refine ⟨_, h2.trans hst, fun _ => ⟨_, rfl, ?_⟩⟩
    have hn1 : PutCut.clear q1.names = PutCut.clear f.names := by
      simp [q1, p1, q, putNext, start, frame, PutCut.clear_bind, PutCut.clear_clear]
    split
    · refine ⟨rfl, rfl, rfl, rfl, rfl, ?_, rfl, PutCut.stepOf_bind (2 * j + 2) none (PutCut.clear q1.names)⟩
      simp [putNext, PutCut.clear_bind, PutCut.clear_clear, hn1]
    · refine ⟨rfl, rfl, rfl, rfl, rfl, ?_, rfl, ?_⟩
      · simp [putDone, PutCut.clear_clear, hn1]
      · simp [putDone, hn1]

private theorem step_conts {α : Type} {a : Agent} {P : PutCut.Plan} {es : List Nat} {k : Nat}
    {value : Option Expr.Scalar} {again : Nat → Option Expr.Scalar → α} {done : α}
    {n : Next (Except String α)} (h : PutBlockCut.step a P es k value again done = .ok n) :
    Conts (fun x => (∃ k' v, x = again k' v) ∨ x = done) n := by
  obtain ⟨i, -, ⟨-, rfl⟩ | ⟨-, -, -, -, -, rfl⟩⟩ := PutBlockCut.step_spec h
  · intro vs x hx
    match vs, hx with
    | [some c], hx =>
      simp only [PutCut.loadResult] at hx
      split at hx
      · cases hx; exact .inl ⟨_, _, rfl⟩
      · cases hx
  · intro vs x hx
    simp only [Except.ok.injEq] at hx
    subst hx
    split
    · exact .inl ⟨_, _, rfl⟩
    · exact .inr rfl

/-- **KeepsSignals, `put_block`.** -/
theorem resolvePutBlock_keeps {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (h : q.resolvePutBlock s a args = .ok n) :
    Conts (fun q' => KeepsSignals q q' ∧ PutCut.clear q'.names = PutCut.clear q.names) n := by
  obtain ⟨_, _, _, _, _, _, _, -, -, -, -, -, hs⟩ := resolvePutBlock_spec h
  have hc := step_conts hs
  cases n with
  | finish => trivial
  | emitGroup _ _ k =>
    intro vs x hx
    rcases hc vs x hx with ⟨k', v, rfl⟩ | rfl
    · exact ⟨⟨rfl, rfl, rfl⟩, by simp [putNext, PutCut.clear_bind, PutCut.clear_clear]⟩
    · exact ⟨⟨rfl, rfl, rfl⟩, by simp [putDone, PutCut.clear_clear]⟩

/-- **ReadFree, `put_block`.** Every continuation runs the same call again or the rest. -/
theorem resolvePutBlock_readFree {ctx : Context} {q : Cursor} {s : Statement} {a : Agent}
    {args : List Argument} {n : Next (Except String Cursor)}
    (hrf : ReadFreeCode ctx q.signals (s :: q.todo)) (h : q.resolvePutBlock s a args = .ok n) :
    Conts (ReadFree ctx) n := by
  obtain ⟨_, _, _, _, _, _, _, -, -, -, -, -, hs⟩ := resolvePutBlock_spec h
  have hc := step_conts hs
  cases n with
  | finish => trivial
  | emitGroup _ _ k =>
    intro vs x hx
    rcases hc vs x hx with ⟨k', v, rfl⟩ | rfl
    · exact hrf
    · exact hrf.tail

private theorem toScalar_ne_region {c : MemCell} {v : Expr.Scalar}
    (h : PutCut.toScalar c = some v) (r : Expr.Region) : v ≠ .region r := by
  obtain ⟨d, x⟩ := c
  cases d <;> simp only [PutCut.toScalar, Option.some.injEq, reduceCtorEq] at h <;>
    subst h <;> intro hr <;> cases hr

private theorem clear_scoped {a : Agent} {names : List (Name × Expr.Scalar)}
    (hs : Expr.Scoped a names) : Expr.Scoped a (PutCut.clear names) :=
  fun n r hm => hs n r (List.mem_filter.mp hm).1

private theorem bind_scoped {a : Agent} {names : List (Name × Expr.Scalar)} {k : Nat}
    {v : Option Expr.Scalar} (hv : ∀ r, v ≠ some (.region r))
    (hs : Expr.Scoped a names) : Expr.Scoped a (PutCut.bind k v names) := by
  intro n r hm
  cases v with
  | none =>
    simp only [PutCut.bind, List.mem_cons, Prod.mk.injEq, reduceCtorEq, and_false, false_or] at hm
    exact hs n r hm
  | some w =>
    simp only [PutCut.bind, List.mem_cons, Prod.mk.injEq, reduceCtorEq, and_false, false_or] at hm
    rcases hm with ⟨-, hwr⟩ | hm
    · exact False.elim (hv r (congrArg some hwr.symm))
    · exact hs n r hm

/-- **Scoped, `put_block`.** Every continuation cursor returned by `resolvePutBlock` preserves
`Expr.Scoped a`, because `putNext` only prepends non-region reserved bindings and `putDone` only
filters them out. -/
theorem resolvePutBlock_scoped {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (hs : Expr.Scoped a q.names)
    (h : q.resolvePutBlock s a args = .ok n) :
    Conts (fun q' => Expr.Scoped a q'.names) n := by
  obtain ⟨_, _, _, _, _, _, _, -, -, -, -, -, hstep⟩ := resolvePutBlock_spec h
  obtain ⟨i, -, ⟨-, rfl⟩ | ⟨-, -, -, -, -, rfl⟩⟩ := PutBlockCut.step_spec hstep
  · intro vs q' hq
    match vs, hq with
    | [some c], hq =>
      simp only [PutCut.loadResult] at hq
      cases hsc : PutCut.toScalar c with
      | none => simp [hsc] at hq
      | some v =>
        simp only [hsc, Except.ok.injEq] at hq
        subst hq
        exact bind_scoped (fun r hr => toScalar_ne_region hsc r (Option.some.inj hr))
          (clear_scoped hs)
  · intro vs q' hq
    simp only [Except.ok.injEq] at hq
    subst hq
    split
    · exact bind_scoped (v := none) (fun _ hr => nomatch hr) (clear_scoped hs)
    · exact clear_scoped hs

end Cursor

#axiomsClean VeriTile.TileLang.Scale.PutBlockCut.elems_disjoint
#axiomsClean VeriTile.TileLang.Scale.PutBlockCut.elems_complete
#axiomsClean VeriTile.TileLang.Scale.PutBlockCut.elems_lt
#axiomsClean VeriTile.TileLang.Scale.PutBlockCut.elems_empty_of_ge_chunks
#axiomsClean VeriTile.TileLang.Scale.PutBlockCut.elems_nonempty_zero
#axiomsClean VeriTile.TileLang.Scale.PutBlockCut.elems_nodup
#axiomsClean VeriTile.TileLang.Scale.PutBlockCut.elems_pairwise_lt
#axiomsClean VeriTile.TileLang.Scale.PutBlockCut.step_nil
#axiomsClean VeriTile.TileLang.Scale.PutBlockCut.step_load
#axiomsClean VeriTile.TileLang.Scale.PutBlockCut.step_store
#axiomsClean VeriTile.TileLang.Scale.PutBlockCut.step_spec
#axiomsClean VeriTile.TileLang.Scale.PutBlockCut.staticSize_eq_putBlockSize
#axiomsClean VeriTile.TileLang.Scale.PutBlockCut.range_srcChunk
#axiomsClean VeriTile.TileLang.Scale.PutBlockCut.dropEmpty_other
#axiomsClean VeriTile.TileLang.Scale.PutBlockCut.dropEmpty_drops_empty
#axiomsClean VeriTile.TileLang.Scale.PutBlockCut.dropEmpty_keeps_nonempty
#axiomsClean VeriTile.TileLang.Scale.PutBlockCut.dropEmpty_append
#axiomsClean VeriTile.TileLang.Scale.PutBlockCut.dropEmptyStmt_id_of_nonempty
#axiomsClean VeriTile.TileLang.Scale.PutBlockCut.dropEmpty_id_of_nonempty
#axiomsClean VeriTile.TileLang.Scale.PutBlockCut.noEmpty_dropEmptyStmt
#axiomsClean VeriTile.TileLang.Scale.PutBlockCut.noEmpty_dropEmpty
#axiomsClean VeriTile.TileLang.Scale.PutBlockCut.dropEmpty_idem
#axiomsClean VeriTile.TileLang.Scale.PutBlockCut.dropEmpty_preserves_nonempty_putBlock
#axiomsClean VeriTile.TileLang.Scale.PutBlockCut.isEmptyCall_of_empty_putBlock
#axiomsClean VeriTile.TileLang.Scale.PutBlockCut.isEmptyCall_of_ge_chunks
#axiomsClean VeriTile.TileLang.Scale.Cursor.site_putBlock
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithPutBlock_putBlock
#axiomsClean VeriTile.TileLang.Scale.Cursor.putBlockSize_congr
#axiomsClean VeriTile.TileLang.Scale.Cursor.putBlockPlan_congr
#axiomsClean VeriTile.TileLang.Scale.Cursor.putBlockPlan_spec
#axiomsClean VeriTile.TileLang.Scale.Cursor.putBlockPlan_disjoint
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolvePutBlock_spec
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolvePutBlock_nonThread
#axiomsClean VeriTile.TileLang.Scale.Cursor.putBlock_pair
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolvePutBlock_keeps
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolvePutBlock_readFree
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolvePutBlock_scoped

end VeriTile.TileLang.Scale
