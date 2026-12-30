import VeriTile.TileLang.Scale.GetBlockCut
import VeriTile.TileLang.Scale.PutBlockCutMeta
import VeriTile.Dist.Event.Access
import VeriTile.Meta.StatementAudit

/-! UNSIGNED (#2596). Partition lemmas, pre-cursor empty-thread `T.get_block` elimination
(`GetBlockCut.dropEmpty`), transfer-direction and no-`SyncEdge` lemmas, and cursor / nested /
unroll metatheorems for `Cursor.resolveCutWithGetBlock`, `Cursor.resolveGetBlock`,
`Cursor.programWithGetBlock`, `Nested.programWithGetBlock`, `Nested.threadLaunchWithGetBlock`,
`Unroll.programWithGetBlock`, and `Unroll.threadLaunchWithGetBlock`, leaving `Cursor.lean`,
`CursorNested.lean`, `CursorLoop.lean`, `ResolverProgram.lean`, `PutBlockCut.lean`,
`PutBlockCutMeta.lean`, and every frozen definition untouched.

- **Partition, Ownership & No-SyncEdge** (`GetBlockCut.elems_*`, `step_nil`, `step_load`,
  `step_store`, `step_spec`, `step_no_syncEdge`): every element `i < n` belongs to a unique
  thread `t < B`, and every emitted `T.get_block` event is a plain load or plain store that
  never creates a `SyncEdge`.
- **Pre-cursor empty-thread rewrite** (`GetBlockCut.isEmptyCall`, `GetBlockCut.dropEmptyStmt`,
  `GetBlockCut.dropEmpty`): drops `.invoke `T.get_block args` iff the call is well-formed in
  the pre-cursor frame with static positive `size` and source chunk length `c` such that
  `elems B c n t = []`, recursing into structured control flow.
- **Cursor metatheorems** (`Cursor.resolveCutWithGetBlock_getBlock`, `getBlockSize_congr`,
  `getBlockPlan_congr`, `getBlockPlan_spec`, `getBlockPlan_disjoint`, `getBlockPlan_direction`,
  `resolveGetBlock_spec`, `resolveGetBlock_nonThread`, `resolveGetBlock_no_syncEdge`,
  `getBlock_pair`, `resolveGetBlock_keeps`, `resolveGetBlock_readFree`,
  `resolveGetBlock_scoped`, `effectWithGetBlock_sound_lib`,
  `checkedEffectWithGetBlock_sound_lib`, `programWithGetBlock_sound_lib`,
  `programWithGetBlock_run`, `programWithGetBlock_frame`).
- **Nested & Unroll metatheorems** (`Nested.walkWithGetBlock_sound_lib`,
  `Nested.programWithGetBlock_sound_lib`, `Nested.programWithGetBlock_run_lib`,
  `Nested.nextWithGetBlock_determine_lib`, `Nested.threadLaunchWithGetBlock_sound_lib`,
  `Nested.threadLaunchWithGetBlock_footprints_lib`, `Unroll.cutInWithGetBlock_memory`,
  `Unroll.walkWithGetBlock_sound_lib`, `Unroll.programWithGetBlock_sound_lib`,
  `Unroll.programWithGetBlock_run`, `Unroll.nextWithGetBlock_determine_lib`,
  `Unroll.threadLaunchWithGetBlock_footprints`, `Unroll.threadLaunchLibWithGetBlock_footprints`,
  `Nested.threadLaunchAtWithGetBlock_program`, `Nested.threadLaunchAtWithGetBlock_footprints`). -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec
open VeriTile.Triton (MemCell)

/-! ## Part 1: Partition, Ownership, Step, and No-SyncEdge Lemmas -/

namespace GetBlockCut

/-- Distinct threads own disjoint sets of elements. -/
theorem elems_disjoint {B c n t₁ t₂ i : Nat} (hne : t₁ ≠ t₂)
    (h₁ : i ∈ elems B c n t₁) : i ∉ elems B c n t₂ :=
  PutBlockCut.elems_disjoint hne h₁

/-- Every element `i < n` belongs to a unique thread `t < B` in a non-empty block. -/
theorem elems_complete {B c n i : Nat} (hB : 0 < B) (hi : i < n) :
    ∃! t, t < B ∧ i ∈ elems B c n t :=
  PutBlockCut.elems_complete hB hi

/-- Every element in `elems B c n t` is below `n`. -/
theorem elems_lt {B c n t i : Nat} (hi : i ∈ elems B c n t) : i < n :=
  PutBlockCut.elems_lt hi

/-- Any nonzero thread `t` at or above the whole-chunk count `n / c` owns no element. -/
theorem elems_empty_of_ge_chunks {B c n t : Nat} (ht : 0 < t) (hle : n / c ≤ t) :
    elems B c n t = [] :=
  PutBlockCut.elems_empty_of_ge_chunks ht hle

/-- Thread 0 always owns element `0` whenever `0 < n`. -/
theorem elems_nonempty_zero {B c n : Nat} (hn : 0 < n) : elems B c n 0 ≠ [] :=
  PutBlockCut.elems_nonempty_zero hn

/-- Each thread's element list has no duplicates. -/
theorem elems_nodup (B c n t : Nat) : (elems B c n t).Nodup :=
  PutBlockCut.elems_nodup B c n t

/-- Each thread's elements are strictly increasing. -/
theorem elems_pairwise_lt (B c n t : Nat) : (elems B c n t).Pairwise (· < ·) :=
  PutBlockCut.elems_pairwise_lt B c n t

/-- An empty element list is always refused by `GetBlockCut.step`. -/
theorem step_nil {α : Type} (a : Agent) (P : PutCut.Plan) (k : Nat) (value : Option Expr.Scalar)
    (again : Nat → Option Expr.Scalar → α) (done : α) :
    step a P [] k value again done = .error "get_block thread has no element" := rfl

/-- Even event `2 * j`: plain load of (possibly remote) source element `es[j]`. -/
theorem step_load {α : Type} {a : Agent} {P : PutCut.Plan} {es : List Nat} {j i : Nat}
    {value : Option Expr.Scalar} {again : Nat → Option Expr.Scalar → α} {done : α}
    (hi : es[j]? = some i) :
    step a P es (2 * j) value again done =
      .ok (.emitGroup ⟨a, .access .load (PutCut.shift P.src i) .plain, .noValue⟩ []
        (PutCut.loadResult (again (2 * j + 1)))) := by
  have h2 : 2 * j / 2 = j := by omega
  simp [step, h2, hi, row_args]; rfl

/-- Odd event `2 * j + 1`: plain store of the loaded cell to local destination element `es[j]`. -/
theorem step_store {α : Type} {a : Agent} {P : PutCut.Plan} {es : List Nat} {j i : Nat}
    {v : Expr.Scalar} {x : MemCell} {again : Nat → Option Expr.Scalar → α} {done : α}
    (hi : es[j]? = some i) (hx : PutCut.ofScalar v = some x) :
    step a P es (2 * j + 1) (some v) again done =
      .ok (.emitGroup ⟨a, .access .store (PutCut.shift P.dst i) .plain, .store x⟩ []
        fun _ => .ok (if j + 1 < es.length then again (2 * j + 2) none else done)) := by
  have h2 : (2 * j + 1) / 2 = j := by omega
  have h3 : (2 * j + 1) % 2 = 1 := by omega
  simp [step, h2, hi, row_args, hx, h3]; rfl

/-- One event of `GetBlockCut.step`. -/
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

private theorem plain_load_no_syncEdge (reach : ShmemReach) (p q : Addr) (a : Agent)
    (x : Agent × Event) :
    ¬ SyncEdge reach p (a, .access .load q .plain) x ∧
    ¬ SyncEdge reach p x (a, .access .load q .plain) := by
  constructor
  · intro ⟨_, _, _, hr, _, _⟩
    simp [Event.releaseOf?, AccessKind.writes] at hr
  · exact not_syncEdge_of_plain (c := .word q) (.inr (by simp [Event.acquireOf?, AccessKind.reads]))

private theorem plain_store_no_syncEdge (reach : ShmemReach) (p q : Addr) (a : Agent)
    (x : Agent × Event) :
    ¬ SyncEdge reach p (a, .access .store q .plain) x ∧
    ¬ SyncEdge reach p x (a, .access .store q .plain) := by
  constructor
  · exact not_syncEdge_of_plain (c := .word q) (.inl (by simp [Event.releaseOf?, AccessKind.writes]))
  · intro ⟨_, _, _, _, ha, _⟩
    simp [Event.acquireOf?, AccessKind.reads] at ha

/-- **W1 No-SyncEdge.** Every event emitted by `GetBlockCut.step` is a plain load or plain store
and can never be the source or target of any `SyncEdge`. -/
theorem step_no_syncEdge {α : Type} {a a' : Agent} {P : PutCut.Plan} {es : List Nat} {k : Nat}
    {value : Option Expr.Scalar} {again : Nat → Option Expr.Scalar → α} {done : α}
    {e : Event} {d : AccessValue} {ms : List Emission}
    {cont : List (Option MemCell) → Except String α}
    (h : step a P es k value again done = .ok (.emitGroup ⟨a', e, d⟩ ms cont)) :
    ms = [] ∧ a' = a ∧
      ∀ reach p x, ¬ SyncEdge reach p (a', e) x ∧
        ¬ SyncEdge reach p x (a', e) := by
  obtain ⟨i, -, ⟨-, heq⟩ | ⟨-, _, _, -, -, heq⟩⟩ := step_spec h
  · cases heq
    exact ⟨rfl, rfl, fun reach p x => plain_load_no_syncEdge reach p _ a x⟩
  · cases heq
    exact ⟨rfl, rfl, fun reach p x => plain_store_no_syncEdge reach p _ a x⟩

/-! ## Part 2: Pre-cursor Empty-Thread `T.get_block` Rewrite (`dropEmpty`) -/

open private scaleArg? from VeriTile.TileLang.DSL.Accepted

/-- Computable static `T.get_block` size evaluator over `f.names`, `f.fixed`, `f.floats`,
agreeing with `Cursor.getBlockSize` on every frame with the same lexical environment. -/
def staticSize (f : Expr.Frame) : Option Value → Except String Nat
  | some (.integer n) => .ok n
  | some (.ident h) =>
    if h ∈ f.fixed then
      match f.names.lookup h with
      | some (.integer n) => if 0 ≤ n then .ok n.toNat else .error "negative get_block size"
      | _ => .error "unbound get_block size"
    else .error "unbound get_block size"
  | some v =>
    if Cursor.isStaticSizeExpr f.fixed v then
      match Expr.eval f v with
      | .ok (.integer n) => if 0 ≤ n then .ok n.toNat else .error "negative get_block size"
      | .ok _ => .error "expected an integer get_block size"
      | .error e => .error e
    else .error "expected a literal or launch-bound get_block size"
  | none => .error "expected a literal or launch-bound get_block size"

/-- Computable chunk-length extractor from a `T.address_of(buf[...])` source operand. -/
abbrev srcChunk (f : Expr.Frame) (v : Value) : Option Nat := PutBlockCut.srcChunk f v

/-- Computable predicate: returns `Bool.true` iff `args` is a syntactically well-bound
`T.get_block` call whose static size `n > 0` and source buffer chunk length `c` yield
`elems B c n t = []` for thread `t < B` in a `B`-thread block (`0 < B`). Malformed or
non-static calls return `Bool.false` so `resolveGetBlock` can report them. -/
def isEmptyCall (B t : Nat) (f : Expr.Frame) (args : List Argument) : Bool :=
  if !(0 < B && t < B) then Bool.false
  else if !TileSignature.binds ⟨[`src, `dst, `size, `src_pe], 3, 4⟩ args then Bool.false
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
/-- Drop a `T.get_block` call when thread `t` of a `B`-thread block owns no element of it;
recurse into structured control flow. -/
def dropEmptyStmt (B t : Nat) (f : Expr.Frame) : Statement → List Statement
  | .invoke fn args =>
    if fn == `T.get_block && isEmptyCall B t f args then [] else [.invoke fn args]
  | .branch c yes no => [.branch c (dropEmpty B t f yes) (dropEmpty B t f no)]
  | .loop bs it args body => [.loop bs it args (dropEmpty B t f body)]
  | .whileLoop c body => [.whileLoop c (dropEmpty B t f body)]
  | .role n body => [.role n (dropEmpty B t f body)]
  | .kernel grid bs body => [.kernel grid bs (dropEmpty B t f body)]
  | s => [s]

/-- Pre-cursor rewrite dropping every empty-thread `T.get_block` statement in `ss`. -/
def dropEmpty (B t : Nat) (f : Expr.Frame) : List Statement → List Statement
  | [] => []
  | s :: ss => dropEmptyStmt B t f s ++ dropEmpty B t f ss
end

mutual
/-- Proposition stating that `s` contains no `T.get_block` call for which `isEmptyCall` holds. -/
def noEmptyStmt (B t : Nat) (f : Expr.Frame) : Statement → Prop
  | .invoke fn args => fn = `T.get_block → isEmptyCall B t f args = Bool.false
  | .branch _ yes no => noEmpty B t f yes ∧ noEmpty B t f no
  | .loop _ _ _ body => noEmpty B t f body
  | .whileLoop _ body => noEmpty B t f body
  | .role _ body => noEmpty B t f body
  | .kernel _ _ body => noEmpty B t f body
  | _ => True

/-- Proposition stating that `ss` contains no `T.get_block` call for which `isEmptyCall` holds. -/
def noEmpty (B t : Nat) (f : Expr.Frame) : List Statement → Prop
  | [] => True
  | s :: ss => noEmptyStmt B t f s ∧ noEmpty B t f ss
end

private theorem isStaticSizeExpr_evalReads' (f : Expr.Frame) :
    ∀ v, Cursor.isStaticSizeExpr f.fixed v = Bool.true → Expr.evalReads f v = ∅
  | .integer _, _ => rfl
  | .ident _, _ => rfl
  | .neg x, h => isStaticSizeExpr_evalReads' f x h
  | .binary op x y, h => by
    cases op with
    | add | sub | mul | floorDiv | mod =>
      simp only [Cursor.isStaticSizeExpr, Bool.and_eq_true] at h
      simp [Expr.evalReads, isStaticSizeExpr_evalReads' f x h.1, isStaticSizeExpr_evalReads' f y h.2]
    | _ => simp [Cursor.isStaticSizeExpr] at h
  | .decimal _, h | .string _, h | .boolean _, h | .tuple _, h | .list _, h
  | .index _ _, h | .not _, h | .conditional _ _ _, h | .call _ _, h
  | .layout _ _ _, h | .layoutMap _ _, h => by
    simp [Cursor.isStaticSizeExpr] at h

private theorem eval_frame_eq' {f : Expr.Frame} {q : Cursor} {v : Value}
    (hn : f.names = q.names) (hf : f.fixed = q.fixed) (hl : f.floats = q.floats)
    (hs : Cursor.isStaticSizeExpr q.fixed v = Bool.true) :
    Expr.eval (q.frame (.single default)) v = Expr.eval f v := by
  have hreads : Expr.evalReads f v = ∅ := isStaticSizeExpr_evalReads' f v (by rwa [hf])
  have heq : q.frame (.single default) = { f with memory := .single default } := by
    cases f; cases q; simp only at hn hf hl; subst hn hf hl; rfl
  rw [heq]
  exact (Expr.eval_congr f (.single default) v (by rw [hreads]; intro _ hp; cases hp)).1

/-- `staticSize f` agrees with `q.getBlockSize` whenever `f` and `q` share lexical state. -/
theorem staticSize_eq_getBlockSize {f : Expr.Frame} {q : Cursor} (ov : Option Value)
    (hn : f.names = q.names) (hf : f.fixed = q.fixed) (hl : f.floats = q.floats) :
    staticSize f ov = q.getBlockSize ov := by
  cases ov with
  | none => rfl
  | some v =>
    cases v with
    | integer n => rfl
    | ident h => simp only [staticSize, Cursor.getBlockSize, hn, hf]; rfl
    | _ =>
      simp only [staticSize, Cursor.getBlockSize, hf]
      split
      · rw [eval_frame_eq' hn hf hl ‹_›]; rfl
      · rfl

/-- Any non-`T.get_block` leaf statement is left unchanged by `dropEmptyStmt`. -/
theorem dropEmpty_other (B t : Nat) (f : Expr.Frame) (s : Statement)
    (hgb : ∀ args, s ≠ .invoke `T.get_block args)
    (hbr : ∀ c y n, s ≠ .branch c y n)
    (hlp : ∀ bs it a b, s ≠ .loop bs it a b)
    (hwh : ∀ c b, s ≠ .whileLoop c b)
    (hro : ∀ n b, s ≠ .role n b)
    (hke : ∀ g bs b, s ≠ .kernel g bs b) :
    dropEmptyStmt B t f s = [s] := by
  cases s with
  | invoke fn args =>
    by_cases hfn : fn = `T.get_block
    · exact absurd (by subst hfn; rfl) (hgb args)
    · simp [dropEmptyStmt, hfn]
  | branch c y n => exact absurd rfl (hbr c y n)
  | loop bs it a b => exact absurd rfl (hlp bs it a b)
  | whileLoop c b => exact absurd rfl (hwh c b)
  | role n b => exact absurd rfl (hro n b)
  | kernel g bs b => exact absurd rfl (hke g bs b)
  | _ => rfl

/-- An empty-thread `T.get_block` at the head of a statement list is dropped. -/
theorem dropEmpty_drops_empty (B t : Nat) (f : Expr.Frame) (args : List Argument)
    (rest : List Statement) (h : isEmptyCall B t f args = Bool.true) :
    dropEmpty B t f (.invoke `T.get_block args :: rest) = dropEmpty B t f rest := by
  simp [dropEmpty, dropEmptyStmt, h]

/-- A non-empty `T.get_block` at the head of a statement list is preserved. -/
theorem dropEmpty_keeps_nonempty (B t : Nat) (f : Expr.Frame) (args : List Argument)
    (rest : List Statement) (h : isEmptyCall B t f args = Bool.false) :
    dropEmpty B t f (.invoke `T.get_block args :: rest) =
      .invoke `T.get_block args :: dropEmpty B t f rest := by
  simp [dropEmpty, dropEmptyStmt, h]

/-- `dropEmpty` distributes over list append. -/
theorem dropEmpty_append (B t : Nat) (f : Expr.Frame) :
    ∀ xs ys : List Statement,
      dropEmpty B t f (xs ++ ys) = dropEmpty B t f xs ++ dropEmpty B t f ys
  | [], _ => rfl
  | s :: xs, ys => by
    simp [dropEmpty, dropEmpty_append B t f xs ys, List.append_assoc]

mutual
/-- A statement with no empty `T.get_block` call is unchanged by `dropEmptyStmt`. -/
theorem dropEmptyStmt_id_of_nonempty (B t : Nat) (f : Expr.Frame) :
    ∀ s : Statement, noEmptyStmt B t f s → dropEmptyStmt B t f s = [s]
  | .invoke fn args, h => by
    by_cases hfn : fn = `T.get_block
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

/-- If no `T.get_block` call in `ss` is empty for `(B, t, f)`, `dropEmpty` is the identity. -/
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
    by_cases hfn : fn = `T.get_block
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

/-- The output of `dropEmpty` contains no empty-thread `T.get_block` calls. -/
theorem noEmpty_dropEmpty (B t : Nat) (f : Expr.Frame) :
    ∀ ss : List Statement, noEmpty B t f (dropEmpty B t f ss)
  | [] => trivial
  | s :: ss => noEmpty_append B t f _ _ (noEmpty_dropEmptyStmt B t f s) (noEmpty_dropEmpty B t f ss)
end

/-- `dropEmpty` is idempotent. -/
theorem dropEmpty_idem (B t : Nat) (f : Expr.Frame) (ss : List Statement) :
    dropEmpty B t f (dropEmpty B t f ss) = dropEmpty B t f ss :=
  dropEmpty_id_of_nonempty B t f _ (noEmpty_dropEmpty B t f ss)

/-- Decompose an admitted `Cursor.getBlockPlan` into its validated fields. -/
private theorem getBlockPlan_ok_parts {q : Cursor} {a : Agent} {args : List Argument}
    {P : PutCut.Plan} {c : Nat} (h : q.getBlockPlan a args = .ok (P, c)) :
    TileSignature.binds ⟨[`src, `dst, `size, `src_pe], 3, 4⟩ args = Bool.true ∧
    (∃ src s, scaleArg? args `src 0 = some src ∧
      PutCut.range (q.frame (.single default)) src P.size = .ok s ∧
      PutVec.chunk s.dtype s.int64 = some c ∧
      ∃ pe, q.peArg (scaleArg? args `src_pe 3) = .ok pe ∧
        MemCut.peer a q.names s.base pe = .ok P.src) ∧
    (∃ dst d, scaleArg? args `dst 1 = some dst ∧
      PutCut.range (q.frame (.single default)) dst P.size = .ok d ∧
      MemCut.peer a q.names d.base none = .ok P.dst) ∧
    q.getBlockSize (scaleArg? args `size 2) = .ok P.size ∧
    0 < P.size ∧ P.src.offset % c = 0 ∧ P.dst.offset % c = 0 ∧
    PutCut.disjoint P.src P.dst P.size = Bool.true := by
  unfold Cursor.getBlockPlan at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  repeat' (split at h)
  all_goals first | (cases h; done) | skip
  all_goals
    cases h
    have hal : (decide (_ % _ = 0) && decide (_ % _ = 0)) = Bool.true := ‹_›
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hal
    exact ⟨‹_›, ⟨_, _, ‹_›, ‹_›, ‹_›, _, ‹_›, ‹_›⟩, ⟨_, _, ‹_›, ‹_›, ‹_›⟩, ‹_›, ‹_›, hal.1, hal.2, ‹_›⟩

private theorem isEmptyCall_of_getBlockPlan {q : Cursor} {a : Agent} {args : List Argument}
    {P : PutCut.Plan} {c B t : Nat} {f : Expr.Frame}
    (hn : f.names = q.names) (hf : f.fixed = q.fixed) (hl : f.floats = q.floats)
    (hP : q.getBlockPlan a args = .ok (P, c)) (hB : 0 < B) (ht : t < B) :
    isEmptyCall B t f args = (elems B c P.size t).isEmpty := by
  obtain ⟨hbinds, ⟨src, s, hsrc, hsrange, hchunk, -⟩, -, hsz, hnpos, -, -, -⟩ :=
    getBlockPlan_ok_parts hP
  have hst : staticSize f (scaleArg? args `size 2) = .ok P.size :=
    (staticSize_eq_getBlockSize _ hn hf hl).trans hsz
  have hsc : srcChunk f src = some c := by
    have h1 := PutBlockCut.range_srcChunk hsrange
    have h2 : srcChunk f src = PutBlockCut.srcChunk (q.frame (.single default)) src := by
      cases src with
      | call fn as =>
        simp only [srcChunk, PutBlockCut.srcChunk]
        split <;> simp [Cursor.frame, hn]
      | _ => rfl
    exact h2.trans (h1.trans hchunk)
  simp [isEmptyCall, hB, ht, hbinds, hsrc, hst, hnpos, hsc]

/-- **Soundness (never drops an active thread):** whenever `getBlockPlan` admits the call with
`(P, c)` and thread `t` owns at least one element, `isEmptyCall` is `Bool.false`. -/
theorem dropEmpty_preserves_nonempty_getBlock {q : Cursor} {a : Agent} {args : List Argument}
    {P : PutCut.Plan} {c B t : Nat} {f : Expr.Frame}
    (hn : f.names = q.names) (hf : f.fixed = q.fixed) (hl : f.floats = q.floats)
    (hP : q.getBlockPlan a args = .ok (P, c)) (hne : elems B c P.size t ≠ []) :
    isEmptyCall B t f args = Bool.false := by
  by_cases hbt : 0 < B ∧ t < B
  · rw [isEmptyCall_of_getBlockPlan hn hf hl hP hbt.1 hbt.2]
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

/-- **Completeness (drops every empty admitted call):** whenever `getBlockPlan` admits the call
with `(P, c)`, `0 < B`, `t < B`, and `elems B c P.size t = []`, `isEmptyCall` is `Bool.true`. -/
theorem isEmptyCall_of_empty_getBlock {q : Cursor} {a : Agent} {args : List Argument}
    {P : PutCut.Plan} {c B t : Nat} {f : Expr.Frame}
    (hn : f.names = q.names) (hf : f.fixed = q.fixed) (hl : f.floats = q.floats)
    (hP : q.getBlockPlan a args = .ok (P, c)) (hB : 0 < B) (ht : t < B)
    (he : elems B c P.size t = []) :
    isEmptyCall B t f args = Bool.true := by
  rw [isEmptyCall_of_getBlockPlan hn hf hl hP hB ht, he]
  rfl

/-- Any nonzero thread `t < B` with `P.size / c ≤ t` has `isEmptyCall = Bool.true`. -/
theorem isEmptyCall_of_ge_chunks {q : Cursor} {a : Agent} {args : List Argument}
    {P : PutCut.Plan} {c B t : Nat} {f : Expr.Frame}
    (hn : f.names = q.names) (hf : f.fixed = q.fixed) (hl : f.floats = q.floats)
    (hP : q.getBlockPlan a args = .ok (P, c)) (hB : 0 < B) (ht0 : 0 < t) (ht : t < B)
    (hle : P.size / c ≤ t) :
    isEmptyCall B t f args = Bool.true :=
  isEmptyCall_of_empty_getBlock hn hf hl hP hB ht (elems_empty_of_ge_chunks ht0 hle)

end GetBlockCut

/-! ## Part 3: `Cursor` Metatheorems for `T.get_block` -/

namespace Cursor
open private scaleArg? from VeriTile.TileLang.DSL.Accepted

/-- **Admission.** `resolveCutWithGetBlock` dispatches `T.get_block` directly to `resolveGetBlock`. -/
theorem resolveCutWithGetBlock_getBlock (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (args : List Argument) :
    q.resolveCutWithGetBlock (.invoke `T.get_block args) a layout =
      q.resolveGetBlock (.invoke `T.get_block args) a args :=
  rfl

/-- `resolveCutWithBlockTransfer` dispatches `T.get_block` directly to `resolveGetBlock`. -/
theorem resolveCutWithBlockTransfer_getBlock (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (args : List Argument) :
    q.resolveCutWithBlockTransfer (.invoke `T.get_block args) a layout =
      q.resolveGetBlock (.invoke `T.get_block args) a args :=
  rfl

/-- `resolveCutWithBlockTransfer` dispatches `T.put_block` directly to `resolvePutBlock`. -/
theorem resolveCutWithBlockTransfer_putBlock (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (args : List Argument) :
    q.resolveCutWithBlockTransfer (.invoke `T.put_block args) a layout =
      q.resolvePutBlock (.invoke `T.put_block args) a args :=
  rfl

/-- `getBlockSize` depends only on `q.names`, `q.fixed`, and `q.floats`. -/
theorem getBlockSize_congr {q q' : Cursor} (ov : Option Value)
    (hn : q.names = q'.names) (hf : q.fixed = q'.fixed) (hl : q.floats = q'.floats) :
    q.getBlockSize ov = q'.getBlockSize ov := by
  obtain ⟨_, _, _, _, _, _, _⟩ := q
  obtain ⟨_, _, _, _, _, _, _⟩ := q'
  simp only at hn hf hl
  subst hn hf hl
  rfl

/-- `getBlockPlan` depends only on `q.names`, `q.fixed`, and `q.floats`. -/
theorem getBlockPlan_congr {q q' : Cursor} (a : Agent) (args : List Argument)
    (hn : q.names = q'.names) (hf : q.fixed = q'.fixed) (hl : q.floats = q'.floats) :
    q.getBlockPlan a args = q'.getBlockPlan a args := by
  obtain ⟨_, _, _, _, _, _, _⟩ := q
  obtain ⟨_, _, _, _, _, _, _⟩ := q'
  simp only at hn hf hl
  subst hn hf hl
  rfl

/-- **Plan.** An admitted `T.get_block` call has positive chunk length `c`, positive size,
chunk-aligned start offsets, and disjoint source and destination ranges. -/
theorem getBlockPlan_spec {q : Cursor} {a : Agent} {args : List Argument}
    {P : PutCut.Plan} {c : Nat} (h : q.getBlockPlan a args = .ok (P, c)) :
    0 < c ∧ 0 < P.size ∧ P.src.offset % c = 0 ∧ P.dst.offset % c = 0 ∧
      PutCut.disjoint P.src P.dst P.size = Bool.true := by
  obtain ⟨-, ⟨_, _, -, -, hch, -⟩, -, -, hnpos, hs0, hd0, hdisj⟩ :=
    GetBlockCut.getBlockPlan_ok_parts h
  exact ⟨PutVec.chunk_pos hch, hnpos, hs0, hd0, hdisj⟩

/-- Source and destination element cells of an admitted `getBlockPlan` are pairwise distinct. -/
theorem getBlockPlan_disjoint {q : Cursor} {a : Agent} {args : List Argument}
    {P : PutCut.Plan} {c : Nat} (h : q.getBlockPlan a args = .ok (P, c))
    {i j : Nat} (hi : i < P.size) (hj : j < P.size) :
    PutCut.shift P.src i ≠ PutCut.shift P.dst j :=
  PutCut.disjoint_ne (getBlockPlan_spec h).2.2.2.2 hi hj

/-- Helper: `MemCut.peer a names p none = .ok p'` implies `p'` is local to `a`. -/
private theorem peer_none_local {a : Agent} {names : List (Name × Expr.Scalar)} {p p' : Addr}
    (h : MemCut.peer a names p none = .ok p') :
    p' = p ∧ (match p'.space with | .global r => r = a.rankOf | s => s.cta? = a.cta?) := by
  cases hs : p.space <;> simp [MemCut.peer, hs] at h <;>
    split at h <;> first | (cases h; exact ⟨rfl, by simpa [hs] using ‹_›⟩) | cases h

/-- Helper: `MemCut.peer a names p (some (-1)) = .ok p'` implies `p'` is local to `a`. -/
private theorem peer_neg1_local {a : Agent} {names : List (Name × Expr.Scalar)} {p p' : Addr}
    (h : MemCut.peer a names p (some (-1)) = .ok p') :
    p' = p ∧ (match p'.space with | .global r => r = a.rankOf | s => s.cta? = a.cta?) := by
  cases hs : p.space <;> simp [MemCut.peer, hs] at h <;>
    split at h <;> first | (cases h; exact ⟨rfl, by simpa [hs] using ‹_›⟩) | cases h

/-- Helper: `MemCut.peer a names p (some k) = .ok p'` with `0 ≤ k` maps `p'` to `.global k.toNat`. -/
private theorem peer_nonneg_space {a : Agent} {names : List (Name × Expr.Scalar)} {p p' : Addr}
    {k : Int} (hk : 0 ≤ k) (h : MemCut.peer a names p (some k) = .ok p') :
    p'.space = .global k.toNat := by
  have hne : k ≠ -1 := by omega
  have hnotlt : ¬ (k < 0) := by omega
  unfold MemCut.peer at h
  cases k with
  | ofNat n =>
    simp only [bind, Except.bind, pure, Except.pure, hnotlt, ↓reduceIte] at h
    split at h; · cases h
    split at h; swap; · cases h
    split at h; swap; · cases h
    cases h; rfl
  | negSucc n => omega

/-- **Transfer direction.** In an admitted `T.get_block` plan:
1. The destination `P.dst` is always local to the calling agent `a` (own rank global or own CTA).
2. When `src_pe` evaluates to a non-negative rank `k`, the source `P.src` lives on `.global k.toNat`.
3. When `src_pe` is omitted or `-1`, the source `P.src` is also local to `a`. -/
theorem getBlockPlan_direction {q : Cursor} {a : Agent} {args : List Argument}
    {P : PutCut.Plan} {c : Nat} (h : q.getBlockPlan a args = .ok (P, c)) :
    (match P.dst.space with | .global r => r = a.rankOf | s => s.cta? = a.cta?) ∧
    (∀ k : Int, 0 ≤ k → q.peArg (scaleArg? args `src_pe 3) = .ok (some k) →
      P.src.space = .global k.toNat) ∧
    ((q.peArg (scaleArg? args `src_pe 3) = .ok none ∨
        q.peArg (scaleArg? args `src_pe 3) = .ok (some (-1))) →
      (match P.src.space with | .global r => r = a.rankOf | s => s.cta? = a.cta?)) := by
  obtain ⟨-, ⟨_, _, -, -, -, pe, hpe, hs0⟩, ⟨_, _, -, -, hd0⟩, -⟩ :=
    GetBlockCut.getBlockPlan_ok_parts h
  refine ⟨(peer_none_local hd0).2, ?_, ?_⟩
  · intro k hk hpek
    rw [hpek] at hpe
    cases hpe
    exact peer_nonneg_space hk hs0
  · intro hloc
    rcases hloc with hnone | hneg1
    · rw [hnone] at hpe; cases hpe; exact (peer_none_local hs0).2
    · rw [hneg1] at hpe; cases hpe; exact (peer_neg1_local hs0).2

/-- **ValidWork, `get_block`.** A successful cut is issued by a thread `t < B` in a `B`-thread
block and is one `GetBlockCut.step` on `GetBlockCut.elems B c P.size t`. -/
theorem resolveGetBlock_spec {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (h : q.resolveGetBlock s a args = .ok n) :
    ∃ cta g t B P c k, a = .thread cta g t ∧ SyncCut.threadsOf q.names = .ok B ∧ t < B ∧
      q.putDone.getBlockPlan a args = .ok (P, c) ∧ PutCut.stepOf q.names = .ok k ∧
      GetBlockCut.step a P (GetBlockCut.elems B c P.size t) k (q.names.lookup PutCut.valueName)
        (q.putNext s) q.putDone = .ok n := by
  unfold resolveGetBlock at h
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

/-- `resolveGetBlock` refuses any non-thread agent. -/
theorem resolveGetBlock_nonThread {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    (ha : ∀ c g t, a ≠ .thread c g t) :
    q.resolveGetBlock s a args = .error "get_block needs a thread agent" := by
  cases a with
  | thread c g t => exact absurd rfl (ha c g t)
  | _ => rfl

/-- **W1 No-SyncEdge, `resolveGetBlock`.** Every event emitted by `resolveGetBlock` is plain
and never forms a `SyncEdge` (neither as source nor as target). -/
theorem resolveGetBlock_no_syncEdge {q : Cursor} {s : Statement} {a a' : Agent} {args : List Argument}
    {e : Event} {d : AccessValue} {ms : List Emission}
    {cont : List (Option MemCell) → Except String Cursor}
    (h : q.resolveGetBlock s a args = .ok (.emitGroup ⟨a', e, d⟩ ms cont)) :
    ms = [] ∧ a' = a ∧
      ∀ reach p x, ¬ SyncEdge reach p (a', e) x ∧
        ¬ SyncEdge reach p x (a', e) := by
  obtain ⟨_, _, _, _, _, _, _, -, -, -, -, -, hs⟩ := resolveGetBlock_spec h
  exact GetBlockCut.step_no_syncEdge hs

private theorem afterWithGetBlock_empty {ctx : Worker} {p : Cursor}
    (hc : p.codeWithGetBlock = []) (hp : p.pending = none) (σ : DistState) :
    p.afterWithGetBlock ctx σ = .ok (p.frame σ) := by
  have hl : p.localPrefixWithGetBlock = .ok [] := by
    simp [localPrefixWithGetBlock, hc, Macro.anyNestedList]
  simp [afterWithGetBlock, effectWithGetBlock, hl, hp, LocalWord.writeback, Fx.seq, Fx.ok,
    stmtsFx, bind, Except.bind]

private theorem lookup_clear_ne' {names : List (Name × Expr.Scalar)} {k : Name}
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
      split <;> simp only [List.lookup, hkn] <;> exact ih

private theorem threadsOf_bind' (k : Nat) (v : Option Expr.Scalar)
    (names : List (Name × Expr.Scalar)) :
    SyncCut.threadsOf (PutCut.bind k v (PutCut.clear names)) = SyncCut.threadsOf names := by
  have h1 : (SyncCut.threadsName == PutCut.stepName) = Bool.false := by decide
  have h2 : (SyncCut.threadsName == PutCut.valueName) = Bool.false := by decide
  have hres : PutCut.reserved SyncCut.threadsName = Bool.false := by decide
  unfold SyncCut.threadsOf
  cases v with
  | none => simp [PutCut.bind, List.lookup, h1, lookup_clear_ne' hres]
  | some w => simp [PutCut.bind, List.lookup, h1, h2, lookup_clear_ne' hres]

/-- **WorkRuns, `get_block`.** At a `T.get_block` cut of thread `t < B` at event `2 * j` with
element `i = (GetBlockCut.elems B c P.size t)[j]`, `cutAfterWithGetBlock` issues the plain load
of (possibly remote) source element `i`; for every returned cell of a supported dtype, the
continuation has an empty segment (`codeWithGetBlock = []`) and its cut is the plain store of
exactly that cell to local destination element `i`; after it the cursor is at the same call
with event `2 * j + 2` if `j + 1` is below the thread's element count, and otherwise at the
statements after the call with the reserved bindings dropped. -/
theorem getBlock_pair {ctx : Worker} {p : Cursor}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {f : Expr.Frame} {ss : List Statement}
    {args : List Argument} {cta : Cta} {g t B j c i : Nat} {P : PutCut.Plan}
    (hag : ctx.agent = .thread cta g t) (hterm : p.terminal = none)
    (hrest : p.restWithGetBlock = .invoke `T.get_block args :: ss)
    (hB : SyncCut.threadsOf f.names = .ok B) (ht : t < B)
    (hP : (start f ss p.signals).putDone.getBlockPlan ctx.agent args = .ok (P, c))
    (hk : PutCut.stepOf f.names = .ok (2 * j))
    (hi : (GetBlockCut.elems B c P.size t)[j]? = some i) :
    ∃ k1, p.cutAfterWithGetBlock ctx layout f =
        .ok (.emitGroup ⟨ctx.agent, .access .load (PutCut.shift P.src i) .plain, .noValue⟩ [] k1) ∧
      ∀ cell v, PutCut.toScalar cell = some v → ∃ p1, k1 [some cell] = .ok p1 ∧
        p1.codeWithGetBlock = [] ∧ (∀ σ, p1.afterWithGetBlock ctx σ = .ok (p1.frame σ)) ∧
        ∀ σ, ∃ k2, p1.cutAfterWithGetBlock ctx layout (p1.frame σ) =
            .ok (.emitGroup ⟨ctx.agent, .access .store (PutCut.shift P.dst i) .plain,
              .store cell⟩ [] k2) ∧
          ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.signals = p.signals ∧ p2.fixed = f.fixed ∧
            p2.floats = f.floats ∧ p2.pending = none ∧ p2.terminal = none ∧
            PutCut.clear p2.names = PutCut.clear f.names ∧
            (if j + 1 < (GetBlockCut.elems B c P.size t).length then
              p2.todo = .invoke `T.get_block args :: ss ∧ PutCut.stepOf p2.names = .ok (2 * j + 2)
            else p2.todo = ss ∧ p2.names = PutCut.clear f.names) := by
  let s : Statement := .invoke `T.get_block args
  let q := start f ss p.signals
  have h1 : p.cutAfterWithGetBlock ctx layout f = q.resolveGetBlock s ctx.agent args := by
    simp [cutAfterWithGetBlock, hterm, hrest, resolveCutWithGetBlock_getBlock, q, s]
  have hk' : PutCut.stepOf q.names = .ok (2 * j) := hk
  have hB' : SyncCut.threadsOf q.names = .ok B := hB
  have hP' : q.putDone.getBlockPlan ctx.agent args = .ok (P, c) := hP
  have hload : q.resolveGetBlock s ctx.agent args =
      .ok (.emitGroup ⟨ctx.agent, .access .load (PutCut.shift P.src i) .plain, .noValue⟩ []
        (PutCut.loadResult (q.putNext s (2 * j + 1)))) := by
    rw [hag] at hP' ⊢
    simp only [resolveGetBlock, hB', ht, ↓reduceIte, hP', hk', bind, Except.bind, pure, Except.pure,
      GetBlockCut.step_load hi]
  refine ⟨_, h1.trans hload, fun cell v hcv => ⟨q.putNext s (2 * j + 1) (some v), ?_, ?_, ?_, ?_⟩⟩
  · simp [PutCut.loadResult, hcv]
  · simp [codeWithGetBlock, putNext, q, s, siteWithGetBlock_getBlock]
  · exact afterWithGetBlock_empty (by simp [codeWithGetBlock, putNext, q, s, siteWithGetBlock_getBlock]) rfl
  · intro σ
    let p1 := q.putNext s (2 * j + 1) (some v)
    let q1 := start (p1.frame σ) ss p1.signals
    have h2 : p1.cutAfterWithGetBlock ctx layout (p1.frame σ) =
        q1.resolveGetBlock s ctx.agent args := by
      have hr1 : p1.restWithGetBlock = s :: ss := by
        simp [p1, restWithGetBlock, putNext, q, s, start, siteWithGetBlock_getBlock]
      simp only [cutAfterWithGetBlock, hr1]
      exact resolveCutWithGetBlock_getBlock _ _ _ _
    have hB1 : SyncCut.threadsOf q1.names = .ok B := by
      change SyncCut.threadsOf (PutCut.bind (2 * j + 1) (some v) (PutCut.clear f.names)) = .ok B
      rw [threadsOf_bind']
      exact hB
    have hP1 : q1.putDone.getBlockPlan ctx.agent args = .ok (P, c) := by
      rw [← hP]
      apply getBlockPlan_congr
      · simp [q1, p1, q, putDone, putNext, start, frame, PutCut.clear_bind, PutCut.clear_clear]
      · rfl
      · rfl
    have hk1 : PutCut.stepOf q1.names = .ok (2 * j + 1) :=
      PutCut.stepOf_bind (2 * j + 1) (some v) (PutCut.clear q.names)
    have hv1 : q1.names.lookup PutCut.valueName = some v :=
      PutCut.lookup_value_bind (2 * j + 1) v (PutCut.clear q.names)
    have hc := PutCut.ofScalar_toScalar hcv
    have hst : q1.resolveGetBlock s ctx.agent args =
        .ok (.emitGroup ⟨ctx.agent, .access .store (PutCut.shift P.dst i) .plain,
          .store cell⟩ [] fun _ => .ok (if j + 1 < (GetBlockCut.elems B c P.size t).length then
            q1.putNext s (2 * j + 2) none else q1.putDone)) := by
      rw [hag] at hP1 ⊢
      simp only [resolveGetBlock, hB1, ht, ↓reduceIte, hP1, hk1, hv1, bind, Except.bind, pure,
        Except.pure, GetBlockCut.step_store hi hc]
    refine ⟨_, h2.trans hst, fun _ => ⟨_, rfl, ?_⟩⟩
    have hn1 : PutCut.clear q1.names = PutCut.clear f.names := by
      simp [q1, p1, q, putNext, start, frame, PutCut.clear_bind, PutCut.clear_clear]
    split
    · refine ⟨rfl, rfl, rfl, rfl, rfl, ?_, rfl, PutCut.stepOf_bind (2 * j + 2) none (PutCut.clear q1.names)⟩
      simp [putNext, PutCut.clear_bind, PutCut.clear_clear, hn1]
    · refine ⟨rfl, rfl, rfl, rfl, rfl, ?_, rfl, ?_⟩
      · simp [putDone, PutCut.clear_clear, hn1]
      · simp [putDone, hn1]

private theorem get_step_conts {α : Type} {a : Agent} {P : PutCut.Plan} {es : List Nat} {k : Nat}
    {value : Option Expr.Scalar} {again : Nat → Option Expr.Scalar → α} {done : α}
    {n : Next (Except String α)} (h : GetBlockCut.step a P es k value again done = .ok n) :
    Conts (fun x => (∃ k' v, x = again k' v) ∨ x = done) n := by
  obtain ⟨i, -, ⟨-, rfl⟩ | ⟨-, -, -, -, -, rfl⟩⟩ := GetBlockCut.step_spec h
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

/-- **KeepsSignals, `get_block`.** -/
theorem resolveGetBlock_keeps {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (h : q.resolveGetBlock s a args = .ok n) :
    Conts (fun q' => KeepsSignals q q' ∧ PutCut.clear q'.names = PutCut.clear q.names) n := by
  obtain ⟨_, _, _, _, _, _, _, -, -, -, -, -, hs⟩ := resolveGetBlock_spec h
  have hc := get_step_conts hs
  cases n with
  | finish => trivial
  | emitGroup _ _ k =>
    intro vs x hx
    rcases hc vs x hx with ⟨k', v, rfl⟩ | rfl
    · exact ⟨⟨rfl, rfl, rfl⟩, by simp [putNext, PutCut.clear_bind, PutCut.clear_clear]⟩
    · exact ⟨⟨rfl, rfl, rfl⟩, by simp [putDone, PutCut.clear_clear]⟩

/-- **ReadFree, `get_block`.** Every continuation runs the same call again or the rest. -/
theorem resolveGetBlock_readFree {ctx : Context} {q : Cursor} {s : Statement} {a : Agent}
    {args : List Argument} {n : Next (Except String Cursor)}
    (hrf : ReadFreeCode ctx q.signals (s :: q.todo)) (h : q.resolveGetBlock s a args = .ok n) :
    Conts (ReadFree ctx) n := by
  obtain ⟨_, _, _, _, _, _, _, -, -, -, -, -, hs⟩ := resolveGetBlock_spec h
  have hc := get_step_conts hs
  cases n with
  | finish => trivial
  | emitGroup _ _ k =>
    intro vs x hx
    rcases hc vs x hx with ⟨k', v, rfl⟩ | rfl
    · exact hrf
    · exact hrf.tail

private theorem toScalar_ne_region' {c : MemCell} {v : Expr.Scalar}
    (h : PutCut.toScalar c = some v) (r : Expr.Region) : v ≠ .region r := by
  obtain ⟨d, x⟩ := c
  cases d <;> simp only [PutCut.toScalar, Option.some.injEq, reduceCtorEq] at h <;>
    subst h <;> intro hr <;> cases hr

private theorem clear_scoped' {a : Agent} {names : List (Name × Expr.Scalar)}
    (hs : Expr.Scoped a names) : Expr.Scoped a (PutCut.clear names) :=
  fun n r hm => hs n r (List.mem_filter.mp hm).1

private theorem bind_scoped' {a : Agent} {names : List (Name × Expr.Scalar)} {k : Nat}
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

/-- **Scoped, `get_block`.** Every continuation cursor returned by `resolveGetBlock` preserves
`Expr.Scoped a`. -/
theorem resolveGetBlock_scoped {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (hs : Expr.Scoped a q.names)
    (h : q.resolveGetBlock s a args = .ok n) :
    Conts (fun q' => Expr.Scoped a q'.names) n := by
  obtain ⟨_, _, _, _, _, _, _, -, -, -, -, -, hstep⟩ := resolveGetBlock_spec h
  obtain ⟨i, -, ⟨-, rfl⟩ | ⟨-, -, -, -, -, rfl⟩⟩ := GetBlockCut.step_spec hstep
  · intro vs q' hq
    match vs, hq with
    | [some c], hq =>
      simp only [PutCut.loadResult] at hq
      cases hsc : PutCut.toScalar c with
      | none => simp [hsc] at hq
      | some v =>
        simp only [hsc, Except.ok.injEq] at hq
        subst hq
        exact bind_scoped' (fun r hr => toScalar_ne_region' hsc r (Option.some.inj hr))
          (clear_scoped' hs)
  · intro vs q' hq
    simp only [Except.ok.injEq] at hq
    subst hq
    split
    · exact bind_scoped' (v := none) (fun _ hr => nomatch hr) (clear_scoped' hs)
    · exact clear_scoped' hs

/-- **SoundAt, `effectWithGetBlock`.** -/
theorem effectWithGetBlock_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx) (p : Cursor) :
    (p.effectWithGetBlock ctx lib).Sound ctx := by
  unfold effectWithGetBlock
  split
  · exact Fx.fail_sound _ _
  · exact Fx.seq_sound (LocalWord.writeback_sound _ _) (stmtsFx_sound_lib ctx hk ha _)

/-- **SoundAt, `checkedEffectWithGetBlock`.** -/
theorem checkedEffectWithGetBlock_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    (p.checkedEffectWithGetBlock ctx layout lib).Sound ctx :=
  Fx.seq_sound (p.effectWithGetBlock_sound_lib hk ha)
    (Fx.cond_sound (fun _ _ _ => ⟨rfl, rfl⟩) (fun _ _ => Fx.ok_sound _))

/-- **SoundAt / FootprintSound, `Cursor.programWithGetBlock`.** -/
theorem programWithGetBlock_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithGetBlock ctx layout lib).segment pc).FootprintSound := by
  cases pc with
  | error _ => constructor <;> simp [programWithGetBlock]
  | ok p => exact (p.checkedEffectWithGetBlock_sound_lib hk ha layout).segment _ (hs p rfl)

/-- **Run, `Cursor.programWithGetBlock`.** -/
theorem programWithGetBlock_run {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {pc : Except String Cursor} {σ τ : DistState}
    (h : ((programWithGetBlock ctx layout lib).segment pc).run σ = some τ) :
    ∃ p f, pc = .ok p ∧ (p.effectWithGetBlock ctx lib).run (p.frame σ) = .ok f ∧ f.memory = τ ∧
      p.cutAfterWithGetBlock ctx layout f = .ok ((programWithGetBlock ctx layout lib).next pc σ) := by
  cases pc with
  | error _ => cases h
  | ok p =>
    change ((p.checkedEffectWithGetBlock ctx layout lib).run (p.frame σ)).toOption.map (·.memory) =
      some τ at h
    cases hc : (p.checkedEffectWithGetBlock ctx layout lib).run (p.frame σ) with
    | error _ => rw [hc] at h; cases h
    | ok f =>
      rw [hc] at h
      have hm : f.memory = τ := Option.some.inj h
      obtain ⟨x, hx, h1⟩ := Expr.bind_ok hc
      obtain ⟨e, he, h2⟩ := Expr.bind_ok h1
      have hxf : x = f := Except.ok.inj h2
      subst hxf
      refine ⟨p, x, rfl, hx, hm, ?_⟩
      show p.cutAfterWithGetBlock ctx layout x = Except.ok
        (((p.effectWithGetBlock ctx lib).run (p.frame σ) >>= p.cutAfterWithGetBlock ctx layout).toOption.getD .finish)
      rw [hx]
      show p.cutAfterWithGetBlock ctx layout x = Except.ok ((p.cutAfterWithGetBlock ctx layout x).toOption.getD .finish)
      rw [he]; rfl

/-- **Frame, `Cursor.programWithGetBlock`.** A step of `programWithGetBlock` modifies no cell
outside its write footprint, and agreement on its read footprint and agent-local state yields
the exact same next cut and matching written cells. -/
theorem programWithGetBlock_frame {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor}
    (hs : Expr.Scoped ctx.agent p.names) {σ τ σ' : DistState}
    (hrun : ((programWithGetBlock ctx layout lib).segment (.ok p)).run σ = some τ)
    (hag : DistState.AgreesOn (((programWithGetBlock ctx layout lib).segment (.ok p)).reads σ) σ σ')
    (hl : DistState.SameLocal ctx.agent σ σ') :
    (∀ addr, addr ∉ ((programWithGetBlock ctx layout lib).segment (.ok p)).writes σ →
      τ.cell addr = σ.cell addr) ∧
    (∃ τ', ((programWithGetBlock ctx layout lib).segment (.ok p)).run σ' = some τ' ∧
      DistState.AgreesOn (((programWithGetBlock ctx layout lib).segment (.ok p)).writes σ) τ τ' ∧
      DistState.SameLocal ctx.agent τ τ') ∧
    (programWithGetBlock ctx layout lib).next (.ok p) σ' =
      (programWithGetBlock ctx layout lib).next (.ok p) σ := by
  have hsound := programWithGetBlock_sound_lib hk ha layout (.ok p) (fun _ h => by cases h; exact hs)
  have heff := p.checkedEffectWithGetBlock_sound_lib hk ha layout
  obtain ⟨p', f, hp', hf, hmem, hcut⟩ := programWithGetBlock_run hrun
  cases hp'
  have hchk : (p.checkedEffectWithGetBlock ctx layout lib).run (p.frame σ) = .ok f := by
    show (p.effectWithGetBlock ctx lib).run (p.frame σ) >>= _ = _
    rw [hf]
    show (p.cutAfterWithGetBlock ctx layout f >>= fun _ => .ok f) = _
    rw [hcut]; rfl
  obtain ⟨-, -, hdet⟩ := heff.determine (p.frame σ) σ' hag hl
  obtain ⟨υ, hυ, hagree, hloc⟩ := hdet f hchk
  have hrun' : ((programWithGetBlock ctx layout lib).segment (.ok p)).run σ' = some υ := by
    change ((p.checkedEffectWithGetBlock ctx layout lib).run (p.frame σ')).toOption.map (·.memory) =
      some υ
    have hfr : { p.frame σ with memory := σ' } = p.frame σ' := rfl
    rw [hfr] at hυ
    rw [hυ]; rfl
  refine ⟨fun addr haddr => hsound.frame σ τ hrun addr haddr,
    ⟨υ, hrun', by rw [← hmem]; exact hagree, by rw [← hmem]; exact hloc⟩, ?_⟩
  have hfr : { p.frame σ with memory := σ' } = p.frame σ' := rfl
  rw [hfr] at hυ
  obtain ⟨x', hx', h1'⟩ := Expr.bind_ok hυ
  obtain ⟨e', he', h2'⟩ := Expr.bind_ok h1'
  have hx'eq : x' = { f with memory := υ } := Except.ok.inj h2'
  subst hx'eq
  show (((p.effectWithGetBlock ctx lib).run (p.frame σ') >>= p.cutAfterWithGetBlock ctx layout).toOption.getD .finish) =
    (((p.effectWithGetBlock ctx lib).run (p.frame σ) >>= p.cutAfterWithGetBlock ctx layout).toOption.getD .finish)
  rw [hx', hf]
  rfl

end Cursor

/-! ## Part 4: `Nested` and `Unroll` Soundness & Launch Metatheorems -/

private theorem fx_ext_gb {A B : Fx} (hr : ∀ f, A.run f = B.run f) (h₁ : A.reads = B.reads)
    (h₂ : A.writes = B.writes) : A = B := by
  cases A; cases B; cases h₁; cases h₂; congr; funext f; exact hr f

private theorem dropWhile_head_gb {α : Type} {P : α → Bool} :
    ∀ {l : List α} {s : α} {ss : List α}, l.dropWhile P = s :: ss → P s = Bool.false
  | [], _, _, h => by simp at h
  | x :: xs, s, ss, h => by
    by_cases hx : P x
    · rw [List.dropWhile_cons_of_pos hx] at h
      exact dropWhile_head_gb h
    · rw [List.dropWhile_cons_of_neg hx] at h
      cases h
      simpa using hx

private theorem restWithGetBlock_head {p : Cursor} {s : Statement} {ss : List Statement}
    (h : p.restWithGetBlock = s :: ss) :
    Cursor.siteWithGetBlock p.signals s = Bool.true := by
  have := dropWhile_head_gb (P := fun s => !Cursor.siteWithGetBlock p.signals s) h
  simpa using this

private theorem resume_restWithGetBlock (p : Cursor) :
    (Nested.resume p p.restWithGetBlock).restWithGetBlock = p.restWithGetBlock := by
  cases h : p.restWithGetBlock with
  | nil => rfl
  | cons s ss =>
    show List.dropWhile (fun s => !Cursor.siteWithGetBlock p.signals s) (s :: ss) = s :: ss
    exact List.dropWhile_cons_of_neg (by simp [restWithGetBlock_head h])

private theorem leaf_ok_gb {chk : Expr.Frame → Except String Unit} {r r' : List Statement}
    {f g : Expr.Frame} (h : (Walk.leaf chk r).run f = .ok (g, r')) :
    (∃ u, chk f = .ok u) ∧ g = f ∧ r' = r := by
  obtain ⟨u, hu, hg⟩ := Walk.map_ok h
  have hg' : (f, r) = (g, r') := hg
  obtain ⟨h1, h2⟩ := Prod.mk.inj hg'
  exact ⟨⟨u, hu⟩, h1.symm, h2.symm⟩

private theorem cond_ok_gb {c : Value} {k : Expr.Scalar → Walk}
    (hv : ∀ v, (∀ b : Bool, v ≠ .boolean b) → k v = .fail "expected a boolean condition")
    {f g : Expr.Frame} {r : List Statement}
    (h : (Walk.cond (Expr.eval · c) (Expr.evalReads · c) k).run f = .ok (g, r)) :
    ∃ b : Bool, Expr.eval f c = .ok (.boolean b) ∧ (k (.boolean b)).run f = .ok (g, r) := by
  obtain ⟨v, hv₁, h⟩ := Expr.bind_ok h
  by_cases hv' : ∃ b : Bool, v = .boolean b
  · obtain ⟨b, rfl⟩ := hv'; exact ⟨b, hv₁, h⟩
  · rw [hv v fun b h => hv' ⟨b, h⟩] at h; cases h

private theorem checkedWithGetBlock_ok {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {f g : Expr.Frame}
    (h : (p.checkedEffectWithGetBlock ctx layout lib).run f = .ok g) :
    (p.effectWithGetBlock ctx lib).run f = .ok g ∧ ∃ e, p.cutAfterWithGetBlock ctx layout g = .ok e := by
  obtain ⟨x, hx, h⟩ := Expr.bind_ok h
  obtain ⟨e, he, h⟩ := Expr.bind_ok h
  cases h
  exact ⟨hx, e, he⟩

namespace Nested

private theorem checkWithGetBlock_memory (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (r : List Statement) (f : Expr.Frame) (σ : DistState) :
    checkWithGetBlock ctx layout p r { f with memory := σ } =
      checkWithGetBlock ctx layout p r f := rfl

private theorem flatWithGetBlock_fx_lib (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (lib : Ops.Library) :
    (flatWithGetBlock ctx layout p lib).fx = p.checkedEffectWithGetBlock ctx layout lib :=
  fx_ext_gb (fun f => by
    simp only [Walk.fx, flatWithGetBlock]
    cases (p.checkedEffectWithGetBlock ctx layout lib).run f <;> rfl) rfl rfl

private theorem walkWithGetBlock_nested_lib {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} (lib : Ops.Library)
    (h : Macro.anyNestedList (Cursor.siteWithGetBlock p.signals) p.codeWithGetBlock = Bool.true) :
    walkWithGetBlock ctx layout p lib = .seq (LocalWord.writeback ctx p.pending)
      (walkLWithGetBlock ctx p.signals (checkWithGetBlock ctx layout p) p.todo []
        (.leaf (checkWithGetBlock ctx layout p []) []) lib) := by
  unfold walkWithGetBlock; exact if_pos h

private theorem walkWithGetBlock_flat_lib {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} (lib : Ops.Library)
    (h : Macro.anyNestedList (Cursor.siteWithGetBlock p.signals) p.codeWithGetBlock = Bool.false) :
    walkWithGetBlock ctx layout p lib = flatWithGetBlock ctx layout p lib := by
  unfold walkWithGetBlock; exact if_neg (by rw [h]; decide)

private theorem resume_cutWithGetBlock (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame) :
    (resume p p.restWithGetBlock).cutAfterWithGetBlock ctx layout f =
      p.cutAfterWithGetBlock ctx layout f := by
  unfold Cursor.cutAfterWithGetBlock
  rw [resume_restWithGetBlock]
  rfl

private theorem walkLWithGetBlock_rec_lib (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (P : Walk → List Statement → Prop)
    (leaf : ∀ s after, Cursor.siteWithGetBlock signals s = Bool.true →
      P (.leaf (chk (s :: after)) (s :: after)) (s :: after))
    (fail : ∀ e l, P (.fail e) l)
    (step : ∀ s after K, P K after → P (.seq (stmtFx ctx s lib) K) (s :: after))
    (branch : ∀ c yes no after K (k : Expr.Scalar → Walk),
      (∀ b : Bool, k (.boolean b) = walkLWithGetBlock ctx signals chk (if b then yes else no) after K lib) →
      (∀ v, (∀ b : Bool, v ≠ .boolean b) → k v = .fail "expected a boolean condition") →
      (∀ b : Bool, P (walkLWithGetBlock ctx signals chk (if b then yes else no) after K lib)
        ((if b then yes else no) ++ after)) →
      P (.cond (Expr.eval · c) (Expr.evalReads · c) k) (.branch c yes no :: after)) :
    ∀ l after K, P K after → P (walkLWithGetBlock ctx signals chk l after K lib) (l ++ after) := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hK
  cases l with
  | nil => exact hK
  | cons s ss =>
    have hss : P (walkLWithGetBlock ctx signals chk ss after K lib) (ss ++ after) :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hK
    show P (walkSWithGetBlock ctx signals chk s (ss ++ after)
      (walkLWithGetBlock ctx signals chk ss after K lib) lib) (s :: (ss ++ after))
    cases s
    case branch c yes no =>
      simp only [walkSWithGetBlock]
      split
      · exact leaf _ _ ‹_›
      · split
        · refine branch c yes no (ss ++ after) (walkLWithGetBlock ctx signals chk ss after K lib)
            _ (fun b => by cases b <;> rfl) (fun v hv => by
              cases v with
              | boolean b => exact absurd rfl (hv b)
              | _ => rfl) (fun b => ?_)
          cases b
          · exact ih (sizeOf no) (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega) no rfl _ _ hss
          · exact ih (sizeOf yes) (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega) yes rfl _ _ hss
        · exact step _ _ _ hss
    all_goals
      simp only [walkSWithGetBlock, plainWithGetBlock]
      split
      · exact leaf _ _ ‹_›
      · split
        · exact fail _ _
        · exact step _ _ _ hss

theorem walkWithGetBlock_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) :
    (walkWithGetBlock ctx layout p lib).Sound ctx := by
  cases hb : Macro.anyNestedList (Cursor.siteWithGetBlock p.signals) p.codeWithGetBlock
  · rw [walkWithGetBlock_flat_lib lib hb]
    have hs := p.checkedEffectWithGetBlock_sound_lib hk ha layout
    refine ⟨by rw [flatWithGetBlock_fx_lib]; exact hs, fun f σ hag hsl g r hr => ?_⟩
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok hr
    have hg' : (g₀, p.restWithGetBlock) = (g, r) := hg
    obtain ⟨-, rfl⟩ := Prod.mk.inj hg'
    obtain ⟨-, -, hd⟩ := hs.determine f σ hag hsl
    obtain ⟨τ, hτ, -⟩ := hd g₀ hrun
    refine ⟨{ g₀ with memory := τ }, ?_⟩
    show (·, p.restWithGetBlock) <$> (p.checkedEffectWithGetBlock ctx layout lib).run { f with memory := σ } = _
    rw [hτ]; rfl
  · rw [walkWithGetBlock_nested_lib lib hb]
    refine Walk.seq_sound (LocalWord.writeback_sound _ _) ?_
    refine walkLWithGetBlock_rec_lib ctx p.signals (checkWithGetBlock ctx layout p) lib
      (fun W _ => W.Sound ctx)
      (fun s after _ => Walk.leaf_sound (checkWithGetBlock_memory ctx layout p _) _)
      (fun e _ => Walk.fail_sound _ e)
      (fun s _ _ hK => Walk.seq_sound (stmtFx_sound_lib ctx hk ha s) hK)
      (fun c _ _ _ _ k hb hv hP => ?_) p.todo [] _
      (Walk.leaf_sound (checkWithGetBlock_memory ctx layout p _) _)
    refine Walk.cond_sound
      (fun f σ h => ⟨(Expr.eval_congr f σ c h).2, (Expr.eval_congr f σ c h).1⟩) fun v => ?_
    by_cases hv' : ∃ b : Bool, v = .boolean b
    · obtain ⟨b, rfl⟩ := hv'
      rw [hb]; exact hP b
    · rw [hv v fun b h => hv' ⟨b, h⟩]
      exact Walk.fail_sound _ _

theorem programWithGetBlock_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (pc : Except String Cursor) (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithGetBlock ctx layout lib).segment pc).FootprintSound := by
  cases pc with
  | error _ => constructor <;> simp [programWithGetBlock]
  | ok p => exact (walkWithGetBlock_sound_lib hk ha layout p).fx.segment _ (hs p rfl)

theorem walkWithGetBlock_cut_lib {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor}
    {f g : Expr.Frame} {r : List Statement}
    (h : (walkWithGetBlock ctx layout p lib).run f = .ok (g, r)) :
    (∃ e, (resume p r).cutAfterWithGetBlock ctx layout g = .ok e) ∧
      ∀ s ss, r = s :: ss → Cursor.siteWithGetBlock p.signals s = Bool.true := by
  cases hb : Macro.anyNestedList (Cursor.siteWithGetBlock p.signals) p.codeWithGetBlock
  · rw [walkWithGetBlock_flat_lib lib hb] at h
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok h
    have hg' : (g₀, p.restWithGetBlock) = (g, r) := hg
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hg'
    obtain ⟨-, e, he⟩ := checkedWithGetBlock_ok hrun
    exact ⟨⟨e, by rw [resume_cutWithGetBlock]; exact he⟩, fun s ss h => restWithGetBlock_head h⟩
  · rw [walkWithGetBlock_nested_lib lib hb] at h
    have key := walkLWithGetBlock_rec_lib ctx p.signals (checkWithGetBlock ctx layout p) lib
      (fun W _ => ∀ f g r, W.run f = .ok (g, r) →
        (∃ e, (resume p r).cutAfterWithGetBlock ctx layout g = .ok e) ∧
          ∀ s ss, r = s :: ss → Cursor.siteWithGetBlock p.signals s = Bool.true)
      (fun s' after hs f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_gb h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h; exact hs⟩)
      (fun _ _ _ _ _ h => by cases h)
      (fun _ _ _ hK f g r h => by
        obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
        exact hK g₁ g r h)
      (fun c yes no after K k hb hv hP f g r h => by
        obtain ⟨b, -, h⟩ := cond_ok_gb hv h
        rw [hb] at h; exact hP b f g r h)
      p.todo [] (.leaf (checkWithGetBlock ctx layout p []) [])
      (fun f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_gb h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h⟩)
    obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
    exact key g₁ g r h

theorem programWithGetBlock_run_lib {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {pc : Except String Cursor} {σ τ : DistState}
    (h : ((programWithGetBlock ctx layout lib).segment pc).run σ = some τ) :
    ∃ p f r, pc = .ok p ∧ (walkWithGetBlock ctx layout p lib).run (p.frame σ) = .ok (f, r) ∧
      f.memory = τ ∧
      (resume p r).cutAfterWithGetBlock ctx layout f = .ok ((programWithGetBlock ctx layout lib).next pc σ) := by
  cases pc with
  | error _ => cases h
  | ok p =>
    change (Prod.fst <$> (walkWithGetBlock ctx layout p lib).run (p.frame σ)).toOption.map (·.memory) =
      some τ at h
    cases hw : (walkWithGetBlock ctx layout p lib).run (p.frame σ) with
    | error => rw [hw] at h; cases h
    | ok fr =>
      obtain ⟨f, r⟩ := fr
      rw [hw] at h
      have hm : f.memory = τ := Option.some.inj h
      obtain ⟨⟨e, he⟩, -⟩ := walkWithGetBlock_cut_lib hw
      refine ⟨p, f, r, rfl, hw, hm, ?_⟩
      show _ = Except.ok (((walkWithGetBlock ctx layout p lib).run (p.frame σ) >>= fun fr =>
        (resume p fr.2).cutAfterWithGetBlock ctx layout fr.1).toOption.getD .finish)
      rw [hw]
      show _ = Except.ok (((resume p r).cutAfterWithGetBlock ctx layout f).toOption.getD .finish)
      rw [he]; rfl

theorem nextWithGetBlock_determine_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {σ τ : DistState}
    {f : Expr.Frame} {r : List Statement}
    (hag : DistState.AgreesOn ((walkWithGetBlock ctx layout p lib).reads (p.frame σ)) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ)
    (h : (walkWithGetBlock ctx layout p lib).run (p.frame σ) = .ok (f, r)) :
    (programWithGetBlock ctx layout lib).next (.ok p) τ =
      (programWithGetBlock ctx layout lib).next (.ok p) σ := by
  have hs := walkWithGetBlock_sound_lib hk ha layout p
  obtain ⟨g', hg'⟩ := hs.rest (p.frame σ) τ hag hl f r h
  obtain ⟨-, -, hd⟩ := hs.fx.determine (p.frame σ) τ hag hl
  obtain ⟨υ, hυ, -⟩ := hd f (by show Prod.fst <$> _ = _; rw [h]; rfl)
  have hτ : (walkWithGetBlock ctx layout p lib).run (p.frame τ) = .ok (g', r) := hg'
  change Prod.fst <$> (walkWithGetBlock ctx layout p lib).run (p.frame τ) = _ at hυ
  rw [hτ] at hυ
  have hg : g' = { f with memory := υ } := Except.ok.inj hυ
  show ((walkWithGetBlock ctx layout p lib).run (p.frame τ) >>= fun fr =>
      (resume p fr.2).cutAfterWithGetBlock ctx layout fr.1).toOption.getD .finish =
    ((walkWithGetBlock ctx layout p lib).run (p.frame σ) >>= fun fr =>
      (resume p fr.2).cutAfterWithGetBlock ctx layout fr.1).toOption.getD .finish
  rw [hτ, h, hg]; rfl

theorem threadLaunchWithGetBlock_sound_lib {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} {a : ScaleArgs}
    {pc : Except String Cursor} (h : threads a.threadAgent = some a)
    (hk : ContractsSoundAt a.worker (lib a)) (ha : AllocsScoped a.worker)
    (hs : ∀ p, pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchWithGetBlock env σ threads body signals floats lib).program a.threadAgent).segment
      pc).FootprintSound := by
  simp only [threadLaunchWithGetBlock, h, if_true]
  exact programWithGetBlock_sound_lib hk ha a.signalRegion pc hs

theorem threadLaunchWithGetBlock_footprints_lib {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} (actor : Agent)
    (pc : Except String Cursor)
    (hk : ∀ a, threads actor = some a → ContractsSoundAt a.worker (lib a))
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchWithGetBlock env σ threads body signals floats lib).program actor).segment
      pc).FootprintSound := by
  simp only [threadLaunchWithGetBlock]
  cases h : threads actor with
  | none => constructor <;> simp [blockedGetBlock]
  | some a =>
    simp only
    split
    · rename_i he; subst he
      exact programWithGetBlock_sound_lib (hk a h) (thread_allocsScoped _ _ _) a.signalRegion pc
        fun p hp => hs a p h hp
    · constructor <;> simp [blockedGetBlock]

end Nested

namespace Unroll

private theorem sizeOf_append_right_gb {α : Type} [SizeOf α] (a b : List α) :
    sizeOf b ≤ sizeOf (a ++ b) := by
  induction a with
  | nil => exact Nat.le_refl _
  | cons _ xs ih => simp only [List.cons_append, List.cons.sizeOf_spec]; omega

private theorem siteWithGetBlock_not_replayable {signals : List Name} {t : Statement}
    (ht : Cursor.siteWithGetBlock signals t = Bool.true) : replayable t = Bool.false := by
  cases t
  case assign dst v =>
    cases dst
    case «variable» id =>
      cases v
      case call callee args =>
        unfold replayable
        split
        · rename_i id' he
          cases he
          simp [Cursor.siteWithGetBlock, Cursor.site] at ht
        · rename_i id' v' _ he
          cases he
          rfl
        · rfl
      all_goals simp [Cursor.siteWithGetBlock, Cursor.site] at ht
    all_goals simp [replayable]
  all_goals simp [replayable]

private theorem unitWithGetBlock_not_replayable {signals : List Name} {t : Statement}
    (ht : (unitHeadWithGetBlock? signals t).isSome = Bool.true) : replayable t = Bool.false := by
  cases t
  case loop => rfl
  all_goals simp [unitHeadWithGetBlock?] at ht

private theorem split_replay_gb {t : Statement} (ht : replayable t = Bool.false) :
    ∀ (Rb S : List Statement), Rb.all replayable = Bool.true →
      (Rb ++ t :: S).dropWhile replayable = t :: S ∧ (Rb ++ t :: S).takeWhile replayable = Rb
  | [], S, _ => by simp [ht]
  | s :: ss, S, h => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    obtain ⟨h1, h2⟩ := split_replay_gb ht ss S h.2
    simp [h.1, h1, h2]

private theorem unitWithGetBlock_stop {signals : List Name} {i : Name} {v : Nat}
    {Rb : List Statement} {t : Statement} {S : List Statement} (hv : v + 1 < 2^31)
    (hR : Rb.all replayable = Bool.true)
    (ht : Cursor.siteWithGetBlock signals t = Bool.true) (hr : (Macro.rebinds t).isEmpty = Bool.true) :
    unitHeadWithGetBlock? signals (unit i v (Rb ++ t :: S)) = some (i, v, Rb, t, S) := by
  obtain ⟨h1, h2⟩ := split_replay_gb (siteWithGetBlock_not_replayable ht) Rb S hR
  have hv' : v < 2147483647 := by omega
  unfold unit
  rw [unitHeadWithGetBlock?]
  split
  · rename_i t' S' hdrop
    rw [h1] at hdrop; cases hdrop
    simp [h2, ht, hr, hv']
  · rename_i hdrop
    rw [h1] at hdrop; cases hdrop

private theorem unitWithGetBlock_stop_nested {signals : List Name} {i : Name} {v : Nat}
    {Rb : List Statement} {t : Statement} {S : List Statement} (hv : v + 1 < 2^31)
    (hR : Rb.all replayable = Bool.true)
    (ht : (unitHeadWithGetBlock? signals t).isSome = Bool.true) :
    unitHeadWithGetBlock? signals (unit i v (Rb ++ t :: S)) = some (i, v, Rb, t, S) := by
  obtain ⟨h1, h2⟩ := split_replay_gb (unitWithGetBlock_not_replayable ht) Rb S hR
  have hv' : v < 2147483647 := by omega
  unfold unit
  rw [unitHeadWithGetBlock?]
  split
  · rename_i t' S' hdrop
    rw [h1] at hdrop; cases hdrop
    simp [h2, ht, hv']
  · rename_i hdrop
    rw [h1] at hdrop; cases hdrop

theorem cutInWithGetBlock_memory (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (f : Expr.Frame) (σ : DistState) :
    cutInWithGetBlock ctx layout p { f with memory := σ } = cutInWithGetBlock ctx layout p f := by
  induction hn : sizeOf p.todo using Nat.strong_induction_on generalizing p f σ with
  | _ n ih =>
  rw [cutInWithGetBlock, cutInWithGetBlock]
  cases hterm : p.terminal with
  | some _ => rfl
  | none =>
    cases htodo : p.todo with
    | nil => rfl
    | cons s ss =>
      dsimp only
      cases hu : unitHeadWithGetBlock? p.signals s with
      | none => rfl
      | some x =>
        obtain ⟨i, v, Rb, t, S⟩ := x
        have hspec := unitHeadWithGetBlock_spec hu
        have hR := hspec.2.1
        dsimp only
        by_cases hi : f.fixed.contains i = Bool.true
        · simp only [hi, if_true]
        · rw [if_neg hi, if_neg hi]
          rw [show enter { f with memory := σ } i v = { enter f i v with memory := σ } from rfl,
            (replay_run ctx _ Rb hR (enter f i v) σ).1]
          cases hrb : (stmtsFx ctx Rb).run (enter f i v) with
          | error _ => rfl
          | ok g =>
            dsimp only [Functor.map, Except.map]
            by_cases ht : (unitHeadWithGetBlock? p.signals t).isSome = Bool.true
            · simp only [ht, ↓reduceIte]
              have hlt : sizeOf (Cursor.start { g with memory := σ } (t :: S) p.signals).todo < n := by
                have hle := sizeOf_append_right_gb Rb (t :: S)
                show sizeOf (t :: S) < n
                rw [← hn, htodo, hspec.1]
                have h1 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S)) := by
                  unfold unit; simp only [Statement.loop.sizeOf_spec]; omega
                have h2 : sizeOf (unit i v (Rb ++ t :: S)) < sizeOf (unit i v (Rb ++ t :: S) :: ss) := by
                  simp only [List.cons.sizeOf_spec]; omega
                omega
              have hcur : Cursor.start { g with memory := σ } (t :: S) p.signals =
                  Cursor.start g (t :: S) p.signals := rfl
              rw [hcur, ih _ hlt (Cursor.start g (t :: S) p.signals) g σ rfl]
              rfl
            · simp only [ht]; rfl

theorem cutInWithGetBlock_rest (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame) :
    cutInWithGetBlock ctx layout (Nested.resume p p.restWithGetBlock) f =
      p.cutAfterWithGetBlock ctx layout f := by
  have hc : (Nested.resume p p.restWithGetBlock).cutAfterWithGetBlock ctx layout f =
      p.cutAfterWithGetBlock ctx layout f := by
    unfold Cursor.cutAfterWithGetBlock; rw [resume_restWithGetBlock]; rfl
  rw [cutInWithGetBlock]
  split
  · rename_i s ss _ hs
    have hs' : p.restWithGetBlock = s :: ss := hs
    have hu : unitHeadWithGetBlock? (Nested.resume p p.restWithGetBlock).signals s = none :=
      unitHeadWithGetBlock_site (restWithGetBlock_head ((resume_restWithGetBlock p).trans hs'))
    rw [hu]; exact hc
  · exact hc

private theorem checkWithGetBlock_memory (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (r : List Statement) (f : Expr.Frame) (σ : DistState) :
    checkWithGetBlock ctx layout p r { f with memory := σ } =
      checkWithGetBlock ctx layout p r f := by
  unfold checkWithGetBlock; rw [cutInWithGetBlock_memory]

private theorem walkWithGetBlock_nested {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {lib : Ops.Library}
    (h : Macro.anyNestedList (Cursor.siteWithGetBlock p.signals) p.codeWithGetBlock = Bool.true) :
    walkWithGetBlock ctx layout p lib = .seq (LocalWord.writeback ctx p.pending)
      (walkLWithGetBlock ctx p.signals (checkWithGetBlock ctx layout p) p.todo []
        (.leaf (checkWithGetBlock ctx layout p []) []) lib) := by
  unfold walkWithGetBlock; exact if_pos h

private theorem walkWithGetBlock_flat {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {lib : Ops.Library}
    (h : Macro.anyNestedList (Cursor.siteWithGetBlock p.signals) p.codeWithGetBlock = Bool.false) :
    walkWithGetBlock ctx layout p lib = Nested.flatWithGetBlock ctx layout p lib := by
  unfold walkWithGetBlock; exact if_neg (by rw [h]; decide)

private theorem dynKWithGetBlock_sound {c : Worker} {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit}
    (hchk : ∀ r f σ, chk r { f with memory := σ } = chk r f) {i : Name} {B : List Statement}
    {Wb : Walk} {after : List Statement} {K : Walk} (hK : K.Sound c) (hB : Wb.Sound c) :
    ∀ vs, (dynKWithGetBlock ctx signals chk i B Wb after K vs).Sound c
  | [] => hK
  | v :: vs => scopeW_sound hB (fun g r => by
      cases r with
      | nil => exact dynKWithGetBlock_sound hchk hK hB vs
      | cons t S =>
        simp only [iterContWithGetBlock]
        split
        · exact Walk.cond_sound (fun h σ _ => ⟨rfl, scopeStop_memory ctx i v h g σ _⟩)
            fun _ => Walk.leaf_sound (hchk _) _
        · exact Walk.fail_sound _ _)
      (fun g τ r => by cases r <;> rfl)

private theorem walkLWithGetBlock_rec (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (P : Walk → List Statement → Prop)
    (leaf : ∀ s after, stopWithGetBlock signals s = Bool.true →
      P (.leaf (chk (s :: after)) (s :: after)) (s :: after))
    (fail : ∀ e l, P (.fail e) l)
    (step : ∀ s after K, P K after → P (.seq (stmtFx ctx s lib) K) (s :: after))
    (branch : ∀ c yes no after K (k : Expr.Scalar → Walk),
      (∀ b : Bool, k (.boolean b) = walkLWithGetBlock ctx signals chk (if b then yes else no) after K lib) →
      (∀ v, (∀ b : Bool, v ≠ .boolean b) → k v = .fail "expected a boolean condition") →
      (∀ b : Bool, P (walkLWithGetBlock ctx signals chk (if b then yes else no) after K lib)
        ((if b then yes else no) ++ after)) →
      P (.cond (Expr.eval · c) (Expr.evalReads · c) k) (.branch c yes no :: after))
    (dyn : ∀ s after K l i B,
      dynamicCellsWithGetBlock? (threadScalarCells ctx.allocs) signals s = some (l, i, B) →
      P K after →
      P (walkLWithGetBlock ctx signals chk B [] (.leaf (chk []) []) lib) B →
      P (.cond (dynPlan l i) (planReads · l)
        (dynKWithGetBlock ctx signals chk i B
          (walkLWithGetBlock ctx signals chk B [] (.leaf (chk []) []) lib) after K))
        (s :: after))
    (empty : P (.leaf (chk []) []) []) :
    ∀ l after K, P K after → P (walkLWithGetBlock ctx signals chk l after K lib) (l ++ after) := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hK
  cases l with
  | nil => exact hK
  | cons s ss =>
    have hss : P (walkLWithGetBlock ctx signals chk ss after K lib) (ss ++ after) :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hK
    show P (walkSWithGetBlock ctx signals chk s (ss ++ after)
      (walkLWithGetBlock ctx signals chk ss after K lib) lib) (s :: (ss ++ after))
    cases s
    case branch c yes no =>
      simp only [walkSWithGetBlock]
      split
      · exact leaf _ _ ‹_›
      · split
        · refine branch c yes no (ss ++ after) (walkLWithGetBlock ctx signals chk ss after K lib)
            _ (fun b => by cases b <;> rfl) (fun v hv => by
              cases v with
              | boolean b => exact absurd rfl (hv b)
              | _ => rfl) (fun b => ?_)
          cases b
          · exact ih (sizeOf no) (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega) no rfl _ _ hss
          · exact ih (sizeOf yes) (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega) yes rfl _ _ hss
        · exact step _ _ _ hss
    case loop bs it args body =>
      simp only [walkSWithGetBlock, plainWithGetBlock]
      split
      · exact leaf _ _ ‹_›
      · split
        · rename_i l' i' B' hdyn
          have hBeq : B' = body := by
            unfold dynamicCellsWithGetBlock? at hdyn
            cases hlf : (Statement.loop bs it args body).loopForm with
            | error _ => simp [hlf] at hdyn
            | ok lf =>
              simp only [hlf] at hdyn
              cases hsch : lf.schedule with
              | serial =>
                cases hrgs : lf.ranges with
                | nil => simp [hsch, hrgs] at hdyn
                | cons r rs =>
                  cases rs with
                  | nil =>
                    simp only [hsch, hrgs] at hdyn
                    split at hdyn
                    · cases hdyn; rfl
                    · cases hdyn
                  | cons _ _ => simp [hsch, hrgs] at hdyn
              | _ => simp [hsch] at hdyn
          subst hBeq
          have hB : P (walkLWithGetBlock ctx signals chk B' [] (.leaf (chk []) []) lib) (B' ++ []) :=
            ih (sizeOf B') (by subst hn; simp only [List.cons.sizeOf_spec, Statement.loop.sizeOf_spec]; omega) B' rfl [] _ empty
          rw [List.append_nil] at hB
          exact dyn _ _ _ l' i' B' hdyn hss hB
        · split
          · exact fail _ _
          · exact step _ _ _ hss
    all_goals
      simp only [walkSWithGetBlock, plainWithGetBlock]
      split
      · exact leaf _ _ ‹_›
      · split
        · rename_i l' i' B' hdyn
          simp [dynamicCellsWithGetBlock?] at hdyn
        · split
          · exact fail _ _
          · exact step _ _ _ hss

theorem walkWithGetBlock_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) :
    (walkWithGetBlock ctx layout p lib).Sound ctx := by
  cases hb : Macro.anyNestedList (Cursor.siteWithGetBlock p.signals) p.codeWithGetBlock
  · rw [walkWithGetBlock_flat hb]
    have hs := p.checkedEffectWithGetBlock_sound_lib hk ha layout
    refine ⟨by
      have hfx : (Nested.flatWithGetBlock ctx layout p lib).fx =
          p.checkedEffectWithGetBlock ctx layout lib :=
        fx_ext_gb (fun f => by
          simp only [Walk.fx, Nested.flatWithGetBlock]
          cases (p.checkedEffectWithGetBlock ctx layout lib).run f <;> rfl) rfl rfl
      rw [hfx]; exact hs, fun f σ hag hsl g r hr => ?_⟩
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok hr
    have hg' : (g₀, p.restWithGetBlock) = (g, r) := hg
    obtain ⟨-, rfl⟩ := Prod.mk.inj hg'
    obtain ⟨-, -, hd⟩ := hs.determine f σ hag hsl
    obtain ⟨τ, hτ, -⟩ := hd g₀ hrun
    refine ⟨{ g₀ with memory := τ }, ?_⟩
    show (·, p.restWithGetBlock) <$> (p.checkedEffectWithGetBlock ctx layout lib).run { f with memory := σ } = _
    rw [hτ]; rfl
  · rw [walkWithGetBlock_nested hb]
    refine Walk.seq_sound (LocalWord.writeback_sound _ _) ?_
    refine walkLWithGetBlock_rec ctx p.signals (checkWithGetBlock ctx layout p) lib
      (fun W _ => W.Sound ctx)
      (fun s after _ => Walk.leaf_sound (checkWithGetBlock_memory ctx layout p _) _)
      (fun e _ => Walk.fail_sound _ e)
      (fun s _ _ hK => Walk.seq_sound (stmtFx_sound_lib ctx hk ha s) hK)
      (fun c _ _ _ _ k hb hv hP => ?_)
      (fun _ _ _ l i _ _ hK hB => Walk.cond_sound (fun f σ h => dynPlan_congr l i f σ h)
        (dynKWithGetBlock_sound (fun r f σ => checkWithGetBlock_memory ctx layout p r f σ) hK hB))
      (Walk.leaf_sound (checkWithGetBlock_memory ctx layout p _) _) p.todo [] _
      (Walk.leaf_sound (checkWithGetBlock_memory ctx layout p _) _)
    refine Walk.cond_sound
      (fun f σ h => ⟨(Expr.eval_congr f σ c h).2, (Expr.eval_congr f σ c h).1⟩) fun v => ?_
    by_cases hv' : ∃ b : Bool, v = .boolean b
    · obtain ⟨b, rfl⟩ := hv'
      rw [hb]; exact hP b
    · rw [hv v fun b h => hv' ⟨b, h⟩]
      exact Walk.fail_sound _ _

theorem programWithGetBlock_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithGetBlock ctx layout lib).segment pc).FootprintSound := by
  cases pc with
  | error _ => constructor <;> simp [programWithGetBlock]
  | ok p => exact (walkWithGetBlock_sound_lib hk ha layout p).fx.segment _ (hs p rfl)

private theorem dynKWithGetBlock_cut {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {i : Name} {B : List Statement} {Wb : Walk} {after : List Statement} {K : Walk}
    (hK : ∀ f g r, K.run f = .ok (g, r) →
      (∃ e, cutInWithGetBlock ctx layout (Nested.resume p r) g = .ok e) ∧
        ∀ s ss, r = s :: ss → stopWithGetBlock p.signals s = Bool.true) :
    ∀ vs, (∀ v ∈ vs, v + 1 < 2^31) → ∀ f g r,
      (dynKWithGetBlock ctx p.signals (checkWithGetBlock ctx layout p) i B Wb after K vs).run f = .ok (g, r) →
      (∃ e, cutInWithGetBlock ctx layout (Nested.resume p r) g = .ok e) ∧
        ∀ s ss, r = s :: ss → stopWithGetBlock p.signals s = Bool.true
  | [], _, f, g, r, h => hK f g r h
  | v :: vs, hv, f, g, r, h => by
    obtain ⟨⟨g₁, r₁⟩, -, h⟩ := Expr.bind_ok h
    cases r₁ with
    | nil =>
      exact dynKWithGetBlock_cut hK vs (fun w hw => hv w (by simp [hw])) { f with memory := g₁.memory } g r h
    | cons t S =>
      simp only [iterContWithGetBlock] at h
      split at h
      · rename_i hc
        simp only [Bool.or_eq_true, Bool.and_eq_true] at hc
        obtain ⟨B', hB', h⟩ := Expr.bind_ok h
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_gb h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        obtain ⟨Rb, g', rfl, hR, -⟩ := scopeStop_spec hB'
        refine ⟨⟨e, he⟩, fun s' ss h => ?_⟩
        cases h
        rcases hc with ⟨hts, hre⟩ | htn
        · simp [stopWithGetBlock, unitWithGetBlock_stop (hv v (by simp)) hR hts hre]
        · simp [stopWithGetBlock, unitWithGetBlock_stop_nested (hv v (by simp)) hR htn]
      · cases h

theorem walkWithGetBlock_cut {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f g : Expr.Frame} {r : List Statement}
    (h : (walkWithGetBlock ctx layout p lib).run f = .ok (g, r)) :
    (∃ e, cutInWithGetBlock ctx layout (Nested.resume p r) g = .ok e) ∧
      ∀ s ss, r = s :: ss → stopWithGetBlock p.signals s = Bool.true := by
  cases hb : Macro.anyNestedList (Cursor.siteWithGetBlock p.signals) p.codeWithGetBlock
  · rw [walkWithGetBlock_flat hb] at h
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok h
    have hg' : (g₀, p.restWithGetBlock) = (g, r) := hg
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hg'
    obtain ⟨-, e, he⟩ := checkedWithGetBlock_ok hrun
    exact ⟨⟨e, by rw [cutInWithGetBlock_rest]; exact he⟩,
      fun s ss h => by simp [stopWithGetBlock, restWithGetBlock_head h]⟩
  · rw [walkWithGetBlock_nested hb] at h
    have key := walkLWithGetBlock_rec ctx p.signals (checkWithGetBlock ctx layout p) lib
      (fun W _ => ∀ f g r, W.run f = .ok (g, r) →
        (∃ e, cutInWithGetBlock ctx layout (Nested.resume p r) g = .ok e) ∧
          ∀ s ss, r = s :: ss → stopWithGetBlock p.signals s = Bool.true)
      (fun s' after hs f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_gb h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h; exact hs⟩)
      (fun _ _ _ _ _ h => by cases h)
      (fun _ _ _ hK f g r h => by
        obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
        exact hK g₁ g r h)
      (fun c yes no after K k hb hv hP f g r h => by
        obtain ⟨b, -, h⟩ := cond_ok_gb hv h
        rw [hb] at h; exact hP b f g r h)
      (fun s after K l i B hd hK _ f g r h => by
        obtain ⟨vs, hvs, h⟩ := Expr.bind_ok h
        exact dynKWithGetBlock_cut hK vs (dynPlan_ok hvs).2.2 f g r h)
      (fun f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_gb h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h⟩)
      p.todo [] (.leaf (checkWithGetBlock ctx layout p []) [])
      (fun f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_gb h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h⟩)
    obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
    exact key g₁ g r h

theorem programWithGetBlock_run {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {pc : Except String Cursor} {σ τ : DistState}
    (h : ((programWithGetBlock ctx layout lib).segment pc).run σ = some τ) :
    ∃ p f r, pc = .ok p ∧ (walkWithGetBlock ctx layout p lib).run (p.frame σ) = .ok (f, r) ∧
      f.memory = τ ∧
      cutInWithGetBlock ctx layout (Nested.resume p r) f = .ok ((programWithGetBlock ctx layout lib).next pc σ) := by
  cases pc with
  | error _ => cases h
  | ok p =>
    change (Prod.fst <$> (walkWithGetBlock ctx layout p lib).run (p.frame σ)).toOption.map (·.memory) =
      some τ at h
    cases hw : (walkWithGetBlock ctx layout p lib).run (p.frame σ) with
    | error => rw [hw] at h; cases h
    | ok fr =>
      obtain ⟨f, r⟩ := fr
      rw [hw] at h
      have hm : f.memory = τ := Option.some.inj h
      obtain ⟨⟨e, he⟩, -⟩ := walkWithGetBlock_cut hw
      refine ⟨p, f, r, rfl, hw, hm, ?_⟩
      show _ = Except.ok (((walkWithGetBlock ctx layout p lib).run (p.frame σ) >>= fun fr =>
        cutInWithGetBlock ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish)
      rw [hw]
      show _ = Except.ok ((cutInWithGetBlock ctx layout (Nested.resume p r) f).toOption.getD .finish)
      rw [he]; rfl

theorem nextWithGetBlock_determine_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {σ τ : DistState}
    {f : Expr.Frame} {r : List Statement}
    (hag : DistState.AgreesOn ((walkWithGetBlock ctx layout p lib).reads (p.frame σ)) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ)
    (h : (walkWithGetBlock ctx layout p lib).run (p.frame σ) = .ok (f, r)) :
    (programWithGetBlock ctx layout lib).next (.ok p) τ =
      (programWithGetBlock ctx layout lib).next (.ok p) σ := by
  have hs := walkWithGetBlock_sound_lib hk ha layout p
  obtain ⟨g', hg'⟩ := hs.rest (p.frame σ) τ hag hl f r h
  obtain ⟨-, -, hd⟩ := hs.fx.determine (p.frame σ) τ hag hl
  obtain ⟨υ, hυ, -⟩ := hd f (by show Prod.fst <$> _ = _; rw [h]; rfl)
  have hτ : (walkWithGetBlock ctx layout p lib).run (p.frame τ) = .ok (g', r) := hg'
  change Prod.fst <$> (walkWithGetBlock ctx layout p lib).run (p.frame τ) = _ at hυ
  rw [hτ] at hυ
  have hg : g' = { f with memory := υ } := Except.ok.inj hυ
  show ((walkWithGetBlock ctx layout p lib).run (p.frame τ) >>= fun fr =>
      cutInWithGetBlock ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish =
    ((walkWithGetBlock ctx layout p lib).run (p.frame σ) >>= fun fr =>
      cutInWithGetBlock ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish
  rw [hτ, h, hg]
  show (cutInWithGetBlock ctx layout (Nested.resume p r) { f with memory := υ }).toOption.getD .finish =
    (cutInWithGetBlock ctx layout (Nested.resume p r) f).toOption.getD .finish
  rw [cutInWithGetBlock_memory]

theorem threadLaunchLibWithGetBlock_program {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) :
    (threadLaunchLibWithGetBlock env σ threads body signals floats lib).program a.threadAgent =
      programWithGetBlock a.worker a.signalRegion (lib a) := by
  simp only [threadLaunchLibWithGetBlock, h, if_true]

theorem threadLaunchLibWithGetBlock_footprints {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} (actor : Agent)
    (pc : Except String Cursor)
    (hk : ∀ a, threads actor = some a → ContractsSoundAt a.worker (lib a))
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchLibWithGetBlock env σ threads body signals floats lib).program actor).segment
      pc).FootprintSound := by
  simp only [threadLaunchLibWithGetBlock]
  cases h : threads actor with
  | none => constructor <;> simp [blockedGetBlock]
  | some a =>
    simp only
    split
    · rename_i he; subst he
      exact programWithGetBlock_sound_lib (hk a h) (thread_allocsScoped _ _ _) a.signalRegion pc
        fun p hp => hs a p h hp
    · constructor <;> simp [blockedGetBlock]

theorem threadLaunchWithGetBlock_footprints {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchWithGetBlock env σ threads body signals floats).program actor).segment
      pc).FootprintSound := by
  simp only [threadLaunchWithGetBlock]
  cases h : threads actor with
  | none => constructor <;> simp [blockedGetBlock]
  | some a =>
    simp only
    split
    · rename_i he; subst he
      exact programWithGetBlock_sound_lib (contractsSoundAt_libraryAt a.worker)
        (thread_allocsScoped _ _ _) a.signalRegion pc fun p hp => hs a p h hp
    · constructor <;> simp [blockedGetBlock]

end Unroll

namespace Nested

theorem threadLaunchAtWithGetBlock_program {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) :
    (threadLaunchAtWithGetBlock plan env σ threads body signals floats).program a.threadAgent =
      Unroll.programWithGetBlock a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) :=
  Unroll.threadLaunchLibWithGetBlock_program (env := env) (σ := σ) (body := body) (signals := signals)
    (floats := floats) h

theorem threadLaunchAtWithGetBlock_footprints {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchAtWithGetBlock plan env σ threads body signals floats).program actor).segment
      pc).FootprintSound :=
  Unroll.threadLaunchLibWithGetBlock_footprints (env := env) (σ := σ) (body := body)
    (signals := signals) (floats := floats) actor pc
    (fun a _ => contractsSoundAt_threadLibraryAt a.worker plan) hs

end Nested

/-! ## Axiom Cleanliness Audit -/

#axiomsClean VeriTile.TileLang.Scale.GetBlockCut.row_args
#axiomsClean VeriTile.TileLang.Scale.GetBlockCut.owner_lt
#axiomsClean VeriTile.TileLang.Scale.GetBlockCut.mem_elems
#axiomsClean VeriTile.TileLang.Scale.GetBlockCut.elems_disjoint
#axiomsClean VeriTile.TileLang.Scale.GetBlockCut.elems_complete
#axiomsClean VeriTile.TileLang.Scale.GetBlockCut.elems_lt
#axiomsClean VeriTile.TileLang.Scale.GetBlockCut.elems_empty_of_ge_chunks
#axiomsClean VeriTile.TileLang.Scale.GetBlockCut.elems_nonempty_zero
#axiomsClean VeriTile.TileLang.Scale.GetBlockCut.elems_nodup
#axiomsClean VeriTile.TileLang.Scale.GetBlockCut.elems_pairwise_lt
#axiomsClean VeriTile.TileLang.Scale.GetBlockCut.step_nil
#axiomsClean VeriTile.TileLang.Scale.GetBlockCut.step_load
#axiomsClean VeriTile.TileLang.Scale.GetBlockCut.step_store
#axiomsClean VeriTile.TileLang.Scale.GetBlockCut.step_spec
#axiomsClean VeriTile.TileLang.Scale.GetBlockCut.step_no_syncEdge
#axiomsClean VeriTile.TileLang.Scale.GetBlockCut.staticSize_eq_getBlockSize
#axiomsClean VeriTile.TileLang.Scale.GetBlockCut.dropEmpty_other
#axiomsClean VeriTile.TileLang.Scale.GetBlockCut.dropEmpty_drops_empty
#axiomsClean VeriTile.TileLang.Scale.GetBlockCut.dropEmpty_keeps_nonempty
#axiomsClean VeriTile.TileLang.Scale.GetBlockCut.dropEmpty_append
#axiomsClean VeriTile.TileLang.Scale.GetBlockCut.dropEmptyStmt_id_of_nonempty
#axiomsClean VeriTile.TileLang.Scale.GetBlockCut.dropEmpty_id_of_nonempty
#axiomsClean VeriTile.TileLang.Scale.GetBlockCut.noEmpty_dropEmptyStmt
#axiomsClean VeriTile.TileLang.Scale.GetBlockCut.noEmpty_dropEmpty
#axiomsClean VeriTile.TileLang.Scale.GetBlockCut.dropEmpty_idem
#axiomsClean VeriTile.TileLang.Scale.GetBlockCut.dropEmpty_preserves_nonempty_getBlock
#axiomsClean VeriTile.TileLang.Scale.GetBlockCut.isEmptyCall_of_empty_getBlock
#axiomsClean VeriTile.TileLang.Scale.GetBlockCut.isEmptyCall_of_ge_chunks
#axiomsClean VeriTile.TileLang.Scale.Cursor.siteWithGetBlock_getBlock
#axiomsClean VeriTile.TileLang.Scale.Cursor.siteWithGetBlock_other
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithGetBlock_getBlock
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithGetBlock_other
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithBlockTransfer_getBlock
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithBlockTransfer_putBlock
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithBlockTransfer_other
#axiomsClean VeriTile.TileLang.Scale.Cursor.cutAfterWithGetBlock_memory
#axiomsClean VeriTile.TileLang.Scale.Cursor.getBlockSize_congr
#axiomsClean VeriTile.TileLang.Scale.Cursor.getBlockPlan_congr
#axiomsClean VeriTile.TileLang.Scale.Cursor.getBlockPlan_spec
#axiomsClean VeriTile.TileLang.Scale.Cursor.getBlockPlan_disjoint
#axiomsClean VeriTile.TileLang.Scale.Cursor.getBlockPlan_direction
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveGetBlock_spec
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveGetBlock_nonThread
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveGetBlock_no_syncEdge
#axiomsClean VeriTile.TileLang.Scale.Cursor.getBlock_pair
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveGetBlock_keeps
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveGetBlock_readFree
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveGetBlock_scoped
#axiomsClean VeriTile.TileLang.Scale.Cursor.effectWithGetBlock_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Cursor.checkedEffectWithGetBlock_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithGetBlock_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithGetBlock_run
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithGetBlock_frame
#axiomsClean VeriTile.TileLang.Scale.Nested.walkWithGetBlock_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithGetBlock_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.walkWithGetBlock_cut_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithGetBlock_run_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.nextWithGetBlock_determine_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchWithGetBlock_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchWithGetBlock_footprints_lib
#axiomsClean VeriTile.TileLang.Scale.Unroll.unitHeadWithGetBlock_spec
#axiomsClean VeriTile.TileLang.Scale.Unroll.unitHeadWithGetBlock_site
#axiomsClean VeriTile.TileLang.Scale.Unroll.cutInWithGetBlock_memory
#axiomsClean VeriTile.TileLang.Scale.Unroll.cutInWithGetBlock_rest
#axiomsClean VeriTile.TileLang.Scale.Unroll.walkWithGetBlock_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithGetBlock_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Unroll.walkWithGetBlock_cut
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithGetBlock_run
#axiomsClean VeriTile.TileLang.Scale.Unroll.nextWithGetBlock_determine_lib
#axiomsClean VeriTile.TileLang.Scale.Unroll.threadLaunchLibWithGetBlock_program
#axiomsClean VeriTile.TileLang.Scale.Unroll.threadLaunchLibWithGetBlock_footprints
#axiomsClean VeriTile.TileLang.Scale.Unroll.threadLaunchWithGetBlock_footprints
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchAtWithGetBlock_program
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchAtWithGetBlock_footprints

end VeriTile.TileLang.Scale
