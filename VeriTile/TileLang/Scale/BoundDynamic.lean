import VeriTile.TileLang.Scale.BoundConsts

/-! UNSIGNED (#2804 P16). Generated launches bind the `T.dynamic` dimensions.

A `T.dynamic("n")` declaration of the factory prelude (K22 `DL:75`: `num_tokens`) makes `n` a
symbolic dimension of the kernel signature (`Program.signature`), not a capture: `Exec.captures`
drops it, so P9's bound frame `ScaleArgs.toExecFrameBound` leaves it unbound (#2597 round 40,
`k22Bound_num_tokens_unbound`). In the reference the runtime gives each such dimension its value at
launch, read off the shapes of the tensors passed (`topk_idx.shape[0]` for `num_tokens`), and the
kernel reads it as a fixed `tir.Var`.

Here the launch supplies these values as a list `vals`. `Program.launchDims p vals` keeps, for each
`T.dynamic` name of `p`, the value `vals` gives it when that value is a valid extent
(`0 ≤ v < 2^31`); a name without such a value stays unbound, so a read of it fails as before.
`ScaleArgs.toExecFrameDyn` binds these dimensions after P9's bound frame and fixes them, and
`bindLaunchDims` is `bindLaunch` with each participant's start cursor extended by them. The program
is unchanged (`bindLaunchDims_program`) and with no dimensions it is `bindLaunch`
(`bindLaunchDims_nil`).

Named limits: the values are launch inputs; they are not derived from the tensor regions, which
carry no shape (`ScaleArgs.Valid.tensors_regions`), so agreement of `vals` with the shapes of the
passed tensors is a premise of the caller; an `int64` dimension with a value of `2^31` or more is not
bound; and, as for P9, the frame route is not proved equal to lowering the bound program. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

/-- The names declared by `T.dynamic` in a list of statements, in order. -/
def dynamicNames : List Statement → List Name
  | [] => []
  | .assign (.variable n) (.call `T.dynamic _) :: ss => n :: dynamicNames ss
  | .assign (.unpack ns) (.call `T.dynamic _) :: ss => ns ++ dynamicNames ss
  | _ :: ss => dynamicNames ss

/-- UNSIGNED (#2804 P16). The `T.dynamic` dimensions of a program: those of the factory body and of
the `prim_func` prelude, or of a direct kernel's prelude. -/
def _root_.VeriTile.TileLang.Program.dynamicDims (p : Program) : List Name :=
  match p.definition with
  | .factory f _ prim _ => dynamicNames (f.body ++ Params.preludeOf prim.body)
  | .direct f => dynamicNames (Params.preludeOf f.body)

/-- A launch value `v` of the dimension `n`, if `v` is a valid extent. -/
def dimValue (vals : List (Name × Int)) (n : Name) : Option (Name × Expr.Scalar) :=
  match vals.lookup n with
  | some v => if 0 ≤ v ∧ v < 2^31 then some (n, .integer v) else none
  | none => none

/-- UNSIGNED (#2804 P16). The `T.dynamic` dimensions of `p` with their launch values `vals`. -/
def _root_.VeriTile.TileLang.Program.launchDims (p : Program) (vals : List (Name × Int)) : List (Name × Expr.Scalar) :=
  p.dynamicDims.filterMap (dimValue vals)

/-- UNSIGNED (#2804 P16). P9's bound frame with the dimensions `dims` bound after it and fixed. -/
def ScaleArgs.toExecFrameDyn (a : ScaleArgs) (dims : List (Name × Expr.Scalar)) (s : DistState)
    (floats : Option Expr.Floats := none) : Except String Expr.Frame := do
  let g ← a.toExecFrameBound s floats
  return { g with names := g.names ++ dims, fixed := g.fixed ++ dims.map Prod.fst }

/-- UNSIGNED (#2804 P16). The entry point of generated launches with `T.dynamic` dimensions: `L`
with each participant's start cursor extended by its `boundConsts` (as `bindLaunch`) and then by
`dims`. The program is `L`'s (`bindLaunchDims_program`). -/
def bindLaunchDims (threads : Agent → Option ScaleArgs) (dims : List (Name × Expr.Scalar))
    (L : Dist.Launch (Except String Cursor)) : Dist.Launch (Except String Cursor) :=
  { L with start := fun actor => (L.start actor).map fun pc =>
      match threads actor with
      | some a => pc.map fun p => (p.bindConsts a.boundConsts).bindConsts dims
      | none => pc }

theorem bindLaunchDims_program (threads : Agent → Option ScaleArgs) (dims : List (Name × Expr.Scalar))
    (L : Dist.Launch (Except String Cursor)) : (bindLaunchDims threads dims L).program = L.program :=
  rfl

/-- With no dimensions, `bindLaunchDims` is P9's `bindLaunch`. -/
theorem bindLaunchDims_nil (threads : Agent → Option ScaleArgs) (L : Dist.Launch (Except String Cursor)) :
    bindLaunchDims threads [] L = bindLaunch threads L := by
  have h : ∀ p : Cursor, p.bindConsts [] = p := fun p => by simp [Cursor.bindConsts]
  unfold bindLaunchDims bindLaunch
  congr 1
  funext actor
  cases threads actor <;> simp [h]

private theorem lookup_append_of_some {α β : Type} [BEq α] [LawfulBEq α]
    {xs ys : List (α × β)} {k : α} {v : β} (h : xs.lookup k = some v) :
    (xs ++ ys).lookup k = some v := by
  induction xs with
  | nil => simp at h
  | cons p ps ih =>
    obtain ⟨a, b⟩ := p
    simp only [List.cons_append, List.lookup] at h ⊢
    cases hk : (k == a)
    · simp only [hk] at h ⊢; exact ih h
    · simp only [hk] at h ⊢; exact h

private theorem lookup_append_of_none {α β : Type} [BEq α] [LawfulBEq α]
    {xs ys : List (α × β)} {k : α} (h : xs.lookup k = none) :
    (xs ++ ys).lookup k = ys.lookup k := by
  induction xs with
  | nil => rfl
  | cons p ps ih =>
    obtain ⟨a, b⟩ := p
    simp only [List.cons_append, List.lookup] at h ⊢
    cases hk : (k == a)
    · simp only [hk] at h ⊢; exact ih h
    · simp [hk] at h

private theorem lookup_some_mem {α β : Type} [BEq α] [LawfulBEq α] {xs : List (α × β)} {k : α}
    {v : β} (h : xs.lookup k = some v) : (k, v) ∈ xs := by
  induction xs with
  | nil => simp at h
  | cons p ps ih =>
    obtain ⟨a, b⟩ := p
    simp only [List.lookup] at h
    cases hk : (k == a)
    · simp only [hk] at h; exact List.mem_cons_of_mem _ (ih h)
    · simp only [hk, Option.some.injEq] at h
      rw [beq_iff_eq.1 hk, ← h]; simp

private theorem lookup_filter_none {α β : Type} [BEq α] [LawfulBEq α] (q : α × β → Bool)
    {xs : List (α × β)} {k : α} (h : xs.lookup k = none) : (xs.filter q).lookup k = none := by
  induction xs with
  | nil => rfl
  | cons p ps ih =>
    obtain ⟨a, b⟩ := p
    simp only [List.lookup] at h
    cases hk : (k == a)
    · simp only [hk] at h
      rw [List.filter_cons]
      split
      · simp only [List.lookup, hk]; exact ih h
      · exact ih h
    · simp [hk] at h

/-- The dynamic frame is the bound frame with `dims` after its names. -/
theorem toExecFrameDyn_spec {a : ScaleArgs} {dims : List (Name × Expr.Scalar)} {s : DistState}
    {fl : Option Expr.Floats} {g : Expr.Frame} (h : a.toExecFrameDyn dims s fl = .ok g) :
    ∃ f, a.toExecFrameBound s fl = .ok f ∧ g.names = f.names ++ dims ∧
      g.fixed = f.fixed ++ dims.map Prod.fst ∧ g.memory = f.memory ∧ g.floats = f.floats := by
  unfold ScaleArgs.toExecFrameDyn at h
  cases hf : a.toExecFrameBound s fl with
  | error e => simp [hf, bind, Except.bind] at h
  | ok f =>
    simp only [hf, bind, Except.bind, pure, Except.pure, Except.ok.injEq] at h
    subst h
    exact ⟨f, rfl, rfl, rfl, rfl, rfl⟩

/-- A name the bound frame binds (a grid binder, a tensor or a capture) keeps its binding. -/
theorem toExecFrameDyn_lookup_of_some {a : ScaleArgs} {dims : List (Name × Expr.Scalar)}
    {s : DistState} {fl : Option Expr.Floats} {f g : Expr.Frame}
    (hf : a.toExecFrameBound s fl = .ok f) (hg : a.toExecFrameDyn dims s fl = .ok g)
    {n : Name} {v : Expr.Scalar} (h : f.names.lookup n = some v) : g.names.lookup n = some v := by
  obtain ⟨f', hf', hn, -⟩ := toExecFrameDyn_spec hg
  rw [hf] at hf'; cases hf'
  rw [hn]; exact lookup_append_of_some h

/-- **The `T.dynamic` dimensions reach the start frame.** A name that is neither a grid binder, a
tensor nor a capture looks up to its value in `dims`. -/
theorem toExecFrameDyn_lookup_dim {a : ScaleArgs} {dims : List (Name × Expr.Scalar)} {s : DistState}
    {fl : Option Expr.Floats} {g : Expr.Frame} (hg : a.toExecFrameDyn dims s fl = .ok g) {n : Name}
    {v : Expr.Scalar} (hb : n ∉ a.binders) (ht : a.tensors.lookup n = none)
    (hc : a.consts.lookup n = none) (hd : dims.lookup n = some v) : g.names.lookup n = some v := by
  obtain ⟨f, hf, hn, -⟩ := toExecFrameDyn_spec hg
  obtain ⟨e, he, hen, -⟩ := toExecFrameBound_spec hf
  have hz : (a.binders.zip (a.cta.pid.map fun i => Expr.Scalar.integer (Int.ofNat i))).lookup n =
      none := by
    cases hl : (a.binders.zip (a.cta.pid.map fun i => Expr.Scalar.integer (Int.ofNat i))).lookup n with
    | none => rfl
    | some w => exact absurd (List.of_mem_zip (lookup_some_mem hl)).1 hb
  have hen0 : e.names.lookup n = none := by
    unfold ScaleArgs.toExecFrame at he
    split at he
    · cases he
    · split at he
      · cases he
      · simp only [Except.ok.injEq] at he
        subst he
        exact (lookup_append_of_none hz).trans ht
  have hfn : f.names.lookup n = none := by
    rw [hen, lookup_append_of_none hen0]
    exact lookup_filter_none isBoundConst hc
  rw [hn, lookup_append_of_none hfn]
  exact hd

theorem dimValue_fst {vals : List (Name × Int)} {n : Name} {x : Name × Expr.Scalar}
    (h : dimValue vals n = some x) : x.1 = n := by
  unfold dimValue at h
  split at h
  · split at h
    · cases h; rfl
    · cases h
  · cases h

/-- A declared dimension with a valid launch value looks up to it. -/
theorem filterMap_dimValue_lookup {vals : List (Name × Int)} {ns : List Name} {n : Name} {v : Int}
    (hm : n ∈ ns) (hv : vals.lookup n = some v) (h0 : 0 ≤ v) (h1 : v < 2^31) :
    (ns.filterMap (dimValue vals)).lookup n = some (.integer v) := by
  have hdv : dimValue vals n = some (n, .integer v) := by
    unfold dimValue; rw [hv]; exact if_pos ⟨h0, h1⟩
  induction ns with
  | nil => simp at hm
  | cons m ms ih =>
    by_cases hnm : n = m
    · subst hnm
      simp [hdv]
    · have hm' : n ∈ ms := by simpa [hnm] using hm
      have hk : (n == m) = Bool.false := by simpa using hnm
      cases hd : dimValue vals m with
      | none => simp only [List.filterMap_cons, hd]; exact ih hm'
      | some x =>
        obtain ⟨a, b⟩ := x
        have ha : a = m := dimValue_fst hd
        subst ha
        simp only [List.filterMap_cons, hd, List.lookup, hk]
        exact ih hm'

/-- **A `T.dynamic` dimension of `p` with a valid launch value is bound to it.** -/
theorem _root_.VeriTile.TileLang.Program.launchDims_lookup {p : Program} {vals : List (Name × Int)} {n : Name} {v : Int}
    (hm : n ∈ p.dynamicDims) (hv : vals.lookup n = some v) (h0 : 0 ≤ v) (h1 : v < 2^31) :
    (p.launchDims vals).lookup n = some (.integer v) :=
  filterMap_dimValue_lookup hm hv h0 h1

/-- The launch dimensions are integers, so they add no buffer to the scope. -/
theorem Cursor.bindLaunchDims_scoped {ag : Agent} {a : ScaleArgs} {p : Cursor} {q : Program}
    {vals : List (Name × Int)} (h : Expr.Scoped ag p.names) :
    Expr.Scoped ag ((p.bindConsts a.boundConsts).bindConsts (q.launchDims vals)).names := by
  intro n r hm
  simp only [Cursor.bindConsts, List.mem_append] at hm
  rcases hm with (hm | hm) | hm
  · exact h n r hm
  · simp [ScaleArgs.boundConsts, isBoundConst] at hm
  · simp only [Program.launchDims, List.mem_filterMap, dimValue] at hm
    obtain ⟨m, -, hm⟩ := hm
    split at hm
    · split at hm <;> simp at hm
    · simp at hm

/-- **A participant of the launch starts at the dynamic frame.** If `L` starts a participant at its
`initialCursor` (as `threadLaunch`, `threadLaunchAt`, `Nested.threadLaunchAt` and, for a body
without a warp exchange site, `Nested.threadLaunchAtCells` do), `bindLaunchDims` starts it at the
same cursor with the names, fixed and floats of `toExecFrameDyn`. -/
theorem bindLaunchDims_start_frame {threads : Agent → Option ScaleArgs}
    {dims : List (Name × Expr.Scalar)} {L : Dist.Launch (Except String Cursor)} {a : ScaleArgs}
    {σ : DistState} {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    (h : threads a.threadAgent = some a)
    (hs : L.start a.threadAgent = some (a.initialCursor σ body signals floats))
    {p : Cursor} (hp : a.initialCursor σ body signals floats = .ok p) :
    ∃ g, a.toExecFrameDyn dims σ floats = .ok g ∧
      (bindLaunchDims threads dims L).start a.threadAgent =
        some (.ok ((p.bindConsts a.boundConsts).bindConsts dims)) ∧
      ((p.bindConsts a.boundConsts).bindConsts dims).names = g.names ∧
      ((p.bindConsts a.boundConsts).bindConsts dims).fixed = g.fixed ∧
      ((p.bindConsts a.boundConsts).bindConsts dims).floats = g.floats := by
  obtain ⟨f, hf, hn, hx, hl⟩ := initialCursor_frame hp
  have hg : a.toExecFrameDyn dims σ floats =
      .ok { f with names := f.names ++ a.boundConsts ++ dims,
                   fixed := f.fixed ++ a.boundConsts.map Prod.fst ++ dims.map Prod.fst } := by
    unfold ScaleArgs.toExecFrameDyn ScaleArgs.toExecFrameBound; rw [hf]; rfl
  refine ⟨_, hg, ?_, ?_, ?_, ?_⟩
  · simp only [bindLaunchDims, hs, h, hp, Option.map_some, Except.map]
  · simp [Cursor.bindConsts, hn]
  · simp [Cursor.bindConsts, hx]
  · simp [Cursor.bindConsts, hl]

end VeriTile.TileLang.Scale
