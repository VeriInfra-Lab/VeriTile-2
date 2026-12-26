import VeriTile.TileLang.Scale.ThreadLaunch

/-! UNSIGNED (#2804 P9). Generated launches see the bound program.

The generated launch lowers the factory's launch statements, where the closure constants and the
factory arguments (K22 `DL:65–71`: `threads`, `experts_per_sm`, `ranks_per_sm`, `num_experts`,
`num_ranks`) are frame identifiers. `ScaleArgs.toExecFrame` binds only the grid binders and
`ScaleArgs.tensors`, which hold only regions (`ScaleArgs.Valid.tensors_regions`), so no start frame
binds them (#2597 round 17, `k22FrameCaptures_false`, `k22Count2Prem_false`).

`Program.bind` substitutes the captures `Exec.captures` and refuses a body that rebinds, writes or
allocates one (`checkCapture`). Here the integer captures `ScaleArgs.consts` are bound in the
start frame instead, after the binders and tensors and marked fixed, so a read of a capture name
gives its bound value and an assignment to it is refused (`assignment shadows buffer or launch
binder`). `bindLaunch` puts this frame under any thread launch without changing its program.

Named limits: an allocation does not check `fixed`, so a body that allocates a buffer under a
capture name shadows it here, where `Program.bind` refuses it; and the frame route is not proved
equal to lowering `(p.bind args)`. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

/-- An integer capture whose name is not a reserved lowering name. `Exec.captures` gives only
integers, and no Python identifier is a lowering name. -/
def isBoundConst (e : Name × Expr.Scalar) : Bool :=
  match e.2 with
  | .integer _ => !isLoweringName e.1
  | _ => Bool.false

/-- UNSIGNED (#2804 P9). The captures a generated launch binds in the start frame. -/
def ScaleArgs.boundConsts (a : ScaleArgs) : List (Name × Expr.Scalar) :=
  a.consts.filter isBoundConst

/-- UNSIGNED (#2804 P9). The start frame of the bound program: `toExecFrame`, then the captures,
after the binders and tensors and fixed. -/
def ScaleArgs.toExecFrameBound (a : ScaleArgs) (s : DistState)
    (floats : Option Expr.Floats := none) : Except String Expr.Frame := do
  let f ← a.toExecFrame s floats
  return { f with names := f.names ++ a.boundConsts, fixed := f.fixed ++ a.boundConsts.map Prod.fst }

/-- UNSIGNED (#2804 P9). A cursor with the captures `cs` bound after its names and fixed. -/
def Cursor.bindConsts (cs : List (Name × Expr.Scalar)) (p : Cursor) : Cursor :=
  { p with names := p.names ++ cs, fixed := p.fixed ++ cs.map Prod.fst }

/-- UNSIGNED (#2804 P9). The entry point of generated launches: `L` with each participant's start
cursor extended by its `boundConsts`. The program is `L`'s (`bindLaunch_program`). -/
def bindLaunch (threads : Agent → Option ScaleArgs) (L : Dist.Launch (Except String Cursor)) :
    Dist.Launch (Except String Cursor) :=
  { L with start := fun actor => (L.start actor).map fun pc =>
      match threads actor with
      | some a => pc.map (Cursor.bindConsts a.boundConsts)
      | none => pc }

theorem bindLaunch_program (threads : Agent → Option ScaleArgs)
    (L : Dist.Launch (Except String Cursor)) : (bindLaunch threads L).program = L.program := rfl

theorem bindLaunch_start (threads : Agent → Option ScaleArgs)
    (L : Dist.Launch (Except String Cursor)) {a : ScaleArgs} {actor : Agent}
    (h : threads actor = some a) :
    (bindLaunch threads L).start actor =
      (L.start actor).map (Except.map (Cursor.bindConsts a.boundConsts)) := by
  simp only [bindLaunch, h]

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

private theorem lookup_filter {α β : Type} [BEq α] [LawfulBEq α] (q : α × β → Bool)
    {xs : List (α × β)} {k : α} {v : β} (h : xs.lookup k = some v) (hq : q (k, v) = Bool.true) :
    (xs.filter q).lookup k = some v := by
  induction xs with
  | nil => simp at h
  | cons p ps ih =>
    obtain ⟨a, b⟩ := p
    simp only [List.lookup] at h
    cases hk : (k == a)
    · simp only [hk] at h
      rw [List.filter_cons]
      split
      · simp only [List.lookup, hk]; exact ih h
      · exact ih h
    · simp only [hk, Option.some.injEq] at h
      have hka : k = a := beq_iff_eq.1 hk
      subst hka h
      simp [hq]

/-- The bound frame is the unbound frame with the captures after its names. -/
theorem toExecFrameBound_spec {a : ScaleArgs} {s : DistState} {fl : Option Expr.Floats}
    {g : Expr.Frame} (h : a.toExecFrameBound s fl = .ok g) :
    ∃ f, a.toExecFrame s fl = .ok f ∧ g.names = f.names ++ a.boundConsts ∧
      g.fixed = f.fixed ++ a.boundConsts.map Prod.fst ∧ g.memory = f.memory ∧ g.floats = f.floats := by
  unfold ScaleArgs.toExecFrameBound at h
  cases hf : a.toExecFrame s fl with
  | error e => simp [hf, bind, Except.bind] at h
  | ok f =>
    simp only [hf, bind, Except.bind, pure, Except.pure, Except.ok.injEq] at h
    subst h
    exact ⟨f, rfl, rfl, rfl, rfl, rfl⟩

/-- A name the unbound frame binds (a grid binder or a tensor) keeps its binding. -/
theorem toExecFrameBound_lookup_of_some {a : ScaleArgs} {s : DistState} {fl : Option Expr.Floats}
    {f g : Expr.Frame} (hf : a.toExecFrame s fl = .ok f) (hg : a.toExecFrameBound s fl = .ok g)
    {n : Name} {v : Expr.Scalar} (h : f.names.lookup n = some v) : g.names.lookup n = some v := by
  obtain ⟨f', hf', hn, -⟩ := toExecFrameBound_spec hg
  rw [hf] at hf'; cases hf'
  rw [hn]; exact lookup_append_of_some h

/-- **The captures reach the start frame.** A name that is neither a grid binder nor a tensor and
whose capture is an integer looks up to that capture. -/
theorem toExecFrameBound_lookup_const {a : ScaleArgs} {s : DistState} {fl : Option Expr.Floats}
    {g : Expr.Frame} (hg : a.toExecFrameBound s fl = .ok g) {n : Name} {v : Int}
    (hb : n ∉ a.binders) (ht : a.tensors.lookup n = none)
    (hc : a.consts.lookup n = some (.integer v)) (hr : isLoweringName n = Bool.false) :
    g.names.lookup n = some (.integer v) := by
  obtain ⟨f, hf, hn, -⟩ := toExecFrameBound_spec hg
  have hz : (a.binders.zip (a.cta.pid.map fun i => Expr.Scalar.integer (Int.ofNat i))).lookup n =
      none := by
    cases hl : (a.binders.zip (a.cta.pid.map fun i => Expr.Scalar.integer (Int.ofNat i))).lookup n with
    | none => rfl
    | some w => exact absurd (List.of_mem_zip (lookup_some_mem hl)).1 hb
  have hfn : f.names.lookup n = none := by
    unfold ScaleArgs.toExecFrame at hf
    split at hf
    · cases hf
    · split at hf
      · cases hf
      · simp only [Except.ok.injEq] at hf
        subst hf
        exact (lookup_append_of_none hz).trans ht
  rw [hn, lookup_append_of_none hfn]
  exact lookup_filter isBoundConst hc (by simp [isBoundConst, hr])

/-- The bound captures are integers, so they add no buffer to the scope. -/
theorem Cursor.bindConsts_scoped {ag : Agent} {a : ScaleArgs} {p : Cursor}
    (h : Expr.Scoped ag p.names) : Expr.Scoped ag (p.bindConsts a.boundConsts).names := by
  intro n r hm
  simp only [Cursor.bindConsts, List.mem_append] at hm
  rcases hm with hm | hm
  · exact h n r hm
  · simp [ScaleArgs.boundConsts, isBoundConst] at hm

/-- The start cursor's names, fixed and floats are its frame's. -/
theorem initialCursor_frame {a : ScaleArgs} {σ : DistState} {body : List Statement}
    {signals : List Name} {floats : Option Expr.Floats} {p : Cursor}
    (hp : a.initialCursor σ body signals floats = .ok p) :
    ∃ f, a.toExecFrame σ floats = .ok f ∧ p.names = f.names ∧ p.fixed = f.fixed ∧
      p.floats = f.floats := by
  unfold ScaleArgs.initialCursor at hp
  cases hf : a.toExecFrame σ floats with
  | error e => simp [hf, bind, Except.bind] at hp
  | ok f =>
    simp only [hf, bind, Except.bind] at hp
    split at hp
    · cases hp
    · simp only [pure, Except.pure, Except.ok.injEq] at hp
      subst hp
      exact ⟨f, rfl, rfl, rfl, rfl⟩

/-- **A participant of the bound launch starts at the bound frame.** If `L` starts a participant at
its `initialCursor` (as `threadLaunch`, `threadLaunchAt`, `Nested.threadLaunchAt` and, for a body
without a warp exchange site, `Nested.threadLaunchAtCells` do), `bindLaunch` starts it at the same
cursor with the names, fixed and floats of `toExecFrameBound`. -/
theorem bindLaunch_start_frame {threads : Agent → Option ScaleArgs}
    {L : Dist.Launch (Except String Cursor)} {a : ScaleArgs} {σ : DistState}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    (h : threads a.threadAgent = some a)
    (hs : L.start a.threadAgent = some (a.initialCursor σ body signals floats))
    {p : Cursor} (hp : a.initialCursor σ body signals floats = .ok p) :
    ∃ g, a.toExecFrameBound σ floats = .ok g ∧
      (bindLaunch threads L).start a.threadAgent = some (.ok (p.bindConsts a.boundConsts)) ∧
      (p.bindConsts a.boundConsts).names = g.names ∧ (p.bindConsts a.boundConsts).fixed = g.fixed ∧
      (p.bindConsts a.boundConsts).floats = g.floats := by
  obtain ⟨f, hf, hn, hx, hl⟩ := initialCursor_frame hp
  have hg : a.toExecFrameBound σ floats =
      .ok { f with names := f.names ++ a.boundConsts, fixed := f.fixed ++ a.boundConsts.map Prod.fst } := by
    unfold ScaleArgs.toExecFrameBound; rw [hf]; rfl
  refine ⟨_, hg, ?_, ?_, ?_, ?_⟩
  · rw [bindLaunch_start threads L h, hs, hp]; rfl
  · simp [Cursor.bindConsts, hn]
  · simp [Cursor.bindConsts, hx]
  · simp [Cursor.bindConsts, hl]

end VeriTile.TileLang.Scale
