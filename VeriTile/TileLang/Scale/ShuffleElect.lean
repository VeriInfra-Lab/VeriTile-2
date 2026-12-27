import VeriTile.TileLang.Scale.WarpShuffle

/-! UNSIGNED (#2804 P4). Rewrite pass for `T.shuffle_elect(n)` in TileScale thread bodies,
composed into `Nested.threadLaunchAt` / `Nested.rewrittenLaunchAt` after `WarpShuffle.generatedStart`
without modifying `ScaleArgs.toExecFrame`.

`T.shuffle_elect(32)` (K25.2, K25.6, K25.8, K25.22, K26.2, K26.5, K26.7, K28.4, K23.9) and
`T.shuffle_elect(96)` (K26.10, K28.9) are read as warp-scoped elections under DL-152:
for a one-dimensional thread block of whole warps (`0 < nx ∧ nx % 32 = 0`) and an elected
lane `ℓ < 32`, every aligned group of `n` threads (a full warp when `n = 32`) elects
exactly one lane (`t % n = ℓ`). Partial-warp blocks (such as `[48, 1, 1]` or `[16, 1, 1]`),
non-1D blocks, non-warp-multiple extents, and `ℓ ≥ 32` are refused by name.

**Pass ordering (DL-159).** `generatedStartAt` runs `WarpShuffle.generatedStart` (including
`ThreadReturn.elim`, `WarpShuffle.check`, and `WarpShuffle.rewrite`) on the unlowered source body
before `lowerL`. Keeping `T.shuffle_elect` unlowered during `WarpShuffle.check` preserves its
lane-dependent classification (`WarpShuffle.laneCall`), so a warp exchange inside a
`T.shuffle_elect` branch is refused with `WarpShuffle.divergentRefusal`.

**Agreement with `Expr.shuffleElect`.** `evalElect_eq_expr_shuffleElect` and
`lowerV_elect_eq_expr_eval` prove that whenever `evalElect` succeeds on a valid thread `t < nx`,
evaluating the lowered boolean literal agrees with `Expr.shuffleElect` / `Expr.eval` under the
reserved `#thread_idx_x`, `#elect_lane`, and `#block_threads` bindings. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

namespace ShuffleElect

/-- Refusal when the thread block has a partial warp (`nx = 0` or `¬ 32 ∣ nx`). -/
def wholeWarpRefusal : String := "shuffle_elect needs whole warps"

/-- Refusal when the elected lane parameter `ℓ` is not in `0..31`. -/
def laneRefusal : String := "shuffle_elect needs an elected lane below 32"

/-- Refusal when a nonzero `T.shuffle_elect(n)` extent is not a multiple of the warp width 32. -/
def extentMultipleRefusal : String := "shuffle_elect thread extent must be a multiple of 32"

/-- Evaluate one `T.shuffle_elect` call at thread `t` of block `threads` with elected lane `ℓ`. -/
def evalElect (ℓ : Nat) (threads : List Nat) (t : Nat) (args : List Argument) : Except String Value := do
  let some n := WarpOps.electExtent? args | throw "shuffle_elect needs a literal thread extent"
  unless n = 0 ∨ 32 ≤ n do throw "shuffle_elect thread extent below the warp width"
  unless n = 0 ∨ n % 32 = 0 do throw extentMultipleRefusal
  let [nx, 1, 1] := threads | throw "shuffle_elect needs a one-dimensional thread block"
  unless 0 < nx ∧ nx % 32 = 0 do throw wholeWarpRefusal
  unless ℓ < 32 do throw laneRefusal
  return .boolean (WarpOps.elected n ℓ t)

mutual
/-- Does a value contain a `T.shuffle_elect` call anywhere inside it? -/
def hasElectV : Value → Bool
  | .call `T.shuffle_elect _ => Bool.true
  | .call _ args => hasElectAs args
  | .list xs => hasElectVs xs
  | .tuple xs => hasElectVs xs
  | .index _ cs => hasElectIs cs
  | .neg x => hasElectV x
  | .not x => hasElectV x
  | .binary _ x y => hasElectV x || hasElectV y
  | .conditional a b c => hasElectV a || hasElectV b || hasElectV c
  | .layout s _ m => hasElectV s || hasElectV m
  | .layoutMap _ l => hasElectV l
  | _ => Bool.false
termination_by v => sizeOf v
decreasing_by all_goals decreasing_tactic

def hasElectVs : List Value → Bool
  | [] => Bool.false
  | x :: xs => hasElectV x || hasElectVs xs
termination_by xs => sizeOf xs
decreasing_by all_goals decreasing_tactic

def hasElectAs : List Argument → Bool
  | [] => Bool.false
  | .pos v :: as => hasElectV v || hasElectAs as
  | .keyword _ v :: as => hasElectV v || hasElectAs as
termination_by as => sizeOf as
decreasing_by all_goals decreasing_tactic

def hasElectIs : List Index → Bool
  | [] => Bool.false
  | .atIndex v :: is => hasElectV v || hasElectIs is
  | .slice a b :: is =>
    (match a with | none => Bool.false | some v => hasElectV v) ||
    (match b with | none => Bool.false | some v => hasElectV v) ||
    hasElectIs is
termination_by is => sizeOf is
decreasing_by all_goals decreasing_tactic
end

def hasElectP : Place → Bool
  | .variable _ => Bool.false
  | .index _ cs => hasElectIs cs
  | .unpack _ => Bool.false

mutual
def hasElectS : Statement → Bool
  | .annotate _ s ty => hasElectV s || hasElectV ty
  | .assign p v => hasElectP p || hasElectV v
  | .update p _ v => hasElectP p || hasElectV v
  | .invoke _ args => hasElectAs args
  | .ret v => hasElectV v
  | .branch c y n => hasElectV c || hasElectL y || hasElectL n
  | .loop _ _ vs body => hasElectAs vs || hasElectL body
  | .kernel g _ body => hasElectAs g || hasElectL body
  | .role n body => hasElectV n || hasElectL body
  | .assertStatic c _ => hasElectV c
  | .whileLoop c body => hasElectV c || hasElectL body
  | .breakLoop => Bool.false
  | .continueLoop => Bool.false

def hasElectL : List Statement → Bool
  | [] => Bool.false
  | s :: ss => hasElectS s || hasElectL ss
end

mutual
/-- Replace every `T.shuffle_elect(n)` call by `.boolean (WarpOps.elected n ℓ t)` after checking
whole-warp block geometry and `ℓ < 32`. Leaves all other calls (including warp shuffles and
communication sites) intact while traversing their arguments. -/
def lowerV (ℓ : Nat) (threads : List Nat) (t : Nat) : Value → Except String Value
  | .call `T.shuffle_elect args => evalElect ℓ threads t args
  | .call c args => do return .call c (← lowerAs ℓ threads t args)
  | .list xs => do return .list (← lowerVs ℓ threads t xs)
  | .tuple xs => do return .tuple (← lowerVs ℓ threads t xs)
  | .index b cs => do return .index b (← lowerIs ℓ threads t cs)
  | .neg x => do return .neg (← lowerV ℓ threads t x)
  | .not x => do return .not (← lowerV ℓ threads t x)
  | .binary op x y => do return .binary op (← lowerV ℓ threads t x) (← lowerV ℓ threads t y)
  | .conditional a b c => do
    return .conditional (← lowerV ℓ threads t a) (← lowerV ℓ threads t b) (← lowerV ℓ threads t c)
  | .layout s cs m => do return .layout (← lowerV ℓ threads t s) cs (← lowerV ℓ threads t m)
  | .layoutMap b l => do return .layoutMap b (← lowerV ℓ threads t l)
  | v => .ok v
termination_by v => sizeOf v
decreasing_by all_goals decreasing_tactic

def lowerVs (ℓ : Nat) (threads : List Nat) (t : Nat) : List Value → Except String (List Value)
  | [] => .ok []
  | x :: xs => do return (← lowerV ℓ threads t x) :: (← lowerVs ℓ threads t xs)
termination_by xs => sizeOf xs
decreasing_by all_goals decreasing_tactic

def lowerAs (ℓ : Nat) (threads : List Nat) (t : Nat) : List Argument → Except String (List Argument)
  | [] => .ok []
  | .pos v :: as => do return .pos (← lowerV ℓ threads t v) :: (← lowerAs ℓ threads t as)
  | .keyword k v :: as => do return .keyword k (← lowerV ℓ threads t v) :: (← lowerAs ℓ threads t as)
termination_by as => sizeOf as
decreasing_by all_goals decreasing_tactic

def lowerIs (ℓ : Nat) (threads : List Nat) (t : Nat) : List Index → Except String (List Index)
  | [] => .ok []
  | .atIndex v :: is => do return .atIndex (← lowerV ℓ threads t v) :: (← lowerIs ℓ threads t is)
  | .slice a b :: is => do
    let a' ← match a with
      | none => pure none
      | some v => pure (some (← lowerV ℓ threads t v))
    let b' ← match b with
      | none => pure none
      | some v => pure (some (← lowerV ℓ threads t v))
    return .slice a' b' :: (← lowerIs ℓ threads t is)
termination_by is => sizeOf is
decreasing_by all_goals decreasing_tactic
end

def lowerP (ℓ : Nat) (threads : List Nat) (t : Nat) : Place → Except String Place
  | .variable n => .ok (.variable n)
  | .index b cs => do return .index b (← lowerIs ℓ threads t cs)
  | .unpack ns => .ok (.unpack ns)

mutual
def lowerS (ℓ : Nat) (threads : List Nat) (t : Nat) : Statement → Except String Statement
  | .annotate n s ty => do
    return .annotate n (← lowerV ℓ threads t s) (← lowerV ℓ threads t ty)
  | .assign p v => do return .assign (← lowerP ℓ threads t p) (← lowerV ℓ threads t v)
  | .update p op v => do return .update (← lowerP ℓ threads t p) op (← lowerV ℓ threads t v)
  | .invoke c args => do return .invoke c (← lowerAs ℓ threads t args)
  | .ret v => do return .ret (← lowerV ℓ threads t v)
  | .branch c y n => do
    return .branch (← lowerV ℓ threads t c) (← lowerL ℓ threads t y) (← lowerL ℓ threads t n)
  | .loop bs it vs body => do
    return .loop bs it (← lowerAs ℓ threads t vs) (← lowerL ℓ threads t body)
  | .kernel g bs body => do return .kernel (← lowerAs ℓ threads t g) bs (← lowerL ℓ threads t body)
  | .role n body => do return .role (← lowerV ℓ threads t n) (← lowerL ℓ threads t body)
  | .assertStatic c m => do return .assertStatic (← lowerV ℓ threads t c) m
  | .whileLoop c body => do return .whileLoop (← lowerV ℓ threads t c) (← lowerL ℓ threads t body)
  | .breakLoop => .ok .breakLoop
  | .continueLoop => .ok .continueLoop

def lowerL (ℓ : Nat) (threads : List Nat) (t : Nat) : List Statement → Except String (List Statement)
  | [] => .ok []
  | s :: ss => do return (← lowerS ℓ threads t s) :: (← lowerL ℓ threads t ss)
end

/-- `T.shuffle_elect(32)` elects thread `t` iff its lane in the warp is `ℓ`. -/
theorem elected_32_iff {ℓ t : Nat} (hℓ : ℓ < 32) :
    WarpOps.elected 32 ℓ t = Bool.true ↔ t % 32 = ℓ :=
  WarpOps.elected_iff (n := 32) ⟨1, rfl⟩ (by decide) hℓ

/-- In every full warp `w`, `T.shuffle_elect(32)` is true for exactly one lane: `l = ℓ`. -/
theorem elected_unique_per_warp {w ℓ l : Nat} (hℓ : ℓ < 32) (hl : l < 32) :
    WarpOps.elected 32 ℓ (32 * w + l) = Bool.true ↔ l = ℓ := by
  rw [elected_32_iff hℓ]
  have hmod : (32 * w + l) % 32 = l := by omega
  rw [hmod]

theorem lowerV_elect {ℓ nx t n : Nat} (hn : n = 0 ∨ (32 ≤ n ∧ n % 32 = 0))
    (hnx : 0 < nx ∧ nx % 32 = 0) (hℓ : ℓ < 32) :
    lowerV ℓ [nx, 1, 1] t (.call `T.shuffle_elect [.pos (.integer n)]) =
      .ok (.boolean (WarpOps.elected n ℓ t)) := by
  have hge : n = 0 ∨ 32 ≤ n := hn.imp id And.left
  have hmod : n = 0 ∨ n % 32 = 0 := hn.imp id And.right
  simp [lowerV, evalElect, WarpOps.electExtent?, hge, hmod, hnx, hℓ, bind, Except.bind, pure, Except.pure]

theorem lowerV_elect_partial_warp {ℓ nx t n : Nat} (hn : n = 0 ∨ (32 ≤ n ∧ n % 32 = 0))
    (hpart : ¬ (0 < nx ∧ nx % 32 = 0)) :
    lowerV ℓ [nx, 1, 1] t (.call `T.shuffle_elect [.pos (.integer n)]) =
      .error wholeWarpRefusal := by
  have hge : n = 0 ∨ 32 ≤ n := hn.imp id And.left
  have hmod : n = 0 ∨ n % 32 = 0 := hn.imp id And.right
  simp [lowerV, evalElect, WarpOps.electExtent?, hge, hmod, hpart, bind, Except.bind, pure, Except.pure]

/-- Agreement between the substitution pass (`evalElect`) and `Expr.shuffleElect`: whenever
`evalElect` succeeds for a valid thread `t < nx` in `[nx, 1, 1]` and `f.names` carries the three
reserved bindings (`#thread_idx_x`, `#elect_lane`, `#block_threads`), evaluating the lowered
boolean literal on `Expr.eval` gives the exact result of `Expr.shuffleElect f.names args`. -/
theorem evalElect_eq_expr_shuffleElect {f : Expr.Frame} {ℓ nx t : Nat} {args : List Argument}
    {v : Value}
    (ht : f.names.lookup Expr.threadIdxName = some (.integer t))
    (hℓ : f.names.lookup Expr.electLaneName = some (.integer ℓ))
    (hm : f.names.lookup Expr.blockThreadsName = some (.integer nx))
    (hlt : t < nx)
    (hev : evalElect ℓ [nx, 1, 1] t args = .ok v) :
    Expr.eval f v = Expr.shuffleElect f.names args := by
  unfold evalElect at hev
  cases hargs : args with
  | nil => simp [hargs, WarpOps.electExtent?] at hev
  | cons a rest =>
    cases rest with
    | cons _ _ => simp [hargs, WarpOps.electExtent?] at hev
    | nil =>
      cases a with
      | pos val =>
        cases val with
        | integer n =>
          simp only [hargs, WarpOps.electExtent?, bind, Except.bind, pure, Except.pure] at hev
          split at hev <;> try cases hev
          rename_i hge
          split at hev <;> try cases hev
          split at hev <;> try cases hev
          rename_i hnx
          split at hev <;> try cases hev
          rename_i hℓlt
          have hnt : Expr.natBinding f.names Expr.threadIdxName "thread index" = .ok t := by
            simp [Expr.natBinding, ht]
          have hnℓ : Expr.natBinding f.names Expr.electLaneName "elected lane" = .ok ℓ := by
            simp [Expr.natBinding, hℓ]
          have hnm : Expr.natBinding f.names Expr.blockThreadsName "block thread count" = .ok nx := by
            simp [Expr.natBinding, hm]
          have hwm : t < nx ∧ nx % 32 = 0 := ⟨hlt, hnx.2⟩
          simp [Expr.eval, Expr.shuffleElect, WarpOps.elected, hge, hnt, hnℓ, hnm, hℓlt, hwm,
            bind, Except.bind, pure, Except.pure]
        | _ => simp [hargs, WarpOps.electExtent?] at hev
      | keyword k val =>
        by_cases hk : k = `thread_extent
        · subst hk
          cases val with
          | integer n =>
            simp only [hargs, WarpOps.electExtent?, bind, Except.bind, pure, Except.pure] at hev
            split at hev <;> try cases hev
            rename_i hge
            split at hev <;> try cases hev
            split at hev <;> try cases hev
            rename_i hnx
            split at hev <;> try cases hev
            rename_i hℓlt
            have hnt : Expr.natBinding f.names Expr.threadIdxName "thread index" = .ok t := by
              simp [Expr.natBinding, ht]
            have hnℓ : Expr.natBinding f.names Expr.electLaneName "elected lane" = .ok ℓ := by
              simp [Expr.natBinding, hℓ]
            have hnm : Expr.natBinding f.names Expr.blockThreadsName "block thread count" = .ok nx := by
              simp [Expr.natBinding, hm]
            have hwm : t < nx ∧ nx % 32 = 0 := ⟨hlt, hnx.2⟩
            simp [Expr.eval, Expr.shuffleElect, WarpOps.elected, hge, hnt, hnℓ, hnm, hℓlt, hwm,
              bind, Except.bind, pure, Except.pure]
          | _ => simp [hargs, WarpOps.electExtent?] at hev
        · simp [hargs, WarpOps.electExtent?, hk] at hev

/-- `lowerV` on `.call `T.shuffle_elect args` agrees with `Expr.eval` under the reserved bindings. -/
theorem lowerV_elect_eq_expr_eval {f : Expr.Frame} {ℓ nx t : Nat} {args : List Argument}
    {v : Value}
    (ht : f.names.lookup Expr.threadIdxName = some (.integer t))
    (hℓ : f.names.lookup Expr.electLaneName = some (.integer ℓ))
    (hm : f.names.lookup Expr.blockThreadsName = some (.integer nx))
    (hlt : t < nx)
    (hl : lowerV ℓ [nx, 1, 1] t (.call `T.shuffle_elect args) = .ok v) :
    Expr.eval f v = Expr.eval f (.call `T.shuffle_elect args) := by
  simp only [lowerV] at hl
  simpa [Expr.eval] using evalElect_eq_expr_shuffleElect ht hℓ hm hlt hl

/-- `WarpShuffle.generatedStart` followed by per-thread `T.shuffle_elect` lowering at elected lane
`ℓ` (DL-152, DL-159). Running `WarpShuffle.generatedStart` first keeps `T.shuffle_elect` unlowered
during `WarpShuffle.check`, so any warp exchange under a `T.shuffle_elect` branch is refused with
`WarpShuffle.divergentRefusal`. Bodies without `T.shuffle_elect` (`hasElectL body = false`) are
returned unchanged. -/
def generatedStartAt (ℓ : Nat) (a : ScaleArgs) (σ : DistState) (body : List Statement)
    (signals : List Name) (floats : Option Expr.Floats := none) : Except String Cursor := do
  let p ← WarpShuffle.generatedStart a σ body signals floats
  if hasElectL body then
    let todo ← lowerL ℓ a.threads a.linearThreadIdx p.todo
    return { p with todo }
  else
    return p

/-- A body with no `T.shuffle_elect` call starts identically to `WarpShuffle.generatedStart`. -/
theorem generatedStartAt_of_not_hasElect {ℓ : Nat} {a : ScaleArgs} {σ : DistState}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    (he : hasElectL body = Bool.false) :
    generatedStartAt ℓ a σ body signals floats =
      WarpShuffle.generatedStart a σ body signals floats := by
  unfold generatedStartAt
  cases WarpShuffle.generatedStart a σ body signals floats with
  | error e => rfl
  | ok p => simp [he, bind, Except.bind, pure, Except.pure]

/-- A body with no `T.thread_return()`, no warp exchange site, and no `T.shuffle_elect` starts at
`a.initialCursor`. -/
theorem generatedStartAt_none {ℓ : Nat} {a : ScaleArgs} {σ : DistState} {body : List Statement}
    {signals : List Name} {floats : Option Expr.Floats}
    (hr : ThreadReturn.hasReturn body = Bool.false) (hw : (WarpShuffle.rewrite body).2 = 0)
    (he : hasElectL body = Bool.false) :
    generatedStartAt ℓ a σ body signals floats = a.initialCursor σ body signals floats := by
  rw [generatedStartAt_of_not_hasElect he, WarpShuffle.generatedStart_none hr hw]

/-- A `WarpShuffle.generatedStart` refusal (including DL-159 divergent warp exchange under
`T.shuffle_elect`) is preserved by `generatedStartAt`. -/
theorem generatedStartAt_refused_warp {ℓ : Nat} {a : ScaleArgs} {σ : DistState}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats} {e : String}
    (hw : WarpShuffle.generatedStart a σ body signals floats = .error e) :
    generatedStartAt ℓ a σ body signals floats = .error e := by
  simp [generatedStartAt, hw, bind, Except.bind]

/-- A `T.shuffle_elect` lowering refusal (such as a partial-warp block) after a passing
`WarpShuffle.generatedStart` is propagated by `generatedStartAt`. -/
theorem generatedStartAt_refused_elect {ℓ : Nat} {a : ScaleArgs} {σ : DistState}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {p : Cursor} {e : String}
    (hw : WarpShuffle.generatedStart a σ body signals floats = .ok p)
    (he : hasElectL body = Bool.true)
    (hl : lowerL ℓ a.threads a.linearThreadIdx p.todo = .error e) :
    generatedStartAt ℓ a σ body signals floats = .error e := by
  simp [generatedStartAt, hw, he, hl, bind, Except.bind]

end ShuffleElect
end VeriTile.TileLang.Scale
