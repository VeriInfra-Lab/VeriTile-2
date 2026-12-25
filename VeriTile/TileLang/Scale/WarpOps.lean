import VeriTile.TileLang.Scale.ThreadLaunch

/-! UNSIGNED (#2804 F6). Warp operations in a TileScale thread body.

`T.shuffle_elect(n)` lowers in TileScale 9ba8a605 (`src/tl_templates/cuda/intrin.h`,
`tl_shuffle_elect<n>`) to `__shfl_sync(~0, (threadIdx.x / 32) % (n / 32), 0) == 0 &&
cute::elect_one_sync()`, and for `n = 0` to `canonical_warp_idx_sync() == 0 &&
cute::elect_one_sync()`. The broadcast operand is the same on every lane of a warp, so only
the elected lane is not fixed by the source. It is the launch parameter `ℓ` of
`WarpOps.threadLaunch` (DL-152): every warp elects lane `ℓ` at every call, with the warp
converged there. Each thread then evaluates the call to a boolean of its own coordinates.

`T.tvm_warp_shuffle` and its `_up`/`_down` forms (`__shfl_sync`) read another lane's
register. The thread model has no warp-collective event, so they are refused by name
(DL-153). -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

namespace WarpOps

/-- DL-153. -/
def shuffleRefusal : String := "warp shuffle reads another lane's value and has no warp-collective cut"

/-- `tl_shuffle_elect<n>` at linear thread `t` when the elected lane is `ℓ` (DL-152). -/
def elected (n ℓ t : Nat) : Bool :=
  (if n = 0 then t / 32 == 0 else t / 32 % (n / 32) == 0) && t % 32 == ℓ

/-- The literal `thread_extent` of `T.shuffle_elect` (signature `thread_extent`, one argument). -/
def electExtent? : List Argument → Option Nat
  | [.pos (.integer n)] | [.keyword `thread_extent (.integer n)] => some n
  | _ => none

def isShuffle (c : Name) : Bool :=
  [`T.tvm_warp_shuffle, `T.tvm_warp_shuffle_up, `T.tvm_warp_shuffle_down].contains c

mutual
/-- Replace every `T.shuffle_elect` call by its value at thread `t` of a block with extents
`threads`; refuse every warp shuffle. Nothing else changes. -/
def lowerV (ℓ : Nat) (threads : List Nat) (t : Nat) : Value → Except String Value
  | .call `T.shuffle_elect args => do
    let some n := electExtent? args | throw "shuffle_elect needs a literal thread extent"
    -- `n / 32 = 0` would be a modulus by zero in the lowering.
    unless n = 0 ∨ 32 ≤ n do throw "shuffle_elect thread extent below the warp width"
    -- The lowering divides `threadIdx.x`, not the linear thread index.
    unless threads.drop 1 == [1, 1] do throw "shuffle_elect needs a one-dimensional thread block"
    return .boolean (elected n ℓ t)
  | .call c args =>
    if isShuffle c then .error shuffleRefusal else do return .call c (← lowerAs ℓ threads t args)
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
  | .slice lo hi :: is => do
    let lo' ← match lo with | none => pure none | some v => some <$> lowerV ℓ threads t v
    let hi' ← match hi with | none => pure none | some v => some <$> lowerV ℓ threads t v
    return .slice lo' hi' :: (← lowerIs ℓ threads t is)
termination_by is => sizeOf is
decreasing_by all_goals decreasing_tactic
end

def lowerP (ℓ : Nat) (threads : List Nat) (t : Nat) : Place → Except String Place
  | .index b cs => do return .index b (← lowerIs ℓ threads t cs)
  | p => .ok p

mutual
def lowerS (ℓ : Nat) (threads : List Nat) (t : Nat) : Statement → Except String Statement
  | .assign p v => do return .assign (← lowerP ℓ threads t p) (← lowerV ℓ threads t v)
  | .annotate n s d => do return .annotate n (← lowerV ℓ threads t s) (← lowerV ℓ threads t d)
  | .update p op v => do return .update (← lowerP ℓ threads t p) op (← lowerV ℓ threads t v)
  | .invoke n vs =>
    if isShuffle n then .error shuffleRefusal else do return .invoke n (← lowerAs ℓ threads t vs)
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

/-- Exactly one thread of each aligned group of `n` threads is elected: the one at offset `ℓ`.
For `n = 96` (K26 `DD:653`, `DD:739`) this is one leader per three warps. -/
theorem elected_iff {n ℓ t : Nat} (hn : 32 ∣ n) (h0 : 0 < n) (hℓ : ℓ < 32) :
    elected n ℓ t = Bool.true ↔ t % n = ℓ := by
  obtain ⟨k, rfl⟩ := hn
  have hm : t % (32 * k) = t % 32 + 32 * (t / 32 % k) := Nat.mod_mul
  have hr : t % 32 < 32 := Nat.mod_lt _ (by decide)
  have hd : 32 * k / 32 = k := by omega
  simp only [elected, show ¬ (32 * k = 0) by omega, if_false, hd, Bool.and_eq_true, beq_iff_eq, hm]
  generalize t / 32 % k = m
  generalize t % 32 = r at hr ⊢
  omega

/-- The block-wide form `T.shuffle_elect(0)` elects lane `ℓ` of warp 0 only. -/
theorem elected_zero_iff {ℓ t : Nat} (hℓ : ℓ < 32) : elected 0 ℓ t = Bool.true ↔ t = ℓ := by
  simp only [elected, if_true, Bool.and_eq_true, beq_iff_eq]
  omega

theorem lowerV_elect {ℓ nx t n : Nat} (h : 32 ≤ n) :
    lowerV ℓ [nx, 1, 1] t (.call `T.shuffle_elect [.pos (.integer n)]) =
      .ok (.boolean (elected n ℓ t)) := by
  have h' : n = 0 ∨ 32 ≤ n := .inr h
  simp [lowerV, electExtent?, h', bind, Except.bind, pure, Except.pure]

theorem lowerV_shuffle {ℓ : Nat} {threads : List Nat} {t : Nat} {c : Name} {args : List Argument}
    (h : isShuffle c = Bool.true) : lowerV ℓ threads t (.call c args) = .error shuffleRefusal := by
  have hc : c ≠ `T.shuffle_elect := by rintro rfl; simp [isShuffle] at h
  rw [lowerV]
  · simp [h]
  · exact hc

/-! ## The same reading on `Expr.eval` (#2804 P4) -/

/-- The block thread count of the warp reading is the binding the barrier cut reads. -/
theorem blockThreadsName_eq : Expr.blockThreadsName = SyncCut.threadsName := rfl

/-- On a frame that binds the warp reading's names (`Expr.threadIdxName` to `t`,
`Expr.electLaneName` to `ℓ`, `Expr.blockThreadsName` to a whole number of warps above `t`),
`Expr.eval` gives `T.shuffle_elect(n)` the value `lowerV` substitutes: `elected n ℓ t`. -/
theorem eval_shuffle_elect {f : Expr.Frame} {n ℓ t m : Nat} (hn : n = 0 ∨ 32 ≤ n)
    (ht : f.names.lookup Expr.threadIdxName = some (.integer t))
    (hl : f.names.lookup Expr.electLaneName = some (.integer ℓ))
    (hm : f.names.lookup Expr.blockThreadsName = some (.integer m))
    (hℓ : ℓ < 32) (htm : t < m) (hw : m % 32 = 0) :
    Expr.eval f (.call `T.shuffle_elect [.pos (.integer n)]) = .ok (.boolean (elected n ℓ t)) := by
  rw [Expr.eval.eq_def]
  simp [Expr.shuffleElect, Expr.natBinding, ht, hl, hm, hn, hℓ, htm, hw, elected, bind,
    Except.bind, pure, Except.pure]

/-! ## Thread launch -/

/-- `Scale.threadLaunch` in which each thread starts on its own lowering of the body, with
elected lane `ℓ` (DL-152). A body with a warp shuffle starts every thread refused (DL-153).
The agent programs are unchanged. -/
noncomputable def threadLaunch (ℓ : Nat) (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none) : Dist.Launch (Except String Cursor) :=
  { Scale.threadLaunch env σ threads body signals floats with
    start := fun actor => (threads actor).map fun a =>
      if actor = a.threadAgent then do
        a.initialCursor σ (← lowerL ℓ a.threads a.linearThreadIdx body) signals floats
      else .error "TileScale thread identity mismatch" }

theorem threadLaunch_program (ℓ : Nat) (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats) :
    (threadLaunch ℓ env σ threads body signals floats).program =
      (Scale.threadLaunch env σ threads body signals floats).program := rfl

theorem threadLaunch_start {ℓ : Nat} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body b : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {a : ScaleArgs} (h : threads a.threadAgent = some a)
    (hb : lowerL ℓ a.threads a.linearThreadIdx body = .ok b) :
    (threadLaunch ℓ env σ threads body signals floats).start a.threadAgent =
      some (a.initialCursor σ b signals floats) := by
  simp [threadLaunch, h, hb, bind, Except.bind]

theorem threadLaunch_refused {ℓ : Nat} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {a : ScaleArgs} {e : String} (h : threads a.threadAgent = some a)
    (hb : lowerL ℓ a.threads a.linearThreadIdx body = .error e) :
    (threadLaunch ℓ env σ threads body signals floats).start a.threadAgent = some (.error e) := by
  simp [threadLaunch, h, hb, bind, Except.bind]

end WarpOps
end VeriTile.TileLang.Scale
