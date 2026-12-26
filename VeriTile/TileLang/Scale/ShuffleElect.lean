import VeriTile.TileLang.Scale.LaunchRewrite
import VeriTile.TileLang.Scale.WarpOps

/-! UNSIGNED (#2804 P4). Rewrite pass for `T.shuffle_elect(n)` in TileScale thread bodies,
composing with `Nested.rewrittenLaunchAt` / `Nested.walkS` without modifying `Expr.eval`.

`T.shuffle_elect(32)` (K25.2, K25.6, K25.8, K25.22, K26.2, K26.5, K26.7, K28.4, K23.9) and
`T.shuffle_elect(96)` (K26.10, K28.9) are read as warp-scoped elections under DL-152:
for a one-dimensional thread block of whole warps (`0 < nx ∧ nx % 32 = 0`) and an elected
lane `ℓ < 32`, every aligned group of `n` threads (a full warp when `n = 32`) elects
exactly one lane (`t % n = ℓ`). Partial-warp blocks (such as `[48, 1, 1]` or `[16, 1, 1]`),
non-1D blocks, non-warp-multiple extents, and `ℓ ≥ 32` are refused by name.

Unlike `WarpOps.lowerV`, this pass leaves `T.tvm_warp_shuffle*` calls untouched so it
composes cleanly with `WarpShuffle.generatedStart` and `Nested.walkS`. -/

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

/-- `Nested.rewrittenLaunchAt` with per-thread `T.shuffle_elect` lowering at elected lane `ℓ`
(DL-152). `Nested.uniformCheck` runs before lowering so a CTA collective inside an elected
branch is still refused as divergent. Each thread then lowers `T.shuffle_elect` (refusing
partial-warp blocks) before `WarpShuffle.generatedStart`. The agent programs are unchanged. -/
noncomputable def rewrittenLaunchAt (ℓ : Nat) (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    (σ : DistState) (threads : Agent → Option ScaleArgs) (outer : List Name)
    (body : List Statement) (signals : List Name) (floats : Option Expr.Floats := none) :
    Dist.Launch (Except String Cursor) :=
  match Nested.launchBody outer body with
  | .ok (allocs, code) =>
    let base := Nested.threadLaunchAt plan env σ (Nested.withAllocs allocs threads) code signals floats
    { base with
      start := fun actor => match Nested.uniformCheck code with
        | .error e => (threads actor).map fun _ => .error e
        | .ok () => (Nested.withAllocs allocs threads actor).map fun a =>
            if actor = a.threadAgent then do
              let lowered ← lowerL ℓ a.threads a.linearThreadIdx code
              WarpShuffle.generatedStart a σ lowered signals floats
            else .error "TileScale thread identity mismatch" }
  | .error e =>
    { Nested.threadLaunchAt plan env σ threads [] signals floats with
      start := fun actor => (threads actor).map fun _ => .error e }

theorem rewrittenLaunchAt_program {ℓ : Nat} {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {allocs : Option (List Allocation)} {code : List Statement} {a : ScaleArgs}
    (hb : Nested.launchBody outer body = .ok (allocs, code)) (h : threads a.threadAgent = some a) :
    (rewrittenLaunchAt ℓ plan env σ threads outer body signals floats).program a.threadAgent =
      Unroll.program (Nested.entry allocs a).worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) := by
  simp only [rewrittenLaunchAt, hb]
  rw [← Nested.entry_agent allocs a, Nested.threadLaunchAt_program (Nested.withAllocs_entry h)]
  cases allocs <;> rfl

theorem rewrittenLaunchAt_start {ℓ : Nat} {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {allocs : Option (List Allocation)} {code lowered : List Statement} {a : ScaleArgs}
    (hb : Nested.launchBody outer body = .ok (allocs, code)) (h : threads a.threadAgent = some a)
    (hu : Nested.uniformCheck code = .ok ())
    (hl : lowerL ℓ (Nested.entry allocs a).threads (Nested.entry allocs a).linearThreadIdx code = .ok lowered) :
    (rewrittenLaunchAt ℓ plan env σ threads outer body signals floats).start a.threadAgent =
      some (WarpShuffle.generatedStart (Nested.entry allocs a) σ lowered signals floats) := by
  simp only [rewrittenLaunchAt, hb, hu]
  rw [← Nested.entry_agent allocs a, Nested.withAllocs_entry h]
  simp [hl, bind, Except.bind]

theorem rewrittenLaunchAt_refused_elect {ℓ : Nat} {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {allocs : Option (List Allocation)} {code : List Statement} {a : ScaleArgs} {e : String}
    (hb : Nested.launchBody outer body = .ok (allocs, code)) (h : threads a.threadAgent = some a)
    (hu : Nested.uniformCheck code = .ok ())
    (hl : lowerL ℓ (Nested.entry allocs a).threads (Nested.entry allocs a).linearThreadIdx code = .error e) :
    (rewrittenLaunchAt ℓ plan env σ threads outer body signals floats).start a.threadAgent =
      some (.error e) := by
  simp only [rewrittenLaunchAt, hb, hu]
  rw [← Nested.entry_agent allocs a, Nested.withAllocs_entry h]
  simp [hl, bind, Except.bind]

theorem rewrittenLaunchAt_footprints {ℓ : Nat} {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {allocs : Option (List Allocation)} {code : List Statement}
    (hb : Nested.launchBody outer body = .ok (allocs, code)) (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((rewrittenLaunchAt ℓ plan env σ threads outer body signals floats).program actor).segment
      pc).FootprintSound := by
  simp only [rewrittenLaunchAt, hb]
  refine Nested.threadLaunchAt_footprints actor pc fun a' q ha' hq => ?_
  cases allocs with
  | none => exact hs a' q ha' hq
  | some l =>
    simp only [Nested.withAllocs, Option.map_eq_some_iff] at ha'
    obtain ⟨a, ha, rfl⟩ := ha'
    exact hs a q ha hq

end ShuffleElect
end VeriTile.TileLang.Scale
