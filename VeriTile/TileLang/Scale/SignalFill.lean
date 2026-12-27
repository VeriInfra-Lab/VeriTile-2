import VeriTile.TileLang.Scale.NestedLaunchAt
import VeriTile.TileLang.Scale.MemCut

/-! UNSIGNED (F19, #2804, DL-164). `T.clear` and `T.fill` of a declared signal word.

F1c (DL-155) gives a `T.st` into a declared signal buffer the word's counting-view cell, the
`.nat` cell that waits, guards, `atom_add` and the word releases read (`Machine.count?`).
`threadLibrarySig signals` gives `T.clear` and `T.fill` on such a buffer the same reading: the
per-thread fill (F10, DL-130) writes the counting-view cell `.of .nat k` into the thread's share
of the buffer's cells. On the pinned hardware an int32 zero and a counting-view zero are the same
bits.

- The fill runs on `signalView r`, the buffer with dtype `.nat`. The cells are the same, since
  `Region.addrAt` does not read the dtype, so the F10 contract and its soundness are reused as
  they are, and the plan entry is the one of the int32 buffer.
- A fill value is a literal `k` with `0 ≤ k < 2^32 - 1`. A negative value is refused
  (`signalFillNegativeRefusal`): its counting view would be `2^32 + k`, which the ordered waits
  compare as unsigned bits (DL-155). A value at or above `2^32 - 1` is refused
  (`signalFillLargeRefusal`): one counting release adds `1` without wrapping (`SignalOp.apply`),
  and `T.ld` refuses a counting word at or above `2^32` (`MemCut.loadValue`).
- A buffer is a declared signal when the operand names one of `signals`, as at F1c's store arm.
  Every other call, and a clear or fill of any other buffer, resolves as in `threadLibraryAt`
  (`signalFillBuilder_undeclared`, `signalClearBuilder_undeclared`, `threadLibrarySig_nil`).

`Nested.threadLaunchSig` is `Nested.threadLaunchAt` with this library and the launch's own
signal list. `Nested.threadLaunchAt` keeps its definition. -/

namespace VeriTile.TileLang.Ops
open Lean VeriTile.Dist Expr
open VeriTile.Triton (MemCell)

open private regionOperand from VeriTile.TileLang.Ops.Reduce

/-- UNSIGNED (F19). The refusal of a negative fill of a declared signal word. -/
def signalFillNegativeRefusal : String :=
  "T.fill of a declared signal word with a negative value: the counting view orders words as " ++
    "naturals (F19, DL-164)"

/-- UNSIGNED (F19). The refusal of a fill of a declared signal word at or above `2^32 - 1`. -/
def signalFillLargeRefusal : String :=
  "T.fill of a declared signal word with a value at or above 2^32 - 1: one counting release " ++
    "would leave the range that T.ld reads (F19, DL-164)"

/-- UNSIGNED (F19). The buffer operand names a declared signal. -/
def signalOperand (signals : List Name) : Option Value → Bool
  | some (.ident n) => signals.contains n
  | _ => Bool.false

/-- UNSIGNED (F19). The buffer in its counting view: the same cells, dtype `.nat`. -/
def signalView (r : Region) : Region := {r with dtype := .nat}

/-- UNSIGNED (F19). The counting-view cell of a signal fill value `i`. -/
def signalFillInt (i : Int) : Except String MemCell := do
  if i < 0 then throw signalFillNegativeRefusal
  unless i < 4294967295 do throw signalFillLargeRefusal
  return .of .nat i.toNat

/-- UNSIGNED (F19). The counting-view cell of a signal fill literal. -/
def signalFillCell (v : Option Value) : Except String MemCell :=
  match v with
  | some (.integer n) => signalFillInt n
  | some (.neg (.integer n)) => signalFillInt (-(n : Int))
  | _ => .error "fill value must be an integer literal"

/-- UNSIGNED (F19). A declared signal buffer is an int32 buffer. -/
def signalBuffer (names : List (Name × Expr.Scalar)) (v : Option Value) : Except String Region := do
  let r ← regionOperand names v
  unless r.dtype == .int && !r.int64 do
    throw "T.fill/T.clear of a declared signal word: expected an int32 buffer (F19, DL-164)"
  return r

/-- UNSIGNED (F19). The per-thread `T.fill`, with a declared signal word in its counting view. -/
noncomputable def signalFillBuilder (signals : List Name) (plan : FillPlan) : Builder :=
  fun agent names c =>
    if signalOperand signals (c.operand? `buffer) then do
      let r ← signalBuffer names (c.operand? `buffer)
      threadFillFor (fun _ => plan r) agent (signalView r) (← signalFillCell (c.operand? `value))
    else threadFillBuilder plan agent names c

/-- UNSIGNED (F19). The per-thread `T.clear`, with a declared signal word in its counting view. -/
noncomputable def signalClearBuilder (signals : List Name) (plan : FillPlan) : Builder :=
  fun agent names c =>
    if signalOperand signals (c.operand? `buffer) then do
      let r ← signalBuffer names (c.operand? `buffer)
      threadFillFor (fun _ => plan r) agent (signalView r) (.of .nat 0)
    else threadClearBuilder plan agent names c

/-- UNSIGNED (F19). The per-thread library with the declared signals `signals`. -/
noncomputable def threadLibrarySig (signals : List Name) (mode : Mode) (support : GemmSupport)
    (R : VeriTile.Triton.RoundingModel) (plan : FillPlan) : Library
  | `T.fill => some (signalFillBuilder signals plan)
  | `T.clear => some (signalClearBuilder signals plan)
  | n => threadLibraryAt mode support R plan n

/-! ## Agreement -/

theorem signalOperand_nil (v : Option Value) : signalOperand [] v = Bool.false := by
  cases v with
  | none => rfl
  | some v => cases v <;> rfl

/-- UNSIGNED (F19). A fill of an undeclared buffer is F10's. -/
theorem signalFillBuilder_undeclared {signals : List Name} {plan : FillPlan} {a : Agent}
    {names : List (Name × Expr.Scalar)} {c : TileOpCall}
    (h : signalOperand signals (c.operand? `buffer) = Bool.false) :
    signalFillBuilder signals plan a names c = threadFillBuilder plan a names c := by
  simp [signalFillBuilder, h]

/-- UNSIGNED (F19). A clear of an undeclared buffer is F10's. -/
theorem signalClearBuilder_undeclared {signals : List Name} {plan : FillPlan} {a : Agent}
    {names : List (Name × Expr.Scalar)} {c : TileOpCall}
    (h : signalOperand signals (c.operand? `buffer) = Bool.false) :
    signalClearBuilder signals plan a names c = threadClearBuilder plan a names c := by
  simp [signalClearBuilder, h]

/-- UNSIGNED (F19). With no declared signal the library is `threadLibraryAt`. -/
theorem threadLibrarySig_nil (mode : Mode) (support : GemmSupport)
    (R : VeriTile.Triton.RoundingModel) (plan : FillPlan) :
    threadLibrarySig [] mode support R plan = threadLibraryAt mode support R plan := by
  funext n
  unfold threadLibrarySig
  split
  · have : signalFillBuilder [] plan = threadFillBuilder plan := by
      funext a names c; exact signalFillBuilder_undeclared (signalOperand_nil _)
    rw [this]; rfl
  · have : signalClearBuilder [] plan = threadClearBuilder plan := by
      funext a names c; exact signalClearBuilder_undeclared (signalOperand_nil _)
    rw [this]; rfl
  · rfl

/-- UNSIGNED (F19). On `0 ≤ i < 2^31` the fill cell is F1c's store cell `MemCut.signalCell`. -/
theorem signalFillInt_signalCell {i : Int} (h0 : 0 ≤ i) (h1 : i < 2 ^ 31) :
    signalFillInt i = Scale.MemCut.signalCell (.integer i) := by
  have hn : ¬ i < 0 := by omega
  have hl : i < 4294967295 := by omega
  have hr : -2 ^ 31 ≤ i ∧ i < 2 ^ 31 := by omega
  have hb : (BitVec.ofInt 32 i).toNat = i.toNat := by rw [BitVec.toNat_ofInt]; omega
  rw [Scale.MemCut.signalCell, if_pos hr, hb]
  simp [signalFillInt, hn, hl, bind, Except.bind, pure, Except.pure]

end VeriTile.TileLang.Ops

namespace VeriTile.TileLang.Exec
open Lean VeriTile.Dist
open VeriTile.TileLang.Ops

private theorem ok_of_bind'' {α β : Type} {x : Except String α} {K : α → Except String β} {k : β}
    (h : (x >>= K) = .ok k) : ∃ v, K v = .ok k := by
  cases x with
  | error e => cases h
  | ok v => exact ⟨v, h⟩

private theorem threadFillFor_sound' {plan : FillPlan} {a : Agent} {buffer : Expr.Region}
    {value : VeriTile.Triton.MemCell} {k : Contract}
    (h : threadFillFor plan a buffer value = .ok k) : k.Sound ∧ k.agent = a := by
  unfold threadFillFor at h
  split at h <;> cases h
  · exact ⟨fillContract_sound a buffer value, rfl⟩
  all_goals exact ⟨threadFillContract_sound a buffer value _ _ _, rfl⟩

theorem signalFillBuilder_sound (signals : List Lean.Name) (plan : FillPlan) :
    BuilderSound (signalFillBuilder signals plan) := by
  intro a names c k h
  simp only [signalFillBuilder] at h
  split at h
  · obtain ⟨_, h⟩ := ok_of_bind'' h
    obtain ⟨_, h⟩ := ok_of_bind'' h
    exact threadFillFor_sound' h
  · exact threadFillBuilder_sound plan a names c k h

theorem signalClearBuilder_sound (signals : List Lean.Name) (plan : FillPlan) :
    BuilderSound (signalClearBuilder signals plan) := by
  intro a names c k h
  simp only [signalClearBuilder] at h
  split at h
  · obtain ⟨_, h⟩ := ok_of_bind'' h
    exact threadFillFor_sound' h
  · exact threadClearBuilder_sound plan a names c k h

/-- UNSIGNED (F19, #2804). Every entry of `threadLibrarySig` builds sound contracts. -/
theorem threadLibrarySig_sound (signals : List Lean.Name) (mode) (support : GemmSupport) (R)
    (plan : FillPlan) (n) (B : Builder) (h : threadLibrarySig signals mode support R plan n = some B) :
    BuilderSound B := by
  unfold threadLibrarySig at h
  split at h
  · cases h; exact signalFillBuilder_sound signals plan
  · cases h; exact signalClearBuilder_sound signals plan
  · exact threadLibraryAt_sound mode support R plan _ B h

theorem contractsSoundAt_threadLibrarySig (ctx : Worker) (signals : List Lean.Name)
    (plan : FillPlan) :
    ContractsSoundAt ctx (threadLibrarySig signals ctx.mode ctx.support ctx.rounding plan) :=
  contractsSoundAt_of_builders ctx (threadLibrarySig_sound signals ctx.mode ctx.support ctx.rounding plan)

end VeriTile.TileLang.Exec

namespace VeriTile.TileLang.Scale.Nested
open Lean VeriTile.Dist VeriTile.TileLang.Exec

/-- UNSIGNED (F19, #2804). `Nested.threadLaunchAt` with `threadLibrarySig` over the launch's
declared signals. -/
noncomputable def threadLaunchSig (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none) : Dist.Launch (Except String Cursor) :=
  let base := Unroll.threadLaunchLib env σ threads body signals floats fun a =>
    Ops.threadLibrarySig signals a.worker.mode a.worker.support a.worker.rounding plan
  { base with
    start := fun actor => match ThreadReturn.uniformCheck body with
      | .error e => (threads actor).map fun _ => .error e
      | .ok () => (threads actor).map fun a =>
          if actor = a.threadAgent then generatedStart a σ body signals floats
          else .error "TileScale thread identity mismatch" }

/-- UNSIGNED (F19). With no declared signal, `threadLaunchSig` is `threadLaunchAt`. -/
theorem threadLaunchSig_nil {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {floats : Option Expr.Floats} :
    threadLaunchSig plan env σ threads body [] floats = threadLaunchAt plan env σ threads body [] floats := by
  have hlib : (fun a : ScaleArgs =>
      Ops.threadLibrarySig [] a.worker.mode a.worker.support a.worker.rounding plan) =
    (fun a : ScaleArgs =>
      Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) := by
    funext a
    exact Ops.threadLibrarySig_nil a.worker.mode a.worker.support a.worker.rounding plan
  unfold threadLaunchSig threadLaunchAt
  rw [hlib]
  rfl

/-- UNSIGNED (F19). Each participating thread runs the loop-walk program `Unroll.program` (#2804 P5b) with
`threadLibrarySig`. -/
theorem threadLaunchSig_program {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {a : ScaleArgs} (h : threads a.threadAgent = some a) :
    (threadLaunchSig plan env σ threads body signals floats).program a.threadAgent =
      Unroll.program a.worker a.signalRegion
        (Ops.threadLibrarySig signals a.worker.mode a.worker.support a.worker.rounding plan) :=
  Unroll.threadLaunchLib_program (env := env) (σ := σ) (body := body) (signals := signals)
    (floats := floats) h

/-- UNSIGNED (F19). The library does not enter the start: it is `threadLaunchAt`'s. -/
theorem threadLaunchSig_start {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} :
    (threadLaunchSig plan env σ threads body signals floats).start =
      (threadLaunchAt plan env σ threads body signals floats).start := rfl

/-- UNSIGNED (F19). Footprint soundness of `threadLaunchSig` (DL-132). -/
theorem threadLaunchSig_sound {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {a : ScaleArgs} {pc : Except String Cursor}
    (h : threads a.threadAgent = some a)
    (hs : ∀ p, pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchSig plan env σ threads body signals floats).program a.threadAgent).segment
      pc).FootprintSound := by
  rw [threadLaunchSig_program h]
  exact Unroll.program_sound_lib (contractsSoundAt_threadLibrarySig a.worker signals plan)
    (thread_allocsScoped _ _ _) a.signalRegion pc hs

/-- UNSIGNED (F19). The `footprints` field of `SoundLaunch` for `threadLaunchSig`, at cursors
whose names are scoped. -/
theorem threadLaunchSig_footprints {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchSig plan env σ threads body signals floats).program actor).segment
      pc).FootprintSound :=
  Unroll.threadLaunchLib_footprints (env := env) (σ := σ) (body := body) (signals := signals)
    (floats := floats) actor pc
    (fun a _ => contractsSoundAt_threadLibrarySig a.worker signals plan) hs

end VeriTile.TileLang.Scale.Nested
