import VeriTile.TileLang
import VeriTile.TileLang.Ops.Atomic
import VeriTile.TileLang.Ops.Reducer
import VeriTile.Dist.Explore.Exhaustive
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! A5.6 (#100) worked examples.

Two blocks (CTAs 0 and 1 of rank 0) each `T.atomic_add` their value into one global cell.
The exhaustive explorer (`VeriTile/Dist/Explore/Exhaustive.lean`) visits every schedule:
the sum is the only final state, so by `explore_complete` every complete run ends with it
(`two_blocks_sum`). The same two blocks with a plain load and a plain store instead of the
atomic lose an update in some schedule.

A reducer epoch: reading before finalize fails in every epoch, the read after finalize is the
fold of the starting value and the contributions, and the order of contributions does not
change it. -/
namespace TileLangAtomicTests
open Lean VeriTile.Dist VeriTile.Dist.Explore VeriTile.TileLang VeriTile.TileLang.Ops
open VeriTile.Triton (MemCell)

private def block (pid : Nat) : Agent := .cta ⟨0, [pid]⟩
private def acc : Addr := ⟨.global 0, ⟨"acc"⟩, 0⟩

/-- One source event; the argument is the last value the block loaded. -/
private abbrev Step := Option MemCell → Option Emission

/-- Program state: the index of the next event and the last loaded value. -/
private abbrev PC := Nat × Option MemCell

private def program (script : Agent → List Step) (a : Agent) : AgentProgram PC where
  segment _ := ⟨a, some, fun _ => ∅, fun _ => ∅⟩
  next pc _ := match (script a)[pc.1]? with
    | some e => match e pc.2 with
      | some x => .emitGroup x [] fun vs => (pc.1 + 1, match vs with | [some x] => some x | _ => pc.2)
      | none => .finish
    | none => .finish

private def writes : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other s _ _ v h := DistState.cell_putCell_ne s h v
  local_frame s p v a := by
    unfold DistState.SameLocal DistState.view
    cases a <;> rfl
  commute s _ _ u v h := DistState.putCell_commute s h u v

private def launch (script : Agent → List Step) : Launch PC where
  program := program script
  start a := if a = block 0 ∨ a = block 1 then some (0, none) else none
  symm _ := true
  reach := .global
  gridRank _ := 2
  abstractInitial _ := 0
  roster _ := none
  cells := writes

private def explorable (script : Agent → List Step) : Explorable (launch script) where
  agents := [block 0, block 1]
  starts a h := by
    by_cases e : a = block 0 ∨ a = block 1
    · rcases e with rfl | rfl <;> simp
    · simp only [launch, e, if_false] at h; simp at h
  footprint _ _ _ := []
  footprint_iff _ _ _ _ := by simp [launch, program]

private def initial : DistState := (DistState.single default).putCell acc (.of .nat 2)
private def obs : List (String × Addr) := [("acc", acc)]
private def fuel : Nat := 20

private def value (a : Agent) : Nat := if a = block 0 then 3 else 7

/-- Each block: `T.atomic_add(acc, value)`. -/
private noncomputable def atomics (a : Agent) : List Step :=
  [fun _ => atomicRMW .add a acc (.of .nat (value a)) none]

/-- Each block: `x = acc; acc = x + value`, with plain accesses. -/
private def plain (a : Agent) : List Step :=
  [fun _ => some ⟨a, .access .load acc .plain, .noValue⟩,
   fun v => some ⟨a, .access .store acc .plain,
     .store (.of .nat (((v.getD (.of .nat 0)).readAs .nat).getD 0 + value a))⟩]

theorem atomics_report :
    (explore (explorable atomics) initial obs fuel).truncated = false ∧
      (explore (explorable atomics) initial obs fuel).finals = [[("acc", some 12)]] := by
  decide +kernel

/-- Every complete run of the two blocks ends with 2 + 3 + 7 in the cell, whatever the
schedule. -/
theorem two_blocks_sum {cs : Schedule} {f : Config PC}
    (run : Run (launch atomics) ((launch atomics).initial initial) cs f) (fin : Complete f) :
    (f.mem.cell acc).readAs .nat = some 12 := by
  have h := explore_complete (explorable atomics) atomics_report.1 run fin
  rw [atomics_report.2] at h
  simpa [observe, obs] using h

/-- Without atomics a schedule loses an update. -/
theorem plain_loses_update :
    (explore (explorable plain) initial obs fuel).truncated = false ∧
      [("acc", some 9)] ∈ (explore (explorable plain) initial obs fuel).finals := by
  decide +kernel

/-! ## Orders and failures -/

-- `T.atomic_load` defaults to `seq_cst`, mapped to `acquire`; `relaxed` stays relaxed.
example : atomicLoad (block 0) acc none =
    some ⟨block 0, .access .load acc (.atomic .gpu .acquire), .noValue⟩ := rfl
example : atomicStore (block 0) acc (.of .nat 1) (some "relaxed") =
    some ⟨block 0, .access .store acc (.atomic .gpu .relaxed), .store (.of .nat 1)⟩ := rfl
-- `acquire` is not an order of `T.atomic_store`; an unknown name fails every atomic.
example : atomicStore (block 0) acc (.of .nat 1) (some "acquire") = none := rfl
example : atomicLoad (block 0) acc (some "strong") = none := rfl
example : atomicRMW .add (block 0) acc (.of .nat 1) (some "strong") = none :=
  atomicRMW_eq_none _ _ _ (by decide)
-- A boolean operand is not admitted.
example : atomicRMW .max (block 0) acc (.of .bool true) none = none :=
  atomicRMW_eq_none _ _ _ (by decide)
-- `T.atomic_max` with `memory_order="release"` is the relaxed update with `max`.
example : atomicRMW .max (block 0) acc (.of .int 5) (some "release") =
    some ⟨block 0, .access .update acc (.atomic .gpu .relaxed), .update (AtomicKind.max.apply (.of .int 5))⟩ :=
  atomicRMW_eq _ _ _ (by decide)
example : AtomicKind.max.apply (.of .int 5) (.of .int 9) = .of .int 9 := by
  show MemCell.of .int (AtomicKind.max.intOp (((MemCell.of .int 9).readAs .int).getD 0) 5) = _
  simp [AtomicKind.intOp]

/-! ## Reducer epochs -/

private def two : List Nat → WithBot ℝ := fun _ => some 2

/-- Init with 2, contribute 3 and 4 to output `[0]`: reading before finalize fails. -/
example : (Epoch.idle.init (some two) >>= Epoch.update [0] (some 3) >>= Epoch.update [0] (some 4) >>=
    Epoch.read [0]) = none := rfl

/-- After finalize the sum is 9, and output `[1]` with no contribution keeps the start value. -/
example : (Epoch.idle.init (some two) >>= Epoch.update [0] (some 3) >>= Epoch.update [0] (some 4) >>=
    Epoch.finalize .sum >>= Epoch.read [0]) = some (some 9) := by
  simp [Epoch.init, Epoch.update, Epoch.finalize, Epoch.read, Epoch.result, two, bind, Option.bind,
    lift₂, ReduceKind.op]
  norm_num
  rfl -- the two sides differ only in the `NatCast ℝ` instance path of the numeral
example : (Epoch.idle.init (some two) >>= Epoch.update [0] (some 3) >>= Epoch.finalize .max >>=
    Epoch.read [1]) = some (some 2) := by
  simp [Epoch.init, Epoch.update, Epoch.finalize, Epoch.read, Epoch.result, two, bind, Option.bind]
  rfl

/-- An update after finalize and a second init of an open epoch fail. -/
example : (Epoch.idle.init none >>= Epoch.finalize .sum >>= Epoch.update [0] (some 1)) = none := rfl
example : (Epoch.idle.init none >>= Epoch.init none) = none := rfl
example : Epoch.idle.read [0] = none := Epoch.read_before_finalize_fails (by simp) _

#axiomsClean two_blocks_sum
#print_trust_assumptions two_blocks_sum
#axiomsClean plain_loses_update
#axiomsClean VeriTile.TileLang.Ops.finalizeContract_sound
#axiomsClean VeriTile.TileLang.Ops.Epoch.read_before_finalize_fails

end TileLangAtomicTests
