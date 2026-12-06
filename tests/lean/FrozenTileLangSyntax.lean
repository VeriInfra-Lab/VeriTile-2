import VeriTile.TileLang
import VeriTile.Meta.StatementAudit

/-! Concrete, non-degenerate witnesses for the 16 signed `VeriTile.TileLang`
rows (#1206, part B of #834): the 14 AST syntax types (`Mode`, `Binary`, `Value`,
`Argument`, `Index`, `Place`, `Parameter`, `Statement`, `Procedure`,
`LayoutHelper`, `OptionKey`, `JitOption`, `Definition`, `Program`) and the two
call-classification theorems (`syntacticCall_tileLang_closed`,
`syntacticCall_tileLang_excluded`).

Every witness is a closed theorem with zero parameters and zero `Prop` premises. -/

namespace VeriTile.Tests.FrozenTileLangSyntax
open Lean VeriTile.TileLang

private def sampleMode : Mode := .tileLang
private def sampleOp : Binary := .add
private def sampleIdx : Index := .atIndex (.ident `bx)
private def sampleArg : Argument := .pos (.integer 1)
private def sampleVal : Value := .binary sampleOp (.index `A [sampleIdx]) (.integer 1)
private def samplePlace : Place := .index `B [sampleIdx]
private def sampleParamA : Parameter := .tensor `A (.list [.integer 4]) (.ident `T.int32)
private def sampleParamB : Parameter := .tensor `B (.list [.integer 4]) (.ident `T.int32)
private def sampleStmt : Statement := .kernel [sampleArg] [`bx] [.assign samplePlace sampleVal]
private def sampleOuter : Procedure := ⟨`add_one_factory, [], []⟩
private def sampleInner : Procedure := ⟨`add_one_kernel, [sampleParamA, sampleParamB], [sampleStmt]⟩
private def sampleLayout : LayoutHelper := ⟨`id_layout, `A, .ident `A.shape, [`i], .ident `i⟩
private def sampleOptKey : OptionKey := .literal "tl.disable_warp_specialized"
private def sampleJitOpts : List JitOption := [.outputs [1], .flag sampleOptKey true]
private def sampleDef : Definition := .factory sampleOuter [] sampleInner `add_one_kernel

/-- Concrete accepted TileLang `Program` exercising all 14 signed AST syntax types:
a `Mode.tileLang` factory `Definition` with one `LayoutHelper`, two `JitOption`s
(using `OptionKey.literal`), `Procedure`s with tensor `Parameter`s, and a kernel
`Statement` assigning `B[bx] = A[bx] + 1` via `Place`, `Index`, `Argument`, `Value`,
and `Binary.add`. -/
def sampleProgram : Program :=
  ⟨sampleMode, [sampleLayout], some sampleJitOpts, sampleDef⟩

/-- Witness for all 14 signed `VeriTile.TileLang` AST types (`Mode`, `Binary`,
`Value`, `Argument`, `Index`, `Place`, `Parameter`, `Statement`, `Procedure`,
`LayoutHelper`, `OptionKey`, `JitOption`, `Definition`, `Program`):
`sampleProgram` is accepted by `Program.accepted`, while replacing `Binary.add`
in an update with `.mod` is rejected. -/
theorem sampleProgram_accepted :
    sampleProgram.accepted = true ∧
    ({ sampleProgram with
        definition := .factory sampleOuter []
          ⟨`add_one_kernel, [sampleParamA, sampleParamB],
            [.kernel [sampleArg] [`bx] [.update (.variable `x) .mod (.integer 1)]]⟩
          `add_one_kernel } : Program).accepted = false := by
  decide +kernel

/-- Witness for `VeriTile.TileLang.syntacticCall_tileLang_closed`:
`T.exp2` passes `syntacticCall .tileLang`, so the closedness theorem yields that
`"exp2"` is in `exportedNames` and outside `explicitInstruction`. -/
theorem tileLang_closed_exp2 :
    exportedNames.contains "exp2" = true ∧ explicitInstruction "exp2" = false := by
  have h := syntacticCall_tileLang_closed `T.exp2 (by decide +kernel)
  rcases h with ⟨field, heq, hexp, hnot⟩ | hceil | hident
  · injection heq with _ hfield
    subst hfield
    exact ⟨hexp, hnot⟩
  · exact absurd hceil (by decide)
  · exact absurd hident (by decide)

/-- Witness for `VeriTile.TileLang.syntacticCall_tileLang_excluded`:
rewriting with the exclusion theorem observes that `"wgmma_mma"` is among the
27 excluded exports and `"exp2"` is not. -/
theorem tileLang_excluded_wgmma :
    "wgmma_mma" ∈ exportedNames.filter (fun field => !syntacticCall .tileLang (.str `T field)) ∧
    "exp2" ∉ exportedNames.filter (fun field => !syntacticCall .tileLang (.str `T field)) := by
  rw [syntacticCall_tileLang_excluded]
  decide

#axiomsClean sampleProgram_accepted
#axiomsClean tileLang_closed_exp2
#axiomsClean tileLang_excluded_wgmma
end VeriTile.Tests.FrozenTileLangSyntax
