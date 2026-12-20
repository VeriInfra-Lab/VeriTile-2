import bench.tilelang.examples.families.Kernels
import bench.tilelang.examples.families.Layout
import VeriTile.Meta.KernelRfl

namespace VeriTile.Bench.TileLang.Examples.Families
open VeriTile.TileLang
set_option maxHeartbeats 6000000
set_option maxRecDepth 16384

/-- Inspect the actual admitted specialization through A3.2, A3.4–A3.6. -/
private def inspectEntry (p : Program) (bindings : List (Lean.Name × Value)) (inputs outputs : Nat)
    (loops : Nat) (ops : List Lean.Name) : Bool :=
  match p.bind bindings with
  | .error _ => Bool.false
  | .ok b =>
    match b.signature, b.kernelContext, b.loops, b.tileOps with
    | .ok sig, .ok _, .ok ls, .ok calls =>
      b.fastMath == some Bool.false && sig.params.length == inputs && sig.created.length == outputs &&
        ls.length == loops && calls.map TileOpCall.contract == ops
    | _, _, _, _ => Bool.false

private def familyBindings (ns : List (Lean.Name × Nat)) : List (Lean.Name × Value) :=
  ns.map fun (k,v) => (k, .integer v)

#guard inspectEntry transposeProgram (familyBindings [(`M,8),(`D,4)]) 1 1 1 []
#guard inspectEntry productProgram (familyBindings [(`M,33),(`N,31),(`K,47),(`SX,47),(`SK,1),(`SY,31),(`SN,1),(`SZ,31),(`SO,1),(`LX,1551),(`LY,1457),(`LZ,1023)]) 2 1 3 [`T.clear, `T.gemm]
#guard inspectEntry row_softmaxProgram ((`Masked,.boolean true) :: familyBindings [(`Rows,2),(`N,7)]) 3 1 3 []
#guard inspectEntry row_softmaxProgram ((`Masked,.boolean false) :: familyBindings [(`Rows,2),(`N,7)]) 3 1 3 []
#guard inspectEntry attentionProgram (familyBindings [(`BH,2),(`N,65)]) 5 1 7 [`T.clear, `T.clear]
#guard inspectEntry rotaryProgram (familyBindings [(`B,2),(`Tokens,7),(`Heads,3),(`D,12),(`Half,4),(`Rows,11),(`Fixed,0),(`Shift,0)] ++ [(`Varlen,.boolean true),(`PerBatch,.boolean true),(`Interleaved,.boolean true),(`Conjugate,.boolean false),(`CuType,.ident `T.int64),(`OffsetType,.ident `T.int32)]) 6 0 2 []

theorem transpose_loop :
    transposeProgram.loops = .ok [⟨.parallel,
      [⟨`row, .integer 0, .ident `M, .integer 1⟩, ⟨`col, .integer 0, .ident `D, .integer 1⟩],
      [transposeStore]⟩] := by kernel_rfl

end VeriTile.Bench.TileLang.Examples.Families
