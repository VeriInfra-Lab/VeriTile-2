import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Dist.Frontend.TritonDist.TypedPointers
import VeriTile.Dist.Frontend.TritonDist.SignedIntegers
namespace VeriTile.Tests.IntLiteralStores
open VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist

-- #1534: a Python int stored to an integer element is an integer constant. Before,
-- `-1`, `0xffffffff` and any literal stored to a non-int32 element became
-- `Op.floatToInt … (Op.const _)` or `Op.floatToNat …`, which `evalOp` never steps,
-- so the store blocked. The base `ComputeKernel` path is upstream code and unchanged.
private def litSig : CallSignature where
  pointers := [("p", .i32), ("q", .i64), ("u", .u64)]
private def litBody (p q u : RegionName) : Body :=
  with_triton_signature litSig in triton {
    r = dl.rank()
    tl.store(p + tl.arange(0, 2), -1)
    tl.store(p, 0xffffffff)
    tl.store(q, 0)
    tl.store(u, (-1))
  }
private def stores : List Stmt → List (Σ d sh, Op d sh)
  | .store d sh _ v _ :: rest => ⟨d, sh, v⟩ :: stores rest
  | _ :: rest => stores rest
  | [] => []
private def codeStores (b : Body) : List (Σ d sh, Op d sh) :=
  b.nodes.flatMap fun | .code ss => stores ss | _ => []
-- Each store value is an integer cast of an `Int` constant, at the element's width.
theorem int_literal_stores : codeStores (litBody "p" "q" "u") =
    [⟨_, _, (Op.intToSigned 32 (Op.constInt (-1))).broadcast [2]⟩,
     ⟨_, _, Op.intToSigned 32 (Op.constInt 4294967295)⟩,
     ⟨_, _, Op.constInt 0⟩,
     ⟨_, _, Op.intToUnsigned 64 (Op.constInt (-1))⟩] := rfl
-- These values evaluate in every state, so the stores step.
example (s : BlockState) :
    (codeStores (litBody "p" "q" "u")).all (fun v => (evalOp v.2.2 s).isSome) := by
  rw [int_literal_stores]; simp [evalOp]

end VeriTile.Tests.IntLiteralStores
