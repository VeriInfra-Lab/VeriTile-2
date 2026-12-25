import VeriTile.TileLang
import VeriTile.TileLang.Exec.Stmt
import bench.tilelang.deepep_v1.intranode.References.GetDispatchLayout
import bench.tilelang.deepep_v1.intranode.References.NotifyDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.DispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CombinePatched

/-! #2804. Every K22–K28 allocation whose extent is a name takes it from the factory captures
(`Exec.captures`, the `σ` of `Program.bind`), which TVMScript reads as Python ints (TileLang/tvm
`23bce012` `python/tvm/script/parser/core/utils.py` L49–66), and its dtype string as `T.<dtype>`
(TileScale `9ba8a605` `tilelang/language/allocate.py` L40–55, L58–69; TVM
`python/tvm/script/ir_builder/tir/ir.py` L472–474). The shapes are those of the quoted references
at the pinned lines. Factory arguments are a probe configuration. -/
namespace TileLangAllocCapturesTests
open Lean VeriTile.TileLang VeriTile.Bench.References

private def k22 := (Exec.captures GetDispatchLayout.program
  [(`num_topk, .integer 2), (`num_experts, .integer 8), (`num_ranks, .integer 2)]).toOption.getD []
private def k25 := (Exec.captures DispatchPatched.programP1P2
  [(`num_ranks, .integer 2), (`num_max_send_tokens, .integer 4), (`num_recv_buffer_tokens, .integer 4),
   (`hidden, .integer 8), (`num_topk, .integer 2), (`num_experts, .integer 4), (`num_sms, .integer 4)]).toOption.getD []
private def k26 := (Exec.captures CachedDispatchPatched.programP1
  [(`num_ranks, .integer 2), (`num_tokens, .integer 4), (`num_max_send_tokens, .integer 4),
   (`num_recv_buffer_tokens, .integer 4), (`hidden, .integer 8), (`num_sms, .integer 4)]).toOption.getD []
private def k28 := (Exec.captures CombinePatched.programP1
  [(`num_ranks, .integer 2), (`num_max_send_tokens, .integer 4), (`num_recv_buffer_tokens, .integer 4),
   (`hidden, .integer 8), (`num_topk, .integer 2), (`num_sms, .integer 4)]).toOption.getD []

/-- The axes and cell type of one allocation under the captures `cs`. -/
private def alloc (cs : List (Name × Expr.Scalar)) (dims : List Value) (ty : Value) :
    Except String (List Nat × VeriTile.Triton.TileDType) :=
  (fun r => (r.axes.map (·.extent), r.dtype)) <$> Exec.region ⟨.global 0, ⟨"O"⟩, 0⟩ (.list dims) ty cs

private def int? (cs : List (Name × Expr.Scalar)) (n : Name) : Option Int :=
  match cs.lookup n with
  | some (.integer i) => some i
  | _ => none

-- The captures hold the prelude literals and folded expressions, and no `T.dynamic` name.
#guard [`threads, `experts_per_sm, `ranks_per_sm].map (int? k22) == [some 256, some 4, some 8]
#guard (k22.lookup `num_tokens).isNone && (k28.lookup `num_tokens).isNone
#guard [`warps, `num_ranks].map (int? k28) == [some 24, some 2]

-- K22 DL:88, DL:119, DL:128.
#guard (alloc k22 [.ident `threads, .ident `experts_per_sm] (.string "int32")).toOption == some ([256, 4], .int)
#guard (alloc k22 [.ident `threads, .ident `ranks_per_sm] (.string "int32")).toOption == some ([256, 8], .int)
#guard (alloc k22 [.ident `ranks_per_sm] (.string "int32")).toOption == some ([8], .int)
-- K23 DD:81 (literal extent; only the string dtype refused before).
#guard (alloc [] [.integer 1] (.string "int32")).toOption == some ([1], .int)
-- K25 DD:445 and K26 DD:687.
#guard (alloc k25 [.ident `num_ranks] (.string "int32")).toOption == some ([2], .int)
#guard (alloc k26 [.ident `num_ranks] (.string "int32")).toOption == some ([2], .int)
-- K28 DC:228, DC:229, DC:230, DC:294, DC:295, DC:306.
#guard (alloc k28 [.ident `warps, .ident `num_ranks] (.string "int32")).toOption == some ([24, 2], .int)
#guard (alloc k28 [.integer 32] (.string "int32")).toOption == some ([32], .int)
#guard (alloc k28 [.ident `warps] (.string "int32")).toOption == some ([24], .int)
#guard (alloc k28 [.ident `num_ranks] (.string "int32")).toOption == some ([2], .int)
#guard (alloc k28 [.integer 8] (.string "float32")).toOption == some ([8], .fp32)
-- Still refused: K28 DC:305 passes the factory parameter `dtype` (default `"bfloat16"`) as a name.
#guard alloc k28 [.ident `num_ranks, .integer 8] (.ident `dtype) matches .error "unsupported tensor dtype"

-- All four references bind with the probe arguments, so `Exec.captures` (which runs
-- `Program.bind` first) gives their captures.
#guard [k22, k25, k26, k28].all (!·.isEmpty)

-- A body that rebinds a capture (`threads = A[0]` before `T.alloc_local([threads])`) is refused
-- as `Program.bind` refuses it: at the pin the extent would be the body's `A[0]`.
private def rebound : Program := tilescale {
  def k(n): {
    threads = 4;
    @T.prim_func def main(A: T.Tensor([n], "int32")): {
      with T.Kernel(1, threads=threads) as bx: {
        tx = T.get_thread_binding();
        threads = A[0];
        b = T.alloc_local([threads], "int32");
        T.clear(b);
        A[tx] = b[0]
      }
    };
    return main
  }
}

#guard (Exec.captures rebound [(`n, .integer 4)]) matches .error _
-- The same factory without the rebinding binds, with `threads` captured.
private def plain : Program := tilescale {
  def k(n): {
    threads = 4;
    @T.prim_func def main(A: T.Tensor([n], "int32")): {
      with T.Kernel(1, threads=threads) as bx: {
        tx = T.get_thread_binding();
        b = T.alloc_local([threads], "int32");
        T.clear(b);
        A[tx] = b[0]
      }
    };
    return main
  }
}

#guard int? ((Exec.captures plain [(`n, .integer 4)]).toOption.getD []) `threads == some 4

end TileLangAllocCapturesTests
