-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/common_ops.py:76,81-83,102-105,113,125,130-132,176-178,217-224
-- Licence: MIT
-- Changes: rewritten as a minimal example; compare the public pointer adapter with the pinned grid-barrier operands
import VeriTile.Dist.Frontend.TritonExt.PointerCasts
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.MulticastWordView
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonExt.PointerCasts

private def wordView (unit : SourceDType) : Launch := { pointers := [
  ⟨"ptr", ⟨.global 0, "scratch", 4096, 16, unit, Bool.true⟩, .i8⟩] }
private def readWord (unit : SourceDType) := with_pointer_views (wordView unit) in triton {
  word = ptr.to(tl.pointer_type(tl.uint64))
  value = tl.load(word)
}
theorem mixedWidthRejected : readWord .bf16 = .error "pointer view: mixed access widths or incorrect launch unit for this buffer" := rfl
theorem wholeWordAccepted : readWord .u64 = .ok [.read .u64 ⟨⟨.global 0, "scratch", 0⟩, 1⟩] := rfl

#axiomsClean mixedWidthRejected
#axiomsClean wholeWordAccepted

end VeriTile.Tests.MulticastWordView

namespace VeriTile.Tests.GridBarrierViews
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonExt.PointerCasts

private def commonLaunch (unit : SourceDType) (address : Int := 4096) : Launch :=
  ⟨[⟨"ptr", ⟨.global 0, "grid", 4096, 24, unit, Bool.true⟩, unit⟩],
   [("grid_ws_abi_address", address), ("local_rank", 1), ("thread_idx", 0), ("num_ranks", 2)], []⟩
private def slot (offset : Nat) : CellRange := ⟨⟨.global 0, "grid", offset⟩, 1⟩

-- Same spelling used on CO 76 and 125.
example : (with_pointer_views (commonLaunch .u32) in triton {
    u = ptr.to(tl.pointer_type(tl.uint32))
    x = tl.load(u)
  }) = .ok [.read .u32 (slot 0)] := rfl
example : (with_pointer_views (commonLaunch .i32) in triton {
    u = ptr.to(tl.pointer_type(tl.uint32))
  }) = .ok [] := rfl
example : (with_pointer_views (commonLaunch .i32) in triton {
    u = ptr.to(tl.pointer_type(tl.uint32))
    x = tl.load(u)
  }) = .error "pointer view: access dtype reinterprets the allocation unit" := rfl

-- Integer/address semantics on supplied provenance (the source keyword is checked separately).
example : (with_pointer_views (commonLaunch .u32) in triton {
    p = tl.cast(grid_ws_abi_address, tl.pointer_type(tl.uint32))
    q = p + 1
    x = tl.load(q)
  }) = .ok [.read .u32 (slot 1)] := rfl
example : (with_pointer_views (commonLaunch .u32 4119) in triton {
    p = tl.cast(grid_ws_abi_address, tl.pointer_type(tl.uint32))
  }) = .error "pointer view: offset or base is not aligned to the target element width" := rfl
example : (with_pointer_views (commonLaunch .u32 0) in triton {
    p = tl.cast(grid_ws_abi_address, tl.pointer_type(tl.uint32))
  }) = .error "pointer view: integer address needs a unique allocation provenance" := rfl

-- Reachable CO 176, 178, 217, 221 and 224 offsets at two ranks per node.
example : (with_pointer_views (commonLaunch .i32) in triton {
    p = ptr + local_rank
    q = ptr + thread_idx
    b = ptr + 2 * num_ranks
    phase = ptr + num_ranks
    x = tl.load(p)
    x = tl.load(q)
    x = tl.load(b)
    x = tl.load(phase)
  }) = .ok [.read .i32 (slot 1), .read .i32 (slot 0), .read .i32 (slot 4), .read .i32 (slot 2)] := rfl

-- Feed the literal barrier forms to the public adapter parser. The discarded
-- forms cannot be represented by an ordinary typed read or write.
run_cmd
  let refusals := [
    ("p = tl.cast(grid_ws_abi_address, tl.pointer_type(tl.uint32), bitcast=True)", "expected '_semantic'"),
    ("envreg1 = load_envreg(tl.constexpr(1))", "expected viewExpr or viewTarget"),
    ("old_arrive = atomic_add(ptr.to(tl.pointer_type(tl.uint32)), nb, scope=\"gpu\", semantic=\"release\")", "expected ')'"),
    ("current_arrive = ld_acquire(ptr, scope=tl.constexpr(\"gpu\"))", "expected ','"),
    ("st(remote_ptr, target_value, scope=\"sys\", semantic=\"release\")", "expected ')' or ','"),
    ("current_arrive = ld(symm_flags + thread_idx, scope=\"sys\", semantic=\"acquire\")", "expected ','")]
  for (body, diagnostic) in refusals do
    let source := "with_pointer_views (commonLaunch .u32) in triton { " ++ body ++ " }"
    match Lean.Parser.runParserCategory (← Lean.getEnv) `term source with
    | .error msg => unless msg.endsWith diagnostic do throwError "{body}: {msg}"
    | .ok _ => throwError "expected the pointer adapter to reject {body}"

-- CO:81/130 parse as a one-argument call. The address elaborator then rejects
-- the callee before it can yield any access.
/-- error: pointer view: expected a .to method -/
#guard_msgs in
example := with_pointer_views (commonLaunch .u32) in triton {
  current_arrive = ld_acquire(ptr)
}

end VeriTile.Tests.GridBarrierViews
